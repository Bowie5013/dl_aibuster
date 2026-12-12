"""
Step 06 - Train a model on one protocol's TRAIN split, select on its VAL split.

Same pattern as the labs: first a CPU quick check (small subset, few epochs) that
only proves the code runs, then the full GPU run (config/wice.toml, Slurm).
  quick check:  python 06_train.py --quick            (default in config/local.toml)
  full run:     python 06_train.py --full --config config/wice.toml --protocol in_domain
  sanity check: python 06_train.py --quick --shuffle-labels   (train+val labels permuted; test must fall
                to chance, i.e. no better than an untrained network)

restore_best keeps the lowest-val-loss weights (copy.deepcopy) and early stopping
ends the run after train.patience epochs without improvement. The val EER threshold
of the restored model is stored in the checkpoint; step 08 applies it to test.

Output: artifacts/models/<run>.pt (best), <run>_last.pt (every epoch, for resuming),
        artifacts/histories/<run>.json, plots/curves_<run>.png
Next:   08_evaluate.py
"""

from __future__ import annotations

import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import metrics  # noqa: E402
from common import (PIPELINE_DISCLAIMER, Paths, apply_cli_overrides, base_argparser, get_device,  # noqa: E402
                    load_config, load_json, print_header, save_json, set_seed)
from model import AST_TINY, build_model, count_parameters  # noqa: E402
from spectrogram import FeatureStore  # noqa: E402
from training import (SpectrogramDataset, get_normalizer, load_split_frames, make_loader,  # noqa: E402
                      make_optimizer, predict, subset, summarize, train_model)


def run_name(model: str, protocol: str, quick: bool, shuffled: bool, tag: str = "") -> str:
    return "__".join([model, protocol] + (["quick"] if quick else []) + (["shuffled"] if shuffled else [])
                     + ([tag] if tag else []))


def plot_curves(history: dict, title: str, out) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="train loss")
    axes[0].plot(ep, history["val_loss"], label="val loss")
    axes[0].axvline(history["best_epoch"], color="grey", ls="--", lw=1, label="best epoch")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(ep, history["val_auroc"], label="val AUROC")
    axes[1].plot(ep, history["val_eer"], label="val EER")
    axes[1].plot(ep, history["val_bal_acc"], label="val bal. acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def train_run(cfg, protocol: str, model_name: str, quick: bool, shuffle_labels: bool, tag: str = "",
              save: bool = True, log=print) -> dict:
    """Train one run; returns {'run', 'history', 'val_metrics', ...}. Used by 06 and 07."""
    tr = cfg.train
    seed = int(cfg.project.seed)
    set_seed(seed)
    paths = Paths(cfg).ensure()
    device = get_device(cfg)
    feat_dir = paths.feature_dir(cfg)
    store = FeatureStore(feat_dir)
    split_dir = paths.splits / protocol
    frames = load_split_frames(split_dir)
    summary = load_json(split_dir / "summary.json")
    if summary.get("feature_tag") != feat_dir.name:
        log(f"note: split was built with features {summary.get('feature_tag')}, training on {feat_dir.name} "
            "(same excerpt ids; the normalizer is fitted on this protocol's TRAIN excerpts if missing)")
    norm = get_normalizer(store, feat_dir, protocol, frames["train"], int(cfg.spectrogram.norm_max_excerpts), seed)

    train_df, val_df = frames["train"], frames["val"]
    epochs = int(tr.epochs)
    if quick:
        train_df = subset(train_df, int(cfg.quick.train_subset), seed)
        val_df = subset(val_df, int(cfg.quick.eval_subset), seed)
        epochs = int(cfg.quick.epochs)
    labels, val_labels = train_df["label"].to_numpy(), None
    if shuffle_labels:  # train AND val: otherwise epoch/threshold selection on true val labels leaks the classes
        labels = np.random.default_rng(seed + 1).permutation(labels)
        val_labels = np.random.default_rng(seed + 2).permutation(val_df["label"].to_numpy())
    frames_per_s = cfg.audio.sample_rate / cfg.spectrogram.hop
    crop = int(round(float(tr.train_crop_s) * frames_per_s)) if float(tr.train_crop_s) > 0 else 0
    train_ds = SpectrogramDataset(store, train_df, norm, crop, int(tr.freq_mask), int(tr.time_mask),
                                  train=True, labels=labels, seed=seed)
    val_ds = SpectrogramDataset(store, val_df, norm, labels=val_labels)
    nw = int(cfg.runtime.num_workers)
    train_loader = make_loader(train_ds, int(tr.batch_size), True, nw, seed)
    val_loader = make_loader(val_ds, int(tr.batch_size), False, nw, seed)

    weights = summary.get("class_weights") if cfg.split.balance == "weighted" else None
    if weights:
        weights = {int(k): float(v) for k, v in weights.items()}
    ast_config = AST_TINY if (tr.model == "ast" and tr.ast_tiny) else None
    ast_weights = paths.weights_ast if (tr.model == "ast" and tr.ast_pretrained and ast_config is None) else None
    model = build_model(tr.model, dropout=float(tr.dropout), resnet_mode=tr.resnet_mode,
                        resnet_weights=paths.weights_resnet18 if (tr.model == "resnet18" and tr.resnet_pretrained) else None,
                        ast_weights=ast_weights, ast_grad_checkpointing=bool(tr.ast_grad_checkpointing),
                        ast_config=ast_config).to(device)
    if tr.model == "resnet18" and not tr.resnet_pretrained:
        log("WARNING: resnet18 with RANDOM weights (train.resnet_pretrained = false): code check only")
    if tr.model == "ast" and ast_weights is None:
        log("WARNING: AST with RANDOM weights (train.ast_tiny or ast_pretrained = false): code check only")
    optimizer = make_optimizer(tr.optimizer, model.parameters(), float(tr.lr), float(tr.weight_decay))
    name = run_name(tr.model, protocol, quick, shuffle_labels, tag)
    x0 = train_ds[0][0]
    log(f"run {name} | device {device} | input {tuple(x0.shape)} | train {len(train_ds)} val {len(val_ds)} "
        f"| {count_parameters(model):,} trainable / {count_parameters(model, False):,} params | epochs {epochs}"
        + (" | LABELS SHUFFLED" if shuffle_labels else ""))

    last_path = paths.models / f"{name}_last.pt"

    def save_last(epoch, m, opt, hist):
        if save:
            torch.save({"epoch": epoch, "model_state": m.state_dict(), "optimizer_state": opt.state_dict(),
                        "history": hist}, last_path)

    t0 = time.time()
    history = train_model(model, train_loader, val_loader, optimizer, device, epochs, int(tr.patience),
                          class_weights=weights, amp=bool(tr.amp), grad_clip=float(tr.grad_clip),
                          restore_best=True, log=log, epoch_callback=save_last)
    history["train_time_s"] = time.time() - t0
    yv, pv, _ = predict(model, val_loader, device, bool(tr.amp))
    val_m = metrics.all_metrics(yv, pv)
    history.update({"run": name, "protocol": protocol, "model": tr.model, "quick": quick,
                    "shuffled_labels": shuffle_labels, "val_threshold": val_m["eer_threshold"],
                    "val_metrics_restored": {k: val_m[k] for k in ("eer", "auroc", "bal_acc@0.5")},
                    "n_train": len(train_ds), "n_val": len(val_ds), "feature_tag": feat_dir.name,
                    "config": {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}})
    if save:
        torch.save({"model_state": model.state_dict(), "model": tr.model, "dropout": float(tr.dropout),
                    "resnet_mode": tr.resnet_mode, "ast_config": ast_config, "protocol": protocol, "run": name,
                    "val_threshold": val_m["eer_threshold"], "feature_tag": feat_dir.name,
                    "quick": quick, "shuffled_labels": shuffle_labels}, paths.models / f"{name}.pt")
        save_json(history, paths.histories / f"{name}.json")
        plot_curves(history, name, paths.plots / f"curves_{name}.png")
    log(f"\n{summarize(history)} | {history['train_time_s']:.0f} s")
    return {"run": name, "history": history, "val_metrics": val_m}


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--protocol", default=None, help="split folder name under processed/splits (default train.protocol)")
    p.add_argument("--model", default=None, help="small_cnn | resnet18 | ast (default train.model)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="force quick-check mode")
    g.add_argument("--full", action="store_true", help="force a full run")
    p.add_argument("--shuffle-labels", action="store_true", help="sanity check: permute TRAIN and VAL labels")
    p.add_argument("--tag", default="", help="extra suffix for the run name")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    if args.model:
        cfg = apply_cli_overrides(cfg, [f'train.model="{args.model}"'])
    quick = True if args.quick else (False if args.full else bool(cfg.runtime.quick_check))
    protocol = args.protocol or cfg.train.protocol
    print_header(f"Step 06: train {cfg.train.model} on {protocol}" + (" (QUICK CHECK)" if quick else ""))
    if not quick and get_device(cfg).type == "cpu":
        print("WARNING: full run on CPU. This will be slow; on wICE use slurm/train_gpu.slurm.")
    out = train_run(cfg, protocol, cfg.train.model, quick, args.shuffle_labels, args.tag)
    print(f"Saved artifacts/models/{out['run']}.pt, histories/{out['run']}.json, plots/curves_{out['run']}.png")
    if quick:
        print(PIPELINE_DISCLAIMER)


if __name__ == "__main__":
    main()
