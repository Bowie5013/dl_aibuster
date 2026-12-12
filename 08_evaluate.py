"""
Step 08 - Test-set evaluation of every trained run (all protocols).

For each checkpoint: predict the protocol's TEST split (and test_seen for the
generator-held-out protocols), using the threshold chosen on VALIDATION (val EER
threshold) for balanced accuracy and the confusion matrix. Reported at excerpt level
and at track level (mean P(AI) over a track's excerpts), with 95% bootstrap CIs
over tracks for EER and AUROC.

Second operating point (--human-fpr, default 5%): a threshold fitted on the HUMAN
validation clips only, so that this fraction of them is flagged as AI. The human class
is the same in every protocol, so this threshold does not depend on which generators
were seen; columns TPR@<p>%FPR (AI detected), FPR@<p>%FPR (human false alarms actually
reached on test, should be close to <p>%) and BalAcc@<p>%FPR.

Output: artifacts/results/<run>/{metrics.json, per_generator.csv, predictions.csv}
        artifacts/results/comparison_<model>[_quick].{csv,md,tex}   (report / poster table)
        plots/roc_<model>.png, plots/det_<model>.png, plots/confusion_<run>.png,
        plots/per_generator_<model>.png
"""

from __future__ import annotations

import fnmatch

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import norm as gauss  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import metrics  # noqa: E402
from common import (PIPELINE_DISCLAIMER, Paths, apply_cli_overrides, base_argparser, get_device,  # noqa: E402
                    load_config, print_header, save_json)
from model import build_model  # noqa: E402
from spectrogram import FeatureStore, Normalizer, normalizer_path  # noqa: E402
from training import SpectrogramDataset, load_split_frames, make_loader, predict, subset  # noqa: E402


def bootstrap_ci(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """95% CI of EER and AUROC, resampling TRACKS (excerpts of a track are not independent)."""
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    tracks = df.groupby("track_id")
    keys = list(tracks.groups)
    idx = [tracks.indices[k] for k in keys]
    y, s = df["label"].to_numpy(), df["score"].to_numpy()
    eers, aucs = [], []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(keys), len(keys))])
        if len(np.unique(y[pick])) < 2:
            continue
        eers.append(metrics.eer(y[pick], s[pick])[0])
        aucs.append(metrics.auroc(y[pick], s[pick]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [np.nan, np.nan]  # noqa: E731
    return {"eer_ci95": q(eers), "auroc_ci95": q(aucs), "n_boot": len(eers)}


def evaluate_split(model, store, norm, df, device, batch_size, nw, seed, thr, amp, n_boot):
    loader = make_loader(SpectrogramDataset(store, df, norm), batch_size, False, nw, seed)
    y, p, _ = predict(model, loader, device, amp)
    pred = df[["excerpt_id", "track_id", "group_id", "label", "generator", "dataset"]].copy()
    pred["score"] = p
    assert (pred["label"].to_numpy() == y).all()
    ex = {**metrics.all_metrics(y, p, thr), **bootstrap_ci(pred, n_boot, seed)}
    trk = pred.groupby(["track_id", "label", "generator", "dataset"], as_index=False)["score"].mean()
    tr = metrics.all_metrics(trk["label"], trk["score"], thr)
    return pred, ex, tr


def plot_confusion(cm, title, out):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["human", "AI"])
    ax.set_yticks([0, 1], ["human", "AI"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close(fig)


def plot_curves(curves: dict, model: str, paths, suffix: str):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUROC {metrics.auroc(y, s):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
    ax.set_xlabel("false positive rate (human flagged as AI)")
    ax.set_ylabel("true positive rate (AI detected)")
    ax.set_title(f"ROC - {model}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / f"roc_{model}{suffix}.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        fnr = 1 - tpr
        ok = (fpr > 0) & (fpr < 1) & (fnr > 0) & (fnr < 1)
        if ok.sum() >= 2:
            ax.plot(gauss.ppf(fpr[ok]), gauss.ppf(fnr[ok]), label=f"{name} (EER {metrics.eer(y, s)[0]:.2f})")
    ax.plot(gauss.ppf([0.005, 0.5]), gauss.ppf([0.005, 0.5]), color="grey", lw=0.8, ls="--")
    ax.set_xticks(gauss.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_yticks(gauss.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_xlim(gauss.ppf(0.005), gauss.ppf(0.5))
    ax.set_ylim(gauss.ppf(0.005), gauss.ppf(0.5))
    ax.set_xlabel("false alarm rate (%)")
    ax.set_ylabel("miss rate (%)")
    ax.set_title(f"DET - {model}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / f"det_{model}{suffix}.png", dpi=300)
    plt.close(fig)


def plot_per_generator(table: pd.DataFrame, model: str, paths, suffix: str):
    ai = table[table["generator"] != "human"]
    if ai.empty:
        return
    piv = ai.pivot_table(index="generator", columns="run_split", values="rate_pred_ai")
    ax = piv.plot.bar(figsize=(max(6, 1.2 * len(piv)), 4), rot=0)
    ax.set_ylabel("detection rate at val threshold")
    ax.set_ylim(0, 1)
    ax.set_title(f"Per-generator detection - {model}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / f"per_generator_{model}{suffix}.png", dpi=300)
    plt.close()


def markdown_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(md) + "\n"


def seed_summary(comp: pd.DataFrame, metric_cols: list[str] | None = None) -> pd.DataFrame:
    """One row per (protocol, split): 'mean +/- std (n runs)' of each metric over the runs (seeds)."""
    metric_cols = metric_cols or ["EER", "AUROC", "BalAcc@valthr", "track_EER"]
    rows = []
    for (protocol, split), g in comp.groupby(["protocol", "split"], sort=True):
        row = {"protocol": protocol, "split": split, "runs": len(g)}
        for c in metric_cols:
            v = g[c].astype(float)
            row[c] = f"{v.mean():.3f} +/- {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
        rows.append(row)
    return pd.DataFrame(rows, columns=["protocol", "split", "runs"] + metric_cols)


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--model", default=None, help="evaluate runs of this model (default train.model)")
    p.add_argument("--runs", default="*", help="glob over run names, e.g. '*in_domain*'")
    p.add_argument("--quick", action="store_true", help="evaluate *__quick runs (subset of test)")
    p.add_argument("--include-shuffled", action="store_true")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--name", default="", help="suffix for the comparison files (e.g. 'sanity')")
    p.add_argument("--human-fpr", type=float, default=0.05,
                   help="false-alarm rate on HUMAN val clips that fixes the second threshold (default 0.05)")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    hp = f"{100 * args.human_fpr:g}%FPR"  # column suffix, e.g. 'TPR@5%FPR'
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    model_name = args.model or cfg.train.model
    device, seed = get_device(cfg), int(cfg.project.seed)
    print_header(f"Step 08: evaluate {model_name} runs" + (" (QUICK)" if args.quick else ""))

    ckpts = []
    for f in sorted(paths.models.glob(f"{model_name}__*.pt")):
        name = f.stem
        if name.endswith("_last") or not fnmatch.fnmatch(name, args.runs):
            continue
        if ("__quick" in name) != args.quick or ("__shuffled" in name and not args.include_shuffled):
            continue
        ckpts.append(f)
    if not ckpts:
        raise SystemExit(f"no checkpoints matching {model_name}__{args.runs} in {paths.models}; run 06_train.py first")

    rows, curves, gen_tables = [], {}, []
    feat_dir = paths.feature_dir(cfg)
    store = FeatureStore(feat_dir)
    for f in ckpts:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        run, protocol, thr = ck["run"], ck["protocol"], float(ck["val_threshold"])
        if ck["feature_tag"] != feat_dir.name:
            print(f"skip {run}: trained on features {ck['feature_tag']}, config points to {feat_dir.name}")
            continue
        model = build_model(ck["model"], dropout=ck["dropout"], resnet_mode=ck["resnet_mode"],
                            resnet_weights=None, ast_config=ck.get("ast_config")).to(device)
        model.load_state_dict(ck["model_state"])
        norm = Normalizer.load(normalizer_path(feat_dir, protocol))
        frames = load_split_frames(paths.splits / protocol)
        out = paths.results / run
        out.mkdir(parents=True, exist_ok=True)
        val_h = frames["val"][frames["val"]["label"] == 0]
        if args.quick:
            val_h = subset(val_h, int(cfg.quick.eval_subset), seed)
        _, pv, _ = predict(model, make_loader(SpectrogramDataset(store, val_h, norm), int(cfg.train.batch_size),
                                              False, int(cfg.runtime.num_workers), seed), device, bool(cfg.train.amp))
        thr_h = metrics.threshold_at_fpr(pv, args.human_fpr)
        res = {"run": run, "protocol": protocol, "val_threshold": thr,
               "human_threshold": {"target_fpr": args.human_fpr, "threshold": thr_h, "n_val_human": len(val_h)}}
        preds = []
        for split in ("test", "test_seen"):
            if split not in frames:
                continue
            df = subset(frames[split], int(cfg.quick.eval_subset), seed) if args.quick else frames[split]
            pred, ex, tr = evaluate_split(model, store, norm, df, device, int(cfg.train.batch_size),
                                          int(cfg.runtime.num_workers), seed, thr, bool(cfg.train.amp), args.bootstrap)
            pred["split"] = split
            preds.append(pred)
            hum = metrics.at_threshold(pred["label"], pred["score"], thr_h)
            res[split] = {"excerpt": ex, "track": tr, "at_human_threshold": hum}
            g = metrics.per_generator(pred, thr)
            g_h = metrics.per_generator(pred, thr_h)[["generator", "rate_pred_ai"]]
            g = g.merge(g_h.rename(columns={"rate_pred_ai": f"rate_pred_ai@{hp}"}), on="generator")
            g["run_split"] = f"{protocol}:{split}"
            g.to_csv(out / f"per_generator_{split}.csv", index=False)
            gen_tables.append(g)
            label = protocol if split == "test" else f"{protocol} (seen gens)"
            curves[label] = (pred["label"].to_numpy(), pred["score"].to_numpy())
            rows.append({"run": run, "protocol": protocol, "split": split, "n_excerpts": ex["n"],
                         "n_ai": ex["n_ai"], "n_human": ex["n_human"], "EER": ex["eer"],
                         "EER_ci95": ex.get("eer_ci95"), "AUROC": ex["auroc"], "AUROC_ci95": ex.get("auroc_ci95"),
                         "BalAcc@valthr": ex["bal_acc@val_thr"], "BalAcc@0.5": ex["bal_acc@0.5"],
                         f"TPR@{hp}": hum["tpr"], f"FPR@{hp}": hum["fpr"], f"BalAcc@{hp}": hum["bal_acc"],
                         "track_EER": tr["eer"], "track_AUROC": tr["auroc"]})
            if split == "test":
                plot_confusion(ex["confusion@val_thr"], f"{run}\nthreshold {thr:.2f} (from val)",
                               paths.plots / f"confusion_{run}.png")
            print(f"{run:55s} {split:9s} n={ex['n']:5d} EER {ex['eer']:.3f} AUROC {ex['auroc']:.3f} "
                  f"BalAcc@val {ex['bal_acc@val_thr']:.3f} | @{hp}: TPR {hum['tpr']:.3f} FPR {hum['fpr']:.3f} "
                  f"| track EER {tr['eer']:.3f}")
        pd.concat(preds).to_csv(out / "predictions.csv", index=False)
        save_json(res, out / "metrics.json")

    suffix = ("_quick" if args.quick else "") + (f"_{args.name}" if args.name else "")
    comp = pd.DataFrame(rows)
    comp.to_csv(paths.results / f"comparison_{model_name}{suffix}.csv", index=False)
    several = comp.duplicated(["protocol", "split"]).any()  # e.g. several seeds per protocol
    metric_cols = ["EER", "AUROC", "BalAcc@valthr", f"TPR@{hp}", f"FPR@{hp}", f"BalAcc@{hp}", "track_EER"]
    cols = (["run"] if several else []) + ["protocol", "split", "n_excerpts"] + metric_cols
    show = comp[cols].copy()
    (paths.results / f"comparison_{model_name}{suffix}.md").write_text(markdown_table(show))
    if several:
        summ = seed_summary(comp, metric_cols)
        summ.to_csv(paths.results / f"summary_{model_name}{suffix}.csv", index=False)
        (paths.results / f"summary_{model_name}{suffix}.md").write_text(markdown_table(summ))
        print(f"\nMean +/- std over runs per protocol and split:\n{markdown_table(summ)}")
    try:  # DataFrame.to_latex needs jinja2, which the cluster modules may not have
        (paths.results / f"comparison_{model_name}{suffix}.tex").write_text(
            show.to_latex(index=False, float_format="%.3f", caption=f"Test results, {model_name}", label=f"tab:{model_name}"))
    except ImportError as e:
        print(f"no .tex table ({e}); python -m pip install --user jinja2 to get it")
    plot_curves(curves, model_name, paths, suffix)
    if gen_tables:
        allg = pd.concat(gen_tables)
        allg.to_csv(paths.results / f"per_generator_{model_name}{suffix}.csv", index=False)
        plot_per_generator(allg, model_name, paths, suffix)
    print(f"\nSaved {paths.results}/comparison_{model_name}{suffix}.(csv|md|tex) and ROC/DET/confusion plots")
    if args.quick:
        print(PIPELINE_DISCLAIMER)


if __name__ == "__main__":
    main()
