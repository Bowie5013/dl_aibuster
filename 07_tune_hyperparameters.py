"""
Step 07 - Config-driven hyperparameter search, one trial per Slurm array task.
Selection uses the VALIDATION split of tune.protocol only; the test split is never read.

  python 07_tune_hyperparameters.py --list                 # write trials.csv, print the array range
  python 07_tune_hyperparameters.py --prepare              # features + normalizer for every n_fft/hop in the space
  python 07_tune_hyperparameters.py --trial-id 3           # run one trial (Slurm: $SLURM_ARRAY_TASK_ID)
  python 07_tune_hyperparameters.py --summarize            # results.csv + plot + best settings

Search space: [tune.space] in config/default.toml (lr, batch size, optimizer, weight decay,
dropout, n_fft/hop, train crop length, SpecAugment masks). 'random' draws tune.n_trials
combinations with the project seed; 'grid' takes the full product.
Each trial writes its own JSON (no concurrent writes to one CSV from array tasks).

Output: artifacts/tuning/trials.csv, artifacts/tuning/trial_XXX.json, artifacts/tuning/results.csv,
        plots/tuning_summary.png
"""

from __future__ import annotations

import importlib.util
import itertools
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (ROOT, Paths, apply_cli_overrides, base_argparser, load_config, load_json,  # noqa: E402
                    load_metadata, print_header, save_json)

TRAIN_KEYS = ("lr", "batch_size", "optimizer", "weight_decay", "dropout", "train_crop_s", "freq_mask", "time_mask")


def _load_step(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", "").lstrip("0123456789_"), ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_trials(cfg) -> pd.DataFrame:
    space = {k: list(v) for k, v in cfg.tune.space.items()}
    keys = sorted(space)
    if cfg.tune.search == "grid":
        combos = list(itertools.product(*(space[k] for k in keys)))
    else:
        rng = np.random.default_rng(int(cfg.project.seed))
        seen, combos = set(), []
        total = int(np.prod([len(space[k]) for k in keys]))
        while len(combos) < min(int(cfg.tune.n_trials), total):
            c = tuple(space[k][int(rng.integers(len(space[k])))] for k in keys)
            if c not in seen:
                seen.add(c)
                combos.append(c)
    df = pd.DataFrame(combos, columns=keys)
    df.insert(0, "trial", range(len(df)))
    return df


def trial_overrides(row: dict) -> list[str]:
    sets = []
    for k in TRAIN_KEYS:
        if k in row:
            v = row[k]
            sets.append(f'train.{k}="{v}"' if isinstance(v, str) else f"train.{k}={v}")
    if "spec" in row:
        n_fft, hop = (int(x) for x in str(row["spec"]).split("/"))
        sets += [f"spectrogram.n_fft={n_fft}", f"spectrogram.hop={hop}", f"spectrogram.win_length={n_fft}"]
    return sets


def main():
    p = base_argparser(__doc__.splitlines()[1])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--trial-id", type=int, nargs="?", const=-1)
    g.add_argument("--summarize", action="store_true")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    trials_csv = paths.tuning / "trials.csv"
    protocol = cfg.tune.protocol

    if args.list:
        trials = make_trials(cfg)
        trials.to_csv(trials_csv, index=False)
        print(trials.to_string(index=False))
        print(f"\n{len(trials)} trials -> sbatch --array=0-{len(trials) - 1} slurm/tune_array.slurm")
        return

    trials = pd.read_csv(trials_csv) if trials_csv.exists() else make_trials(cfg)
    if args.prepare:
        print_header("Step 07: prepare features for every spectrogram setting in the search space")
        step03 = _load_step("03_make_spectrograms.py")
        from spectrogram import FeatureStore, fit_normalizer, normalizer_path
        from training import load_split_frames
        meta = load_metadata(paths.metadata_csv)
        train_ids = load_split_frames(paths.splits / protocol)["train"]["excerpt_id"]
        for spec in sorted(trials["spec"].unique()) if "spec" in trials else []:
            scfg = apply_cli_overrides(cfg, trial_overrides({"spec": spec}))
            fdir = paths.feature_dir(scfg)
            if not (fdir / "index.csv").exists():
                print(f"computing features for {spec} -> {fdir.name}")
                step03.make_features(scfg, meta, fdir)
            store = FeatureStore(fdir)
            missing = set(train_ids) - set(store.index["excerpt_id"])
            if missing:
                raise SystemExit(f"{len(missing)} train excerpts of '{protocol}' missing in {fdir.name}: audio "
                                 "settings differ from the split (re-run 03 + 04 with the same [audio] block)")
            if not normalizer_path(fdir, protocol).exists():
                norm = fit_normalizer(store.get, train_ids, int(cfg.spectrogram.norm_max_excerpts), int(cfg.project.seed))
                norm.save(normalizer_path(fdir, protocol), protocol, len(train_ids))
            print(f"  {spec}: features + normalizer for '{protocol}' ready ({fdir.name})")
        return

    if args.trial_id is not None:
        tid = args.trial_id if args.trial_id >= 0 else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        row = trials.iloc[tid].to_dict()
        tcfg = apply_cli_overrides(cfg, trial_overrides(row) + [f"train.epochs={int(cfg.tune.epochs)}"])
        if not (paths.feature_dir(tcfg) / "index.csv").exists():
            raise SystemExit(f"features for trial {tid} ({row.get('spec')}) missing: run 07 --prepare first")
        print_header(f"Step 07: trial {tid}/{len(trials) - 1} on {protocol} (validation only): {row}")
        train_run = _load_step("06_train.py").train_run
        out = train_run(tcfg, protocol, tcfg.train.model, bool(cfg.runtime.quick_check), False,
                        tag=f"trial{tid:03d}", save=False)
        h, vm = out["history"], out["val_metrics"]
        i = h["best_epoch"] - 1
        save_json({**row, "protocol": protocol, "model": tcfg.train.model, "best_epoch": h["best_epoch"],
                   "epochs_run": len(h["train_loss"]), "val_loss": h["val_loss"][i], "val_auroc": vm["auroc"],
                   "val_eer": vm["eer"], "val_bal_acc": vm["bal_acc@0.5"], "train_time_s": h["train_time_s"],
                   "quick": bool(cfg.runtime.quick_check)}, paths.tuning / f"trial_{tid:03d}.json")
        print(f"trial {tid}: val EER {vm['eer']:.3f} AUROC {vm['auroc']:.3f}")
        return

    print_header("Step 07: summarize the search (validation metrics only)")
    res = pd.DataFrame([load_json(f) for f in sorted(paths.tuning.glob("trial_*.json"))])
    if res.empty:
        raise SystemExit("no trial_*.json yet")
    res = res.sort_values(["val_eer", "val_loss"]).reset_index(drop=True)
    res.to_csv(paths.tuning / "results.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    params = [c for c in trials.columns if c != "trial" and res[c].nunique() > 1] if len(res) else []
    if params:
        fig, axes = plt.subplots(1, len(params), figsize=(2.6 * len(params), 3.2), sharey=True, squeeze=False)
        for ax, c in zip(axes[0], params):
            cats = sorted(res[c].astype(str).unique())
            for j, v in enumerate(cats):
                ys = res.loc[res[c].astype(str) == v, "val_eer"]
                ax.scatter(np.full(len(ys), j) + np.random.default_rng(j).uniform(-0.1, 0.1, len(ys)), ys, s=18)
            ax.set_xticks(range(len(cats)), cats, rotation=45, fontsize=7)
            ax.set_title(c, fontsize=9)
        axes[0][0].set_ylabel("validation EER (lower is better)")
        fig.suptitle(f"Tuning on '{protocol}' validation ({len(res)} trials)")
        plt.tight_layout()
        plt.savefig(paths.plots / "tuning_summary.png", dpi=150)
        plt.close(fig)
    best = res.iloc[0].to_dict()
    print("\nBest trial (paste into [train] / [spectrogram] of config/default.toml, then train with 06):")
    for s in trial_overrides({k: best[k] for k in trials.columns if k in best and k != "trial"}):
        print("  " + s)
    print(f"\nSaved {paths.tuning / 'results.csv'} and plots/tuning_summary.png")


if __name__ == "__main__":
    main()
