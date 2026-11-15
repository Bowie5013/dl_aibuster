"""
Step 04 - Build the three split protocols at TRACK level, save them as index files,
balance the training set only and fit the per-protocol normalization statistics
on TRAIN excerpts only.

Protocols (splits.py):
  in_domain                    random group-level train/val/test over all data
  gen_heldout__<G>             train/val without generator G; test = G + human
                               (+ test_seen = seen generators on the same human tracks)
  cross__<A>__to__<B>          train/val on datasets A, test on datasets B

Each protocol folder holds train/val/test(.csv) excerpt index files (ids, not data),
summary.json, and a class/generator table. Leakage assertions run inside the split
functions, so a bad split stops this script.

Output: processed/splits/<protocol>/*.csv, processed/features/<tag>/norm_<protocol>.npz,
        plots/split_tables.png
Next:   05_inspect_dataloaders.py, 06_train.py
"""

from __future__ import annotations

import shutil

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import splits as S  # noqa: E402
from common import (Paths, apply_cli_overrides, base_argparser, load_config, load_metadata,  # noqa: E402
                    print_header, save_json)
from spectrogram import FeatureStore, fit_normalizer, normalizer_path  # noqa: E402


def build_protocols(meta: pd.DataFrame, cfg) -> list[S.SplitResult]:
    sp, seed = cfg.split, int(cfg.project.seed)
    out = [S.make_in_domain(meta, sp.val_frac, sp.test_frac, seed, sp.group_col)]
    ai_gens = sorted(set(meta.loc[meta["label"] == 1, "generator"]))
    held = ai_gens if list(sp.heldout_generators) == ["all"] else list(sp.heldout_generators)
    for g in held:
        try:
            out.append(S.make_generator_heldout(meta, g, sp.val_frac, sp.test_frac, seed, sp.group_col,
                                                int(sp.min_heldout_test_tracks)))
        except S.SplitError as e:  # a protocol that cannot be built is reported, not faked
            print(f"SKIPPED gen_heldout__{g}: {e}")
    for c in sp.cross_dataset:
        try:
            out.append(S.make_cross_dataset(meta, list(c["train"]), list(c["test"]), sp.val_frac, seed, sp.group_col))
        except S.SplitError as e:
            print(f"SKIPPED cross-dataset {c}: {e}")
    return out


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    print_header("Step 04: track-level splits, train-only balancing and normalization")
    meta = load_metadata(paths.metadata_csv)
    feat_dir = paths.feature_dir(cfg)
    store = FeatureStore(feat_dir)
    excerpts = store.index
    missing = set(meta["track_id"]) - set(excerpts["track_id"])
    if missing:
        print(f"{len(missing)} tracks have no excerpts (too short / unreadable, see skipped.csv); "
              "they are left out of every split")

    results = build_protocols(meta[meta["track_id"].isin(set(excerpts["track_id"]))], cfg)
    tables, seed = [], int(cfg.project.seed)
    for res in results:
        ex = S.expand_to_excerpts(res, excerpts)
        ex, weights = S.apply_balancing(ex, cfg.split.balance, seed)
        out = paths.splits / res.name
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for name, df in ex.items():
            df.to_csv(out / f"{name}.csv", index=False)
        table = S.class_generator_table(ex)
        table.to_csv(out / "class_generator_table.csv", index=False)
        table["protocol"] = res.name
        tables.append(table)

        norm = fit_normalizer(store.get, ex["train"]["excerpt_id"], int(cfg.spectrogram.norm_max_excerpts), seed)
        norm.save(normalizer_path(feat_dir, res.name), res.name, len(ex["train"]))
        summary = {**res.info, "name": res.name, "balance": cfg.split.balance, "class_weights": weights,
                   "feature_tag": feat_dir.name,
                   "n_excerpts": {k: len(v) for k, v in ex.items()},
                   "n_tracks": {k: int(v["track_id"].nunique()) for k, v in ex.items()},
                   "class_ratio_ai": {k: float(v["label"].mean()) for k, v in ex.items()},
                   "generators": {k: sorted(v["generator"].unique().tolist()) for k, v in ex.items()},
                   "datasets": {k: sorted(v["dataset"].unique().tolist()) for k, v in ex.items()}}
        save_json(summary, out / "summary.json")
        print(f"\n[{res.name}]  (leakage checks passed)")
        for k, v in ex.items():
            print(f"  {k:9s} {len(v):6d} excerpts {v['track_id'].nunique():5d} tracks | AI ratio "
                  f"{v['label'].mean():.2f} | gens {sorted(v['generator'].unique())}")
        if weights:
            print(f"  class weights (train): {weights}")

    all_tables = pd.concat(tables)
    all_tables.to_csv(paths.splits / "all_class_generator_tables.csv", index=False)
    pivot = all_tables.pivot_table(index=["protocol", "split"], columns="generator", values="n",
                                   aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(1.2 * pivot.shape[1] + 4, 0.32 * len(pivot) + 1.5))
    ax.axis("off")
    ax.table(cellText=pivot.values, rowLabels=[f"{a} | {b}" for a, b in pivot.index],
             colLabels=list(pivot.columns), loc="center")
    ax.set_title("Excerpts per protocol / split / generator (train after balancing)")
    plt.tight_layout()
    plt.savefig(paths.plots / "split_tables.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {len(results)} protocols under {paths.splits} and {paths.plots / 'split_tables.png'}")


if __name__ == "__main__":
    main()
