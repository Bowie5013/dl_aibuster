"""
Step 05 - Inspect the dataloaders of every protocol before training.

Prints, per protocol and split: number of excerpts, batches per epoch, the shape and
value range of a batch (after the train-only normalization), and the AI fraction per
training batch (balanced training set -> ~0.5; val/test keep their natural ratio).
Also times a few batches, so a slow filesystem shows up before a GPU job waits on it.

Output: plots/batch_balance.png
Next:   06_train.py
"""

from __future__ import annotations

import math
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import Paths, apply_cli_overrides, base_argparser, load_config, print_header  # noqa: E402
from spectrogram import FeatureStore, Normalizer, normalizer_path  # noqa: E402
from training import SpectrogramDataset, load_split_frames, make_loader  # noqa: E402


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--max-batches", type=int, default=10, help="training batches to look at per protocol")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    feat_dir = paths.feature_dir(cfg)
    store = FeatureStore(feat_dir)
    bs, nw, seed = int(cfg.train.batch_size), int(cfg.runtime.num_workers), int(cfg.project.seed)
    print_header(f"Step 05: dataloaders (batch {bs}, workers {nw}, features {feat_dir.name})")
    protocols = sorted(d.name for d in paths.splits.iterdir() if d.is_dir())
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for prot in protocols:
        frames = load_split_frames(paths.splits / prot)
        norm = Normalizer.load(normalizer_path(feat_dir, prot))
        print(f"\n[{prot}]")
        for name, df in frames.items():
            print(f"  {name:9s} {len(df):6d} excerpts -> {math.ceil(len(df) / bs):4d} batches/epoch | "
                  f"AI ratio {df['label'].mean():.2f}")
        loader = make_loader(SpectrogramDataset(store, frames["train"], norm, train=True), bs, True, nw, seed)
        fracs, t0 = [], time.time()
        for i, (x, y, _) in enumerate(loader):
            if i == 0:
                print(f"  batch: x {tuple(x.shape)} {x.dtype}, y {tuple(y.shape)} | x mean {x.mean():.2f} "
                      f"std {x.std():.2f} min {x.min():.2f} max {x.max():.2f}")
            fracs.append(float(y.float().mean()))
            if i + 1 >= args.max_batches:
                break
        dt = (time.time() - t0) / max(len(fracs), 1)
        print(f"  AI fraction in first {len(fracs)} train batches: {np.round(fracs, 2).tolist()} "
              f"(mean {np.mean(fracs):.2f}) | {dt * 1000:.0f} ms/batch")
        ax.plot(range(1, len(fracs) + 1), fracs, marker="o", label=prot)
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_xlabel("training batch")
    ax.set_ylabel("AI fraction")
    ax.set_ylim(0, 1)
    ax.set_title("Class balance per training batch")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / "batch_balance.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {paths.plots / 'batch_balance.png'}")


if __name__ == "__main__":
    main()
