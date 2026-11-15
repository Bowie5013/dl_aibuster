"""
Step 02 - Explore the metadata and a sample of the audio.

Counts per class / generator / dataset (files and minutes), durations, sample
rates, channels, formats/subtypes, and loudness / silence / bandwidth statistics on
up to explore.max_files_per_group files per (dataset, generator). Everything is on
the RAW files: this is the "before" picture; shortcut_audit.py compares it with the
normalized audio.

Output: artifacts/explore/*.csv, plots/explore_counts.png, plots/explore_durations.png,
        plots/explore_loudness.png
Next:   shortcut_audit.py, 03_make_spectrograms.py
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import audio as A  # noqa: E402
from common import (Paths, apply_cli_overrides, base_argparser, load_config, load_metadata,  # noqa: E402
                    print_header)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    out = paths.artifacts / "explore"
    out.mkdir(exist_ok=True)
    print_header("Step 02: explore the data")
    meta = load_metadata(paths.metadata_csv)
    meta["minutes"] = meta["duration"] / 60
    meta["cls"] = meta["label"].map({0: "human", 1: "AI"})

    counts = meta.groupby(["dataset", "generator", "cls"]).agg(files=("track_id", "size"),
                                                                 groups=("group_id", "nunique"),
                                                                 minutes=("minutes", "sum")).reset_index()
    counts.to_csv(out / "counts.csv", index=False)
    print(counts.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nclass totals: {meta.groupby('cls').size().to_dict()} files, "
          f"{meta.groupby('cls')['minutes'].sum().round(1).to_dict()} minutes")
    for col in ("sample_rate", "channels", "format", "subtype"):
        if col in meta.columns:
            tab = pd.crosstab((meta["dataset"] + " / " + meta["cls"]).rename("dataset / class"), meta[col].astype(str))
            tab.to_csv(out / f"by_{col}.csv")
            print(f"\n{col}:\n{tab.to_string()}")
    dur = meta.groupby(["dataset", "cls"])["duration"].describe()[["min", "50%", "max"]]
    print(f"\nduration (s):\n{dur.round(2).to_string()}")

    k = int(cfg.explore.max_files_per_group)
    shuffled = meta.sample(frac=1.0, random_state=int(cfg.project.seed))
    sample = shuffled[shuffled.groupby(["dataset", "generator"]).cumcount() < k]
    rows = []
    for r in tqdm(list(sample.itertuples(index=False)), desc="loudness", unit="file"):
        try:
            x, sr = A.read_audio(r.path)
        except Exception as e:  # noqa: BLE001
            rows.append({"track_id": r.track_id, "error": str(e)})
            continue
        y = A.to_mono(x)
        lead, trail = A.silence_edges(y, sr)
        lufs = A.lufs(y, sr)
        rows.append({"track_id": r.track_id, "dataset": r.dataset, "generator": r.generator, "cls": r.cls,
                     "rms_db": A.rms_db(y), "lufs": np.nan if lufs is None else lufs, "peak": float(np.abs(x).max()),
                     "clip_frac": A.clipping_fraction(np.abs(x).max(axis=1)), "lead_silence_s": lead,
                     "trail_silence_s": trail, "bandwidth_hz": A.bandwidth_hz(y, sr)})
    loud = pd.DataFrame(rows)
    loud.to_csv(out / "loudness_sample.csv", index=False)
    stats = loud.groupby(["dataset", "generator"])[["rms_db", "lufs", "peak", "clip_frac", "bandwidth_hz"]].median()
    print(f"\nmedians on a sample of <= {k} files per (dataset, generator):\n{stats.round(2).to_string()}")

    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(counts)), 4))
    lbl = counts["dataset"] + "\n" + counts["generator"]
    ax.bar(lbl, counts["files"], color=["tab:blue" if c == "human" else "tab:red" for c in counts["cls"]])
    ax.set_ylabel("files")
    ax.set_title("Files per dataset / generator (blue = human, red = AI)")
    plt.xticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / "explore_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for (ds, c), g in meta.groupby(["dataset", "cls"]):
        ax.hist(g["duration"].clip(upper=300), bins=40, alpha=0.5, label=f"{ds} {c}")
    ax.set_xlabel("duration (s, clipped at 300)")
    ax.set_ylabel("files")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / "explore_durations.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (ds, gen), g in loud.groupby(["dataset", "generator"]):
        axes[0].hist(g["rms_db"], bins=25, alpha=0.5, label=f"{ds}/{gen}")
        axes[1].hist(g["bandwidth_hz"] / 1000, bins=25, alpha=0.5, label=f"{ds}/{gen}")
    axes[0].set_xlabel("RMS (dBFS)")
    axes[1].set_xlabel("bandwidth (kHz, -60 dB)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(paths.plots / "explore_loudness.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {out}/*.csv and plots/explore_*.png")


if __name__ == "__main__":
    main()
