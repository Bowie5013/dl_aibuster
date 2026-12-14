"""
Do the generators leave a visible pattern? Many clips per source instead of one (CPU only, real data).

  python compare_generators.py                       # 6 clips per source in the grid, 200 measured
  python compare_generators.py --clips 8 --measure 400 --seed 1

Uses the first 10 s excerpt after the same processing as step 03, i.e. what the CNN gets.
Prompts and human tracks are drawn at random (not hand-picked); every generator gets the SAME prompts.

Output in plots/generators/:
  grid.png      one row per source, one column per prompt (human rows: random tracks)
  spectra.png   median spectrum per generator against human music, and how often a sharp cut-off occurs
  clips.csv     one row per measured clip; summary.csv: one row per source
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import audio as A  # noqa: E402
from common import Paths, base_argparser, load_config, load_metadata, print_header  # noqa: E402
from spectrogram import compute_spectrogram  # noqa: E402

TREBLE_HZ = 5000.0
EDGE_DB = 15.0          # level drop across a narrow band that counts as a sharp cut-off


def excerpt(path: str, cfg) -> tuple[np.ndarray, int]:
    x, sr = A.read_audio(path)
    y, sr = A.normalize_waveform(x, sr, cfg)
    return A.cut_excerpts(y, sr, float(cfg.audio.excerpt_s), 1, 0.0)[0][1], sr


def sharp_edge(freqs: np.ndarray, db: np.ndarray, top_hz: float) -> tuple[float, float]:
    """(largest level drop in dB across a narrow band, frequency where the drop first reaches EDGE_DB).

    Compares the median level in the 400 Hz below and above a frequency; medians ignore single notes.
    The search stops below our own low-pass, so that one is never reported.
    """
    largest, at = 0.0, np.nan
    for f in np.arange(2000.0, top_hz - 700.0, 50.0):
        lo = db[(freqs >= f - 400) & (freqs < f)]
        hi = db[(freqs >= f + 100) & (freqs < f + 500)]
        drop = float(np.median(lo) - np.median(hi))
        if drop >= EDGE_DB and np.isnan(at):
            at = f + 50
        largest = max(largest, drop)
    return largest, at


def pick(meta: pd.DataFrame, n: int, seed: int) -> tuple[dict[str, list[str]], list[str]]:
    """{source: n file paths}: the same random prompts for every generator, random tracks per human dataset."""
    ai, human = meta[meta["label"] == 1], meta[meta["label"] == 0]
    table = ai.pivot_table(index="group_id", columns="generator", values="path", aggfunc="first")
    gens = sorted(table.columns)
    common = table.dropna()
    out, prompts = {}, []
    for name, sub in human.groupby("dataset"):
        out[f"human: {name}"] = sub.sample(min(n, len(sub)), random_state=seed)["path"].tolist()
    if len(common):
        chosen = common.sample(min(n, len(common)), random_state=seed)
        prompts = chosen.index.tolist()
        out.update({g: chosen[g].tolist() for g in gens})
    else:
        print("no prompt is shared by all generators: random clips per generator instead")
        out.update({g: ai[ai["generator"] == g]["path"].sample(
            min(n, int((ai["generator"] == g).sum())), random_state=seed).tolist() for g in gens})
    return out, prompts


def plot_grid(files: dict, prompts: list[str], n: int, cfg, out) -> None:
    fig, axes = plt.subplots(len(files), n, figsize=(2.6 * n, 1.75 * len(files)), sharex=True, sharey=True,
                             squeeze=False)
    for r, (name, paths) in enumerate(files.items()):
        for c in range(n):
            ax = axes[r, c]
            if c < len(paths):
                y, sr = excerpt(paths[c], cfg)
                ax.imshow(compute_spectrogram(y, cfg).numpy()[0], origin="lower", aspect="auto", cmap="magma",
                          vmin=-float(cfg.spectrogram.top_db), vmax=0,
                          extent=[0, float(cfg.audio.excerpt_s), 0, sr / 2000])
            if c == 0:
                ax.set_ylabel(f"{name}\nkHz", fontsize=10)
            if prompts and c < len(prompts) and not name.startswith("human"):
                ax.set_title(f"prompt {prompts[c].split(':')[-1]}", fontsize=7, pad=2)
    for ax in axes[-1]:
        ax.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def measure(files: dict, cfg) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows, specs, freqs = [], [], None
    top = float(cfg.normalization.lowpass_hz) or cfg.audio.sample_rate / 2
    for name, paths in files.items():
        for p in paths:
            try:
                y, sr = excerpt(p, cfg)
            except Exception as e:  # a damaged MP3 must not stop the comparison
                print(f"SKIPPED {p}: {type(e).__name__}: {e}")
                continue
            freqs, db = A.mean_spectrum_db(y, sr)
            power = 10 ** (db / 10)
            db = db - 10 * np.log10(power.sum() + 1e-20)      # relative to the clip's total energy
            drop, at = sharp_edge(freqs, db, top)
            _, trail = A.silence_edges(y, sr, float(cfg.shortcut.silence_db))
            rows.append({"source": name, "path": p, "bandwidth_hz": A.bandwidth_hz(y, sr, -60.0),
                         "treble_db": 10 * np.log10(power[freqs >= TREBLE_HZ].sum() / power.sum() + 1e-20),
                         "edge_db": drop, "edge_hz": at, "trail_silence_s": trail})
            specs.append(db)
        print(f"  {name}: {sum(r['source'] == name for r in rows)} clips")
    return pd.DataFrame(rows), np.stack(specs), freqs


def summarize(clips: pd.DataFrame) -> pd.DataFrame:
    def one(g):
        sharp = g[g["edge_db"] >= EDGE_DB]
        return pd.Series({"clips": len(g), "median_bandwidth_khz": g["bandwidth_hz"].median() / 1000,
                          "median_treble_db": g["treble_db"].median(),
                          "sharp_cutoff_pct": 100 * len(sharp) / len(g),
                          "median_cutoff_khz": sharp["edge_hz"].median() / 1000,
                          "trailing_silence_pct": 100 * (g["trail_silence_s"] > 0.5).mean()})
    return pd.DataFrame({s: one(g) for s, g in clips.groupby("source", sort=False)}).T


def plot_spectra(clips: pd.DataFrame, specs: np.ndarray, freqs: np.ndarray, summary: pd.DataFrame, out) -> None:
    human = clips["source"].str.startswith("human").to_numpy()
    gens = [s for s in summary.index if not s.startswith("human")]
    cols = 3
    nrows = int(np.ceil((len(gens) + 1) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.4 * nrows), squeeze=False)
    flat = axes.ravel()
    for ax, g in zip(flat, gens):
        for mask, color, label in ((human, "#5B7080", "human"), ((clips["source"] == g).to_numpy(), "#0072B2", g)):
            lo, mid, hi = np.percentile(specs[mask], [25, 50, 75], axis=0)
            ax.fill_between(freqs / 1000, lo, hi, color=color, alpha=0.2, lw=0)
            ax.plot(freqs / 1000, mid, color=color, lw=2, label=label)
        ax.set_title(g)
        ax.set_xlabel("kHz")
        ax.set_ylabel("dB (rel. to clip energy)")
        ax.set_ylim(-110, 0)
        ax.grid(color="#DDE5EB")
        ax.legend(frameon=False, loc="lower left")
    ax = flat[len(gens)]
    ax.barh(range(len(summary)), summary["sharp_cutoff_pct"],
            color=["#5B7080" if s.startswith("human") else "#0072B2" for s in summary.index])
    ax.set_yticks(range(len(summary)), summary.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("clips with a sharp cut-off (%)")
    for ax in flat[len(gens) + 1:]:
        ax.axis("off")
    fig.suptitle("Median spectrum and middle 50% of clips, after our processing")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--clips", type=int, default=6, help="columns in the grid")
    p.add_argument("--measure", type=int, default=200, help="clips measured per source")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cfg = load_config(args.config)
    if cfg.spectrogram.kind != "stft":
        raise SystemExit("use a config without ast.toml: the figures need the STFT spectrogram")
    paths = Paths(cfg)
    out = paths.plots / "generators"
    out.mkdir(parents=True, exist_ok=True)
    print_header("Compare generators")
    meta = load_metadata(paths.metadata_csv)

    files, prompts = pick(meta, max(args.clips, args.measure), args.seed)
    plot_grid({k: v[:args.clips] for k, v in files.items()}, prompts, args.clips, cfg, out / "grid.png")
    clips, specs, freqs = measure({k: v[:args.measure] for k, v in files.items()}, cfg)
    summary = summarize(clips)
    clips.to_csv(out / "clips.csv", index=False)
    summary.round(2).to_csv(out / "summary.csv", index_label="source")
    plot_spectra(clips, specs, freqs, summary, out / "spectra.png")
    print("\n" + summary.round(2).to_string())
    print(f"\nSaved grid.png, spectra.png, summary.csv and clips.csv in {out}")


if __name__ == "__main__":
    main()
