"""
Poster figure: spectrograms of one human track and three generators given the SAME text prompt.
Needs the real audio (data/ + processed/metadata.csv); CPU only. Run from the repo folder:

    python poster/make_spectrograms.py
    python poster/make_spectrograms.py --human 2 --prompt 5      # other tracks, if a panel looks empty

Same functions as step 03, so the panels show what the CNN gets. Output: poster/figures/spectrograms.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audio as A  # noqa: E402
from common import Paths, load_config, load_metadata  # noqa: E402
from spectrogram import compute_spectrogram  # noqa: E402

GENERATORS = {"MusicGen_medium": "MusicGen", "stable_audio_open": "Stable Audio", "musicldm": "MusicLDM"}


def main():
    p = argparse.ArgumentParser(description="Spectrogram figure for the poster")
    p.add_argument("--config", default="config/gpu_pc.toml")
    p.add_argument("--human", type=int, default=1, help="random seed that picks the human track")
    p.add_argument("--prompt", type=int, default=0, help="index of the text prompt shared by the AI clips")
    p.add_argument("--generators", nargs=3, default=list(GENERATORS))
    args = p.parse_args()

    cfg = load_config(args.config)
    meta = load_metadata(Paths(cfg).metadata_csv)
    ai, human = meta[meta["label"] == 1], meta[meta["label"] == 0]
    ai = ai[ai["generator"].isin(args.generators)]
    by_prompt = ai.pivot_table(index="group_id", columns="generator", values="path", aggfunc="first").dropna()
    clips = by_prompt.iloc[args.prompt]
    panels = [("Human", human.sample(1, random_state=args.human)["path"].iloc[0])]
    panels += [(GENERATORS.get(g, g), clips[g]) for g in args.generators]

    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 4, figsize=(9.1, 2.1), sharey=True)
    for ax, (name, path) in zip(axes, panels):
        x, sr = A.read_audio(path)
        y, sr = A.normalize_waveform(x, sr, cfg)
        clip = A.cut_excerpts(y, sr, float(cfg.audio.excerpt_s), 1, 0.0)[0][1]
        spec = compute_spectrogram(clip, cfg).numpy()[0]
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=-float(cfg.spectrogram.top_db), vmax=0,
                  extent=[0, float(cfg.audio.excerpt_s), 0, sr / 2000])
        ax.set_title(name, fontsize=16, fontweight="bold")
        ax.set_xticks([0, 5])
        ax.tick_params(labelsize=13)
        print(f"{name}: {path}")
    axes[0].set_ylabel("kHz", fontsize=14)
    fig.supxlabel("Time (s)", fontsize=14, y=0.04)
    fig.tight_layout(pad=0.3)
    out = ROOT / "poster" / "figures" / "spectrograms.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
