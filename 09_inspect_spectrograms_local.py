"""
Step 09 - Look at spectrograms of a few local audio files (laptop, no cluster paths).

Uses the SAME functions as step 03 (audio.load_normalized + spectrogram.compute_spectrogram),
so what you see is what the CNN gets. For each file it prints the shape and dB range and
flags clipping, leading/trailing silence and a bandwidth cutoff (measured on the RAW file at
its native rate, e.g. an MP3 low-pass near 16 kHz or a 16/24 kHz generator that was upsampled).

  python 09_inspect_spectrograms_local.py --human a.wav b.mp3 --ai c.wav d.wav
  python 09_inspect_spectrograms_local.py --from-metadata 4      # 4 random files per class from the metadata csv

Output: plots/spectrogram_grid.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import audio as A  # noqa: E402
from common import Paths, apply_cli_overrides, base_argparser, load_config, load_metadata, print_header  # noqa: E402
from spectrogram import compute_spectrogram  # noqa: E402


def inspect(path: str, cfg) -> tuple[np.ndarray, list[str], str]:
    x, sr = A.read_audio(path)
    y_raw = A.to_mono(x)
    flags = []
    clip = A.clipping_fraction(np.abs(x).max(axis=1))
    if clip > 1e-4:
        flags.append(f"CLIPPING {100 * clip:.2f}%")
    lead, trail = A.silence_edges(y_raw, sr, float(cfg.shortcut.silence_db))
    if lead > 0.5 or trail > 0.5:
        flags.append(f"SILENCE lead {lead:.1f}s trail {trail:.1f}s")
    bw = A.bandwidth_hz(y_raw, sr, float(cfg.shortcut.bandwidth_rel_db))
    if bw < 0.9 * sr / 2:
        flags.append(f"BANDWIDTH cutoff {bw / 1000:.1f} kHz (Nyquist {sr / 2000:.1f})")
    y, tsr = A.normalize_waveform(x, sr, cfg)
    ex = A.cut_excerpts(y, tsr, float(cfg.audio.excerpt_s), 1, 0.0)
    spec = compute_spectrogram(ex[0][1], cfg).numpy()[0]
    desc = (f"{Path(path).name}: native {sr} Hz x{x.shape[1]} {len(y_raw) / sr:.1f}s -> spec {spec.shape} "
            f"dB [{spec.min():.0f}, {spec.max():.0f}]")
    return spec, flags, desc


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--human", nargs="*", default=[])
    p.add_argument("--ai", nargs="*", default=[])
    p.add_argument("--from-metadata", type=int, default=0, help="N random files per class from the metadata csv")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg)
    paths.plots.mkdir(parents=True, exist_ok=True)
    human, ai = list(args.human), list(args.ai)
    if args.from_metadata:
        meta = load_metadata(paths.metadata_csv)
        for lab, lst in ((0, human), (1, ai)):
            sub = meta[meta["label"] == lab]
            lst += sub.sample(n=min(args.from_metadata, len(sub)), random_state=int(cfg.project.seed))["path"].tolist()
    if not human and not ai:
        raise SystemExit("give --human/--ai files or --from-metadata N")
    print_header("Step 09: spectrogram inspection")
    cols = max(len(human), len(ai))
    fig, axes = plt.subplots(2, cols, figsize=(3.6 * cols, 6.5), squeeze=False)
    sr, hop = cfg.audio.sample_rate, cfg.spectrogram.hop
    for row, (name, files) in enumerate((("human", human), ("AI", ai))):
        for c in range(cols):
            ax = axes[row, c]
            if c >= len(files):
                ax.axis("off")
                continue
            spec, flags, desc = inspect(files[c], cfg)
            print(f"[{name}] {desc}" + (f"  !! {'; '.join(flags)}" if flags else ""))
            fmax = sr / 2 if cfg.spectrogram.kind == "stft" else spec.shape[0]
            ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=-float(cfg.spectrogram.top_db), vmax=0,
                      extent=[0, spec.shape[1] * hop / sr, 0, fmax / 1000 if cfg.spectrogram.kind == "stft" else fmax])
            ax.set_title(f"{name}: {Path(files[c]).name[:28]}\n{'; '.join(flags)[:60]}", fontsize=7,
                         color="red" if flags else "black")
            ax.set_xlabel("s", fontsize=7)
            ax.set_ylabel("kHz" if cfg.spectrogram.kind == "stft" else "mel bin", fontsize=7)
    s = cfg.spectrogram
    fig.suptitle(f"{s.kind} n_fft {s.n_fft} hop {s.hop} | {sr} Hz, low-pass {cfg.normalization.lowpass_hz:.0f} Hz, "
                 f"{cfg.normalization.loudness} loudness (same functions as step 03)", fontsize=9)
    plt.tight_layout()
    out = paths.plots / "spectrogram_grid.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
