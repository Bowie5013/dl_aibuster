"""
Phase 0.2 - Build a small local sample (~200 clips per class) + metadata CSV.

Real mode:      indexes whatever configured sources exist under paths.data_root
                (see [sources] in config/default.toml), samples whole groups per class,
                and writes paths.metadata_csv. Use --copy to copy the audio into
                data_local/sample/ (so the sample survives deleting the big download).
--synthetic:    generates placeholder music so every step can run before any real data
                is downloaded. Two datasets (synthA, synthB), three AI generators, fake
                track/group ids, and the same kinds of problems real data has:

  * shortcuts the normalization must remove: human = 44.1 kHz stereo PCM_16 and louder,
    AI = 16/32 kHz mono, quieter, band-limited (an upsampled generator in synthB);
  * faint generator-specific artifacts that survive normalization (gen1: tonal comb,
    gen2: 12.5 Hz amplitude flutter, gen3: 5-7 kHz hiss band), so in-domain detection
    is learnable but an unseen generator is harder;
  * synthA mimics FakeMusicCaps: one "caption" (group) -> one human + one clip per
    generator; synthB human tracks are 20 s (two excerpts per track).

Output: data_local/synthetic/... (audio), processed/metadata.csv
Next:   shortcut_audit.py, 03_make_spectrograms.py (or just run_local_baseline.py)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from common import Paths, apply_cli_overrides, base_argparser, load_config, print_header, set_seed
from datasets import build_index

# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------

SCALES = ([0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10], [0, 3, 5, 7, 10])
NOTE_HZ = 440.0 * 2 ** ((np.arange(-21, 16)) / 12)  # A2 .. C6


def _music(rng: np.random.Generator, sr: int, seconds: float, style: dict) -> np.ndarray:
    """Melody of harmonic notes + bass + noise hits. `style` is shared within a group."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = np.zeros(n, dtype=np.float64)
    beat = 60.0 / style["bpm"]
    pos = 0.0
    while pos < seconds:
        dur = beat * rng.choice([0.5, 1.0, 1.0, 2.0])
        f0 = NOTE_HZ[style["key"] + rng.choice(style["scale"]) + 12 * rng.integers(0, 2)]
        i0, i1 = int(pos * sr), min(n, int((pos + dur) * sr))
        tt = t[i0:i1] - pos
        env = np.minimum(1, tt / 0.01) * np.exp(-tt * style["decay"])
        note = sum((0.6 ** k) * np.sin(2 * np.pi * f0 * (k + 1) * tt + rng.uniform(0, 6.28))
                   for k in range(style["harmonics"]))
        y[i0:i1] += 0.3 * env * note
        pos += dur
    y += 0.25 * np.sin(2 * np.pi * NOTE_HZ[style["key"]] / 2 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * t / beat))
    for k in range(int(seconds / beat)):  # percussion: short bright noise bursts
        i0 = int(k * beat * sr)
        m = min(n - i0, int(0.08 * sr))
        y[i0:i0 + m] += 0.4 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.015 * sr))
    y = y / (np.max(np.abs(y)) + 1e-9)
    y += 10 ** (-55 / 20) * rng.standard_normal(n)  # same faint noise floor for every clip, human or AI
    return y.astype(np.float32)


def _artifact(y: np.ndarray, sr: int, generator: str, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(len(y)) / sr
    if generator == "gen1":    # faint tonal comb every 1 kHz (vocoder-like periodic peaks)
        comb = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f in range(1000, 7001, 1000))
        return y + 0.004 * comb
    if generator == "gen2":    # frame-rate flutter: 12.5 Hz amplitude modulation
        return y * (1 + 0.15 * np.sin(2 * np.pi * 12.5 * t))
    if generator == "gen3":    # band-limited hiss 5-7 kHz
        from scipy import signal
        sos = signal.butter(6, [5000, 7000], btype="band", fs=sr, output="sos")
        return y + 0.015 * signal.sosfilt(sos, rng.standard_normal(len(y)))
    raise ValueError(generator)


def _human_render(y16: np.ndarray, rng) -> np.ndarray:
    """Human 'release': re-synthesized at 44.1 kHz with air/cymbal content, stereo, loud."""
    from scipy import signal
    y = signal.resample_poly(y16, 441, 160)
    air = signal.sosfilt(signal.butter(10, 12000, btype="high", fs=44100, output="sos"),
                         rng.standard_normal(len(y))) * 0.02  # only above 12 kHz: removed by the low-pass
    y = y + air
    y = 0.9 * y / (np.max(np.abs(y)) + 1e-9)
    width = rng.uniform(0.85, 1.0)
    return np.stack([y, width * y + (1 - width) * np.roll(y, 7)], axis=1).astype(np.float32)


def build_synthetic(cfg, out_root: Path, per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []

    def style():
        return {"bpm": rng.uniform(80, 150), "key": int(rng.integers(0, 12)),
                "scale": SCALES[int(rng.integers(0, len(SCALES)))],
                "decay": rng.uniform(1.5, 6.0), "harmonics": int(rng.integers(2, 6))}

    def write(path: Path, data: np.ndarray, sr: int, subtype: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, data, sr, subtype=subtype)
        return path

    # synthA: FakeMusicCaps-like, one group (caption) = 1 human + gen1 + gen2
    n_groups_a = per_class // 3
    for g in range(n_groups_a):
        st, gid = style(), f"synthA:cap{g:04d}"
        base = _music(np.random.default_rng(rng.integers(1 << 31)), 16000, 10.0, st)
        p = write(out_root / "synthA" / "human" / f"cap{g:04d}.wav", _human_render(base, rng), 44100, "PCM_16")
        rows.append(dict(path=p, label=0, generator="human", dataset="synthA", track_id=f"synthA:human:{g:04d}", group_id=gid))
        for gen in ("gen1", "gen2"):
            v = _music(np.random.default_rng(rng.integers(1 << 31)), 16000, 10.0, st)  # same caption, new sample
            v = 0.3 * _artifact(v, 16000, gen, rng)                                    # quieter than human
            p = write(out_root / "synthA" / gen / f"cap{g:04d}.wav", v.astype(np.float32), 16000, "FLOAT")
            rows.append(dict(path=p, label=1, generator=gen, dataset="synthA", track_id=f"synthA:{gen}:{g:04d}", group_id=gid))

    # synthB: independent tracks; human 20 s (2 excerpts), gen3 rendered at 16k then upsampled to 32k
    n_h_b = per_class - n_groups_a
    n_ai_b = per_class - 2 * n_groups_a
    for k in range(n_h_b):
        v = _music(np.random.default_rng(rng.integers(1 << 31)), 16000, 20.0, style())
        p = write(out_root / "synthB" / "human" / f"trk{k:04d}.wav", _human_render(v, rng), 44100, "PCM_16")
        rows.append(dict(path=p, label=0, generator="human", dataset="synthB", track_id=f"synthB:human:{k:04d}", group_id=f"synthB:h{k:04d}"))
    from scipy import signal
    for k in range(n_ai_b):
        v = _music(np.random.default_rng(rng.integers(1 << 31)), 16000, 10.0, style())
        v = 0.35 * _artifact(v, 16000, "gen3", rng)
        v32 = signal.resample_poly(v, 2, 1).astype(np.float32)
        p = write(out_root / "synthB" / "gen3" / f"trk{k:04d}.wav", v32, 32000, "PCM_16")
        rows.append(dict(path=p, label=1, generator="gen3", dataset="synthB", track_id=f"synthB:gen3:{k:04d}", group_id=f"synthB:a{k:04d}"))

    df = pd.DataFrame(rows)
    infos = [sf.info(str(p)) for p in df["path"]]
    df["path"] = df["path"].astype(str)
    df["duration"] = [i.duration for i in infos]
    df["sample_rate"] = [i.samplerate for i in infos]
    df["format"] = [i.format.lower() for i in infos]
    df["channels"] = [i.channels for i in infos]
    df["subtype"] = [i.subtype for i in infos]
    return df


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

def sample_real(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Per class, take whole groups in random order until per_class files are reached,
    so the sample keeps the group structure the split code relies on."""
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        sub = df[df["label"] == label]
        groups = rng.permutation(sub["group_id"].unique())
        chosen, n = [], 0
        for g in groups:
            if n >= per_class:
                break
            chosen.append(g)
            n += int((sub["group_id"] == g).sum())
        parts.append(sub[sub["group_id"].isin(chosen)])
    return pd.concat(parts).reset_index(drop=True)


def report(df: pd.DataFrame, per_class: int) -> None:
    print("\nSample summary")
    print(df.groupby(["dataset", "generator", "label"]).size().rename("files").to_string())
    for label, name in ((0, "human"), (1, "AI")):
        n = int((df["label"] == label).sum())
        if n < per_class:
            print(f"WARNING: only {n} {name} files available (asked {per_class}).")
    ai_gens = sorted(set(df.loc[df["label"] == 1, "generator"]))
    print(f"AI generators: {ai_gens} | tracks: {df['track_id'].nunique()} | groups: {df['group_id'].nunique()}")
    if len(ai_gens) < 2:
        print("WARNING: fewer than 2 AI generators: the generator-held-out protocol cannot be tested.")
    usable = [d for d, g in df.groupby("dataset") if g["label"].nunique() == 2]
    if len(usable) < 2:
        print("WARNING: fewer than 2 datasets with both classes: cross-dataset needs paired human sets.")


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--synthetic", action="store_true", help="generate placeholder audio instead of sampling real data")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--copy", action="store_true", help="real mode: copy sampled audio into data_local/sample/")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    seed = args.seed if args.seed is not None else int(cfg.project.seed)
    set_seed(seed)
    paths = Paths(cfg).ensure()

    if args.synthetic:
        print_header(f"Synthetic sample: {args.per_class} clips per class, seed {seed}")
        out = paths.data_root / "synthetic"
        if out.exists():
            shutil.rmtree(out)
        df = build_synthetic(cfg, out, args.per_class, seed)
    else:
        print_header(f"Local sample from {paths.data_root}: {args.per_class} clips per class, seed {seed}")
        full = build_index(cfg, paths.data_root)
        if full.empty:
            raise SystemExit("No data found under the configured sources. Download some data, adjust [sources], "
                             "or use --synthetic.")
        df = sample_real(full, args.per_class, seed)
        if args.copy:
            dest = paths.data_root / "sample"
            new_paths = []
            for r in df.itertuples():
                target = dest / r.dataset / r.generator / Path(r.path).name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(r.path, target)
                new_paths.append(str(target))
            df["path"] = new_paths

    paths.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.metadata_csv, index=False)
    report(df, args.per_class)
    print(f"\nSaved {paths.metadata_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
