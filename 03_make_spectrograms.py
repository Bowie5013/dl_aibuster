"""
Step 03 - Normalize audio, cut fixed-length excerpts, compute log-magnitude
spectrograms and write them as sharded .npy files.

For every file in the metadata: read (soundfile) -> mono -> resample -> low-pass
-> optional codec round-trip -> loudness (audio.normalize_waveform), cut into
non-overlapping excerpts of audio.excerpt_s seconds, and compute
spectrogram.compute_spectrogram, the same function step 09 and the dataloaders use.

Normalization STATISTICS (per-bin mean/std) depend on which excerpts are in TRAIN,
which differs per protocol. They are therefore fitted in step 04, once the split
exists, with spectrogram.fit_normalizer on train excerpts only. This step writes
un-standardized dB values.

Output: processed/features/<tag>/shard_*.npy, index.csv, features.json, skipped.csv
Next:   04_split_and_balance.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from audio import cut_excerpts, load_normalized
from common import (PIPELINE_DISCLAIMER, Paths, apply_cli_overrides, base_argparser, load_config,
                    load_metadata, print_header, save_json)
from spectrogram import ShardWriter, compute_spectrogram, expected_frames, feature_settings, feature_tag

try:
    from tqdm import tqdm
except ImportError:  # tqdm is a module on wICE; fall back silently to a plain loop
    def tqdm(x, **_):
        return x


def make_features(cfg, meta: pd.DataFrame, out_dir, limit: int = 0) -> pd.DataFrame:
    writer = ShardWriter(out_dir, int(cfg.spectrogram.shard_size), cfg.spectrogram.dtype)
    a = cfg.audio
    skipped = []
    shape = None
    rows = meta if not limit else meta.groupby("label", group_keys=False).head(limit // 2)
    for r in tqdm(list(rows.itertuples(index=False)), desc="spectrograms", unit="file"):
        try:
            y, sr = load_normalized(r.path, cfg)
        except Exception as e:  # noqa: BLE001 - one bad file must not kill a 50k-file job
            skipped.append({"track_id": r.track_id, "path": r.path, "reason": f"{type(e).__name__}: {e}"})
            continue
        excerpts = cut_excerpts(y, sr, float(a.excerpt_s), int(a.max_excerpts_per_track), float(a.min_excerpt_fraction))
        if not excerpts:
            skipped.append({"track_id": r.track_id, "path": r.path, "reason": f"shorter than "
                            f"{a.min_excerpt_fraction * a.excerpt_s:.1f} s ({len(y) / sr:.2f} s)"})
            continue
        for k, (start, seg) in enumerate(excerpts):
            spec = compute_spectrogram(seg, cfg).numpy()
            if shape is None:
                shape = spec.shape
            elif spec.shape != shape:
                raise RuntimeError(f"spectrogram shape changed: {spec.shape} vs {shape} ({r.path})")
            writer.add(spec, {"excerpt_id": f"{r.track_id}__{k:03d}", "track_id": r.track_id,
                              "group_id": r.group_id, "label": int(r.label), "generator": r.generator,
                              "dataset": r.dataset, "start_s": start / sr})
    index = writer.close()
    pd.DataFrame(skipped, columns=["track_id", "path", "reason"]).to_csv(out_dir / "skipped.csv", index=False)
    return index, skipped, shape


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--limit", type=int, default=0, help="only the first N files (smoke test)")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    out_dir = paths.feature_dir(cfg)
    print_header(f"Step 03: spectrograms -> {out_dir}")
    meta = load_metadata(paths.metadata_csv)
    s = cfg.spectrogram
    print(f"{len(meta)} files | sr {cfg.audio.sample_rate} | excerpt {cfg.audio.excerpt_s} s | {s.kind} "
          f"n_fft {s.n_fft} hop {s.hop} {s.window} top_db {s.top_db} | loudness {cfg.normalization.loudness} "
          f"| low-pass {cfg.normalization.lowpass_hz} Hz | codec {cfg.normalization.codec_roundtrip}")
    for old in out_dir.glob("shard_*.npy"):
        old.unlink()
    for old in out_dir.glob("norm_*.npz"):  # stale statistics would not match new features
        old.unlink()

    t0 = time.time()
    index, skipped, shape = make_features(cfg, meta, out_dir, args.limit)
    elapsed = time.time() - t0
    if index.empty:
        raise SystemExit("No excerpts were written: check skipped.csv")
    exp_t = expected_frames(cfg)
    assert shape[2] == exp_t, f"expected {exp_t} frames per excerpt, got {shape[2]}"
    save_json({"tag": feature_tag(cfg), "settings": feature_settings(cfg), "shape": list(shape),
               "n_excerpts": len(index), "n_tracks": int(index["track_id"].nunique()),
               "n_skipped": len(skipped), "seconds": elapsed}, out_dir / "features.json")
    n_shards = index["shard"].nunique()
    mb = sum(f.stat().st_size for f in out_dir.glob("shard_*.npy")) / 1e6
    print(f"\n{len(index)} excerpts from {index['track_id'].nunique()} tracks, shape {tuple(shape)} "
          f"(1, F, T), {n_shards} shards, {mb:.1f} MB, {elapsed:.1f} s")
    print(f"dB range of first shard: {np.load(out_dir / index['shard'].iloc[0], mmap_mode='r').min():.1f} .. 0.0")
    print("excerpts per class:", index.groupby("label").size().to_dict())
    if skipped:
        print(f"WARNING: {len(skipped)} files skipped, see {out_dir / 'skipped.csv'}")
    if cfg.runtime.quick_check:
        print(PIPELINE_DISCLAIMER)


if __name__ == "__main__":
    main()
