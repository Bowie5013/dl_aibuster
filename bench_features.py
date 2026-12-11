"""Time excerpt reads from a feature folder: direct read vs memmap (no GPU needed).

    python bench_features.py $VSC_SCRATCH/dl_aibuster/processed/features/stft_nfft1024_hop320_6f6bbff5

Each mode reads its own random excerpts (disjoint sets), so the second mode does not
profit from what the first one already pulled into the file cache.
"""

import argparse
import time

import numpy as np

from spectrogram import FeatureStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feature_dir")
    ap.add_argument("-n", type=int, default=400, help="excerpts per mode")
    args = ap.parse_args()

    ids = FeatureStore(args.feature_dir).index["excerpt_id"].to_numpy()
    pick = np.random.default_rng(0).permutation(len(ids))
    for k, mode in enumerate(["read", "mmap"]):
        store = FeatureStore(args.feature_dir, mode)
        sample = ids[pick[k * args.n:(k + 1) * args.n]]
        t0 = time.perf_counter()
        for eid in sample:
            store.get(eid)
        dt = time.perf_counter() - t0
        print(f"{mode:5s}: {1000 * dt / len(sample):6.1f} ms per excerpt ({len(sample)} excerpts, one process)")


if __name__ == "__main__":
    main()
