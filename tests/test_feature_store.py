"""FeatureStore: the direct-read path returns exactly what the memmap path returns."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrogram import FeatureStore  # noqa: E402


@pytest.fixture
def store_dir(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for s, n in enumerate([5, 3]):  # two shards, the last one shorter
        arr = rng.normal(-40, 20, size=(n, 1, 17, 11)).astype(np.float16)
        name = f"shard_{s:05d}.npy"
        np.save(tmp_path / name, arr)
        rows += [{"excerpt_id": f"e{s}_{r}", "shard": name, "row": r, "track_id": f"t{s}{r}",
                  "group_id": "g", "generator": "x", "dataset": "d", "label": r % 2} for r in range(n)]
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path


def test_read_matches_mmap(store_dir):
    a, b = FeatureStore(store_dir, "read"), FeatureStore(store_dir, "mmap")
    for eid in reversed(a.index["excerpt_id"].tolist()):  # out of order on purpose
        x, y = a.get(eid), b.get(eid)
        assert x.dtype == np.float32 and x.shape == (1, 17, 11)
        np.testing.assert_array_equal(x, y)


def test_pickles_without_open_files(store_dir):
    a = FeatureStore(store_dir)
    a.get("e0_1")
    b = pickle.loads(pickle.dumps(a))  # what a DataLoader worker receives
    assert b._files == {} and b._shards == {}
    np.testing.assert_array_equal(b.get("e1_2"), FeatureStore(store_dir, "mmap").get("e1_2"))


def test_rejects_unknown_mode(store_dir):
    with pytest.raises(ValueError):
        FeatureStore(store_dir, "fast")
