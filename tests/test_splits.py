"""
Leakage tests for splits.py and the train-only normalizer. Synthetic metadata only.
Run: pytest -q   (from the repo root)

Each test's docstring says in one line what it protects against.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import splits as S  # noqa: E402
from spectrogram import fit_normalizer  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic metadata
# ---------------------------------------------------------------------------

def make_meta(n_captions=60, gens=("g1", "g2", "g3"), n_indep_human=40, n_indep_ai=30, seed=0) -> pd.DataFrame:
    """Dataset A is FakeMusicCaps-like (one caption group = 1 human + 1 clip per generator);
    dataset B has independent tracks, its own generator gB, and human tracks."""
    rows = []
    for c in range(n_captions):
        gid = f"A:cap{c}"
        rows.append(dict(track_id=f"A:h:{c}", group_id=gid, label=0, generator="human", dataset="A"))
        for g in gens:
            rows.append(dict(track_id=f"A:{g}:{c}", group_id=gid, label=1, generator=g, dataset="A"))
    for k in range(n_indep_human):
        rows.append(dict(track_id=f"B:h:{k}", group_id=f"B:h:{k}", label=0, generator="human", dataset="B"))
    for k in range(n_indep_ai):
        rows.append(dict(track_id=f"B:gB:{k}", group_id=f"B:gB:{k}", label=1, generator="gB", dataset="B"))
    df = pd.DataFrame(rows)
    for col, v in (("path", "x.wav"), ("duration", 10.0), ("sample_rate", 16000), ("format", "wav")):
        df[col] = v
    return df


def make_excerpts(meta: pd.DataFrame, max_k=3, seed=0) -> pd.DataFrame:
    """1..max_k excerpts per track (some tracks have a single excerpt)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in meta.itertuples(index=False):
        for k in range(int(rng.integers(1, max_k + 1))):
            rows.append(dict(excerpt_id=f"{r.track_id}__{k:03d}", track_id=r.track_id, group_id=r.group_id,
                             label=r.label, generator=r.generator, dataset=r.dataset))
    return pd.DataFrame(rows)


def ids(df, col="track_id"):
    return set(df[col])


# ---------------------------------------------------------------------------
# (i) in-domain
# ---------------------------------------------------------------------------

def test_in_domain_no_track_in_two_splits():
    """Protects against the same track (or its excerpts) being trained on and tested on."""
    res = S.make_in_domain(make_meta(), 0.15, 0.15, seed=1)
    tr, va, te = (ids(res.splits[k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(make_meta())


def test_in_domain_caption_groups_not_split():
    """Protects against a caption seen in training (via another generator / its human clip) appearing in test."""
    res = S.make_in_domain(make_meta(), 0.15, 0.15, seed=1)
    groups = [ids(res.splits[k], "group_id") for k in ("train", "val", "test")]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])


# ---------------------------------------------------------------------------
# (ii) generator held out
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("g", ["g1", "g2", "g3", "gB"])
def test_heldout_generator_absent_from_train_val_present_in_test(g):
    """Protects against the 'unseen' generator leaking into training or model selection."""
    res = S.make_generator_heldout(make_meta(), g, 0.15, 0.2, seed=3)
    assert g not in set(res.splits["train"]["generator"])
    assert g not in set(res.splits["val"]["generator"])
    assert g in set(res.splits["test"]["generator"])
    assert set(res.splits["test"]["generator"]) <= {g, "human"}


def test_heldout_no_track_or_group_overlap():
    """Protects against held-out test tracks sharing a track or caption group with train/val."""
    res = S.make_generator_heldout(make_meta(), "g2", 0.15, 0.2, seed=3)
    for a in ("train", "val"):
        for b in ("test", "test_seen"):
            assert not (ids(res.splits[a]) & ids(res.splits[b]))
            assert not (ids(res.splits[a], "group_id") & ids(res.splits[b], "group_id"))


def test_heldout_rejects_human_and_single_generator():
    """Protects against meaningless protocols (holding out 'human', or nothing left to train on)."""
    with pytest.raises(S.SplitError):
        S.make_generator_heldout(make_meta(), "human", 0.15, 0.15, seed=0)
    with pytest.raises(S.SplitError):
        S.make_generator_heldout(make_meta(gens=("g1",), n_indep_ai=0), "g1", 0.15, 0.15, seed=0)
    with pytest.raises(S.SplitError):
        S.make_generator_heldout(make_meta(), "does_not_exist", 0.15, 0.15, seed=0)


# ---------------------------------------------------------------------------
# (iii) cross-dataset
# ---------------------------------------------------------------------------

def test_cross_dataset_disjoint_datasets():
    """Protects against test data coming from a dataset that was also used for training."""
    res = S.make_cross_dataset(make_meta(), ["A"], ["B"], 0.15, seed=0)
    assert set(res.splits["train"]["dataset"]) == {"A"} and set(res.splits["val"]["dataset"]) == {"A"}
    assert set(res.splits["test"]["dataset"]) == {"B"}
    with pytest.raises(S.SplitError):
        S.make_cross_dataset(make_meta(), ["A"], ["A", "B"], 0.15, seed=0)


def test_cross_dataset_shared_source_raises():
    """Protects against the same source audio (shared group id) existing in both datasets."""
    meta = make_meta()
    meta.loc[meta["track_id"] == "B:h:0", "group_id"] = "A:cap0"
    with pytest.raises(S.LeakageError):
        S.make_cross_dataset(meta, ["A"], ["B"], 0.15, seed=0)


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["undersample", "weighted", "none"])
def test_balancing_touches_only_train(method):
    """Protects against val/test being resampled, which would fake the natural class ratio."""
    meta = make_meta()
    res = S.make_in_domain(meta, 0.15, 0.15, seed=0)
    ex = S.expand_to_excerpts(res, make_excerpts(meta))
    ratio_before = {k: ex[k]["label"].mean() for k in ("val", "test")}
    out, weights = S.apply_balancing(ex, method, seed=0)
    for k in ("val", "test"):
        assert out[k].equals(ex[k]) and out[k]["label"].mean() == ratio_before[k]
    if method == "undersample":
        assert out["train"]["label"].value_counts().nunique() == 1  # exactly balanced
        assert set(out["train"]["excerpt_id"]) <= set(ex["train"]["excerpt_id"])
    if method == "weighted":
        assert out["train"].equals(ex["train"]) and weights[1] != weights[0]


def test_balancing_rejects_one_class_train():
    """Protects against silently 'balancing' a training set that lacks a class."""
    df = pd.DataFrame({"excerpt_id": ["a", "b"], "label": [1, 1]})
    with pytest.raises(S.SplitError):
        S.balance_train(df, "undersample", 0)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("maker", [
    lambda m, s: S.make_in_domain(m, 0.15, 0.15, s),
    lambda m, s: S.make_generator_heldout(m, "g1", 0.15, 0.15, s),
    lambda m, s: S.make_cross_dataset(m, ["A"], ["B"], 0.2, s),
])
def test_same_seed_same_split_different_seed_different_split(maker):
    """Protects against irreproducible splits, and against a seed that is silently ignored."""
    meta = make_meta()
    a, b, c = maker(meta, 7), maker(meta, 7), maker(meta, 8)
    assert all(ids(a.splits[k]) == ids(b.splits[k]) for k in a.splits)
    assert ids(a.splits["train"]) != ids(c.splits["train"])


# ---------------------------------------------------------------------------
# Excerpts
# ---------------------------------------------------------------------------

def test_excerpts_of_a_track_stay_in_one_split():
    """Protects against excerpts of one song ending up in train and test (near-duplicate leakage)."""
    meta = make_meta()
    ex = S.expand_to_excerpts(S.make_in_domain(meta, 0.15, 0.15, 0), make_excerpts(meta, max_k=4))
    owner = {}
    for name in ("train", "val", "test"):
        for t in ex[name]["track_id"]:
            assert owner.setdefault(t, name) == name


def test_straddling_excerpts_raise():
    """Protects against a hand-edited or buggy index that splits a track across sets."""
    a = pd.DataFrame({"excerpt_id": ["t1__000"], "track_id": ["t1"], "label": [0]})
    b = pd.DataFrame({"excerpt_id": ["t1__001"], "track_id": ["t1"], "label": [0]})
    with pytest.raises(S.LeakageError):
        S.assert_excerpts_follow_tracks({"train": a, "test": b})
    with pytest.raises(S.LeakageError):
        S.assert_no_leakage({"train": a, "test": a})


# ---------------------------------------------------------------------------
# Normalization statistics
# ---------------------------------------------------------------------------

def test_normalizer_reads_only_train_excerpts():
    """Protects against val/test spectra influencing the mean/std the model is trained with."""
    meta = make_meta()
    ex = S.expand_to_excerpts(S.make_in_domain(meta, 0.15, 0.15, 0), make_excerpts(meta))
    train_ids, other = set(ex["train"]["excerpt_id"]), set(ex["val"]["excerpt_id"]) | set(ex["test"]["excerpt_id"])
    read = []

    def get_spec(eid):  # train excerpts are ~N(0,1); val/test are huge, so any leak shows in the stats
        read.append(eid)
        rng = np.random.default_rng(abs(hash(eid)) % 2**32)
        scale = 1000.0 if eid in other else 1.0
        return scale * rng.standard_normal((1, 8, 20))

    norm = fit_normalizer(get_spec, ex["train"]["excerpt_id"], max_excerpts=10_000)
    assert set(read) == train_ids and not (set(read) & other)
    assert np.all(np.abs(norm.mean) < 0.5) and np.all(norm.std < 2.0)


def test_normalizer_empty_train_raises():
    """Protects against fitting statistics on nothing (e.g. an empty training split)."""
    with pytest.raises(ValueError):
        fit_normalizer(lambda e: np.zeros((1, 2, 2)), [])


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_single_excerpt_tracks_are_fine():
    """Protects against crashes or silent drops when every track yields exactly one excerpt."""
    meta = make_meta()
    ex = S.expand_to_excerpts(S.make_in_domain(meta, 0.15, 0.15, 0), make_excerpts(meta, max_k=1))
    assert sum(len(v) for v in ex.values()) == len(meta)


def test_generator_with_one_track_goes_to_test():
    """Protects against a rare held-out generator silently landing in train or vanishing from test."""
    meta = make_meta()
    keep = ~((meta["generator"] == "gB") & (meta["track_id"] != "B:gB:0"))
    res = S.make_generator_heldout(meta[keep], "gB", 0.15, 0.15, seed=0)
    assert list(res.splits["test"].query("generator == 'gB'")["track_id"]) == ["B:gB:0"]


def test_heldout_too_few_test_tracks_raises():
    """Protects against reporting held-out results on fewer test tracks than required."""
    meta = make_meta()
    with pytest.raises(S.SplitError):
        S.make_generator_heldout(meta, "gB", 0.15, 0.15, seed=0, min_test_tracks=10_000)


def test_empty_class_in_a_split_raises():
    """Protects against a split with no human (or no AI) clips passing silently (EER/AUROC undefined)."""
    meta = make_meta()
    only_ai_b = meta[~((meta["dataset"] == "B") & (meta["label"] == 0))]
    with pytest.raises(S.SplitError, match="no human"):
        S.make_cross_dataset(only_ai_b, ["A"], ["B"], 0.15, seed=0)
    tiny = make_meta(n_captions=2, n_indep_human=0, n_indep_ai=0)  # too few groups for 3 splits
    with pytest.raises(S.SplitError):
        S.make_in_domain(tiny, 0.15, 0.15, seed=0)
