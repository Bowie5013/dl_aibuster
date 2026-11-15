"""
Track-level splitting, the three evaluation protocols, leakage assertions and
train-only balancing. Pure pandas/numpy: no audio needed, so tests/test_splits.py
can exercise every rule on synthetic metadata.

Unit of splitting = group_id (falls back to track_id). A group is everything that
must never be split up: all excerpts of one track, and, for FakeMusicCaps, every
clip generated from the same MusicCaps caption (same YouTube id) plus the matching
human MusicCaps clip. Otherwise a test caption could have been seen in training
through another generator.

Every function raises on a violation (LeakageError / SplitError). The tests only
confirm that it does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HUMAN = "human"
FIT_SPLITS = ("train", "val")          # splits the model or its selection sees
EVAL_SPLITS = ("test", "test_seen")    # splits used only for reporting


class LeakageError(ValueError):
    """A track or group appears in more than one split (or a held-out item leaked in)."""


class SplitError(ValueError):
    """A split is unusable: empty class, missing generator, bad protocol arguments."""


@dataclass
class SplitResult:
    name: str
    splits: dict[str, pd.DataFrame]      # track-level rows
    info: dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prepare(meta: pd.DataFrame, group_col: str) -> pd.DataFrame:
    df = meta.copy()
    if group_col not in df.columns:
        df[group_col] = df["track_id"]
    df[group_col] = df[group_col].fillna(df["track_id"]).astype(str)
    df["track_id"] = df["track_id"].astype(str)
    df["generator"] = df["generator"].fillna(HUMAN).astype(str)
    if df["track_id"].duplicated().any():
        raise SplitError("track_id must be unique per row of the track table")
    return df


def _assign_groups(groups: list[str], strata: dict[str, str], val_frac: float, test_frac: float,
                   seed: int, force_test: set[str] | None = None) -> dict[str, str]:
    """Assign each group to train/val/test, stratified by `strata` (group -> key).

    Groups in force_test-strata get at least one test group when they have any.
    Deterministic for a given seed; a different seed gives a different permutation.
    """
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = {}
    for g in sorted(groups):
        by_stratum.setdefault(strata[g], []).append(g)
    assignment: dict[str, str] = {}
    for key in sorted(by_stratum):
        members = list(rng.permutation(by_stratum[key]))
        n = len(members)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        if n >= 3:  # big enough: every split gets at least one group of this stratum
            n_test = max(n_test, 1 if test_frac > 0 else 0)
            n_val = max(n_val, 1 if val_frac > 0 else 0)
        if force_test and key in force_test:
            n_test = max(n_test, 1)
        n_test = min(n_test, n)
        n_val = min(n_val, n - n_test)
        for i, g in enumerate(members):
            assignment[g] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return assignment


def _group_strata(df: pd.DataFrame, group_col: str, flag: pd.Series | None = None) -> dict[str, str]:
    """Stratum of a group = the sorted set of generators it contains (+ an optional row flag, any())."""
    gens = df.groupby(group_col)["generator"].agg(lambda s: "+".join(sorted(set(s))))
    if flag is None:
        return gens.to_dict()
    flags = flag.groupby(df[group_col]).any()
    return {g: f"{gens[g]}|{bool(flags[g])}" for g in gens.index}


# ---------------------------------------------------------------------------
# Assertions (always on, not only in tests)
# ---------------------------------------------------------------------------

def assert_no_leakage(splits: dict[str, pd.DataFrame], group_col: str = "group_id") -> None:
    """No track_id or group_id shared between train, val and any evaluation split."""
    names = [n for n in splits if n in FIT_SPLITS + EVAL_SPLITS]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if not (a in EVAL_SPLITS and b in EVAL_SPLITS)]  # test vs test_seen may share humans
    for a, b in pairs:
        for col in ("track_id", group_col):
            if col not in splits[a].columns or col not in splits[b].columns:
                continue
            shared = set(splits[a][col]) & set(splits[b][col])
            if shared:
                raise LeakageError(f"{len(shared)} {col}(s) appear in both '{a}' and '{b}', "
                                   f"e.g. {sorted(shared)[:3]}")


def assert_both_classes(splits: dict[str, pd.DataFrame], protocol: str) -> None:
    for name, df in splits.items():
        if len(df) == 0:
            raise SplitError(f"[{protocol}] split '{name}' is empty")
        present = set(df["label"].unique())
        for label, cname in ((0, "human"), (1, "AI")):
            if label not in present:
                raise SplitError(f"[{protocol}] split '{name}' has no {cname} examples "
                                 f"({len(df)} rows). Add data of that class or change the split settings.")


def assert_excerpts_follow_tracks(excerpt_splits: dict[str, pd.DataFrame]) -> None:
    """Every excerpt sits in the split of its track (no track straddles two splits)."""
    owner: dict[str, str] = {}
    for name, df in excerpt_splits.items():
        if name not in FIT_SPLITS + ("test",):
            continue
        for t in df["track_id"].unique():
            if t in owner and owner[t] != name:
                raise LeakageError(f"excerpts of track {t} are in both '{owner[t]}' and '{name}'")
            owner[t] = name


# ---------------------------------------------------------------------------
# The three protocols
# ---------------------------------------------------------------------------

def make_in_domain(meta: pd.DataFrame, val_frac: float, test_frac: float, seed: int,
                   group_col: str = "group_id") -> SplitResult:
    """(i) Random track-level train/val/test over all data, stratified by generator set."""
    df = _prepare(meta, group_col)
    groups = df[group_col].unique().tolist()
    assign = _assign_groups(groups, _group_strata(df, group_col), val_frac, test_frac, seed)
    df["split"] = df[group_col].map(assign)
    splits = {s: df[df["split"] == s].drop(columns="split").reset_index(drop=True)
              for s in ("train", "val", "test")}
    assert_no_leakage(splits, group_col)
    assert_both_classes(splits, "in_domain")
    return SplitResult("in_domain", splits, {"protocol": "in_domain", "seed": seed,
                                             "val_frac": val_frac, "test_frac": test_frac})


def make_generator_heldout(meta: pd.DataFrame, heldout: str, val_frac: float, test_frac: float,
                           seed: int, group_col: str = "group_id", min_test_tracks: int = 1) -> SplitResult:
    """(ii) Train/val without generator G; test = G + held-out human tracks.

    Groups are first assigned to train/val/test (stratified on 'contains G'), then G's
    rows are removed from train/val and test keeps only G + human. Rows of other
    generators in test groups form 'test_seen' (same humans), so seen vs unseen
    generators can be compared on identical human data.
    """
    df = _prepare(meta, group_col)
    if heldout == HUMAN:
        raise SplitError("the held-out generator must be an AI generator, not 'human'")
    ai_gens = sorted(set(df.loc[df["label"] == 1, "generator"]))
    if heldout not in ai_gens:
        raise SplitError(f"held-out generator '{heldout}' not found; AI generators are {ai_gens}")
    if len(ai_gens) < 2:
        raise SplitError(f"generator-held-out needs at least 2 AI generators, found {ai_gens}")
    strata = _group_strata(df, group_col, flag=df["generator"] == heldout)
    force = {k for k in set(strata.values()) if k.endswith("|True")}
    assign = _assign_groups(df[group_col].unique().tolist(), strata, val_frac, test_frac, seed, force_test=force)
    df["split"] = df[group_col].map(assign)

    is_g = df["generator"] == heldout
    is_h = df["generator"] == HUMAN
    splits = {
        "train": df[(df["split"] == "train") & ~is_g],
        "val": df[(df["split"] == "val") & ~is_g],
        "test": df[(df["split"] == "test") & (is_g | is_h)],
        "test_seen": df[(df["split"] == "test") & ~is_g],
    }
    splits = {k: v.drop(columns="split").reset_index(drop=True) for k, v in splits.items()}

    for name in FIT_SPLITS:
        if (splits[name]["generator"] == heldout).any():
            raise LeakageError(f"held-out generator '{heldout}' present in '{name}'")
    n_test_g = int((splits["test"]["generator"] == heldout).sum())
    if n_test_g < min_test_tracks:
        raise SplitError(f"held-out generator '{heldout}' has {n_test_g} test tracks (< {min_test_tracks}); "
                         f"it has {int(is_g.sum())} tracks in total. Increase test_frac or pick another generator.")
    if splits["test_seen"].empty or (splits["test_seen"]["label"] == 1).sum() == 0:
        splits.pop("test_seen")  # no seen-generator AI clips in the test groups: nothing to compare
    assert_no_leakage(splits, group_col)
    assert_both_classes(splits, f"gen_heldout__{heldout}")
    return SplitResult(f"gen_heldout__{heldout}", splits,
                       {"protocol": "generator_heldout", "heldout": heldout, "seed": seed,
                        "val_frac": val_frac, "test_frac": test_frac,
                        "dropped_heldout_tracks_in_fit_groups": int((is_g & df["split"].isin(FIT_SPLITS)).sum())})


def make_cross_dataset(meta: pd.DataFrame, train_datasets: list[str], test_datasets: list[str],
                       val_frac: float, seed: int, group_col: str = "group_id") -> SplitResult:
    """(iii) Train/val on datasets A (group split inside A), test on all of datasets B."""
    df = _prepare(meta, group_col)
    a, b = set(train_datasets), set(test_datasets)
    if not a or not b:
        raise SplitError("cross-dataset needs non-empty train_datasets and test_datasets")
    if a & b:
        raise SplitError(f"train and test datasets overlap: {sorted(a & b)}")
    known = set(df["dataset"])
    for d in a | b:
        if d not in known:
            raise SplitError(f"dataset '{d}' not in metadata; known datasets: {sorted(known)}")
    pool, test = df[df["dataset"].isin(a)].copy(), df[df["dataset"].isin(b)].copy()
    shared = set(pool[group_col]) & set(test[group_col])
    if shared:
        raise LeakageError(f"{len(shared)} group(s) occur in both the train and the test datasets "
                           f"(same source audio?), e.g. {sorted(shared)[:3]}")
    assign = _assign_groups(pool[group_col].unique().tolist(), _group_strata(pool, group_col),
                            val_frac, 0.0, seed)
    pool["split"] = pool[group_col].map(assign)
    splits = {"train": pool[pool["split"] == "train"].drop(columns="split").reset_index(drop=True),
              "val": pool[pool["split"] == "val"].drop(columns="split").reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    if set(splits["train"]["dataset"]) & set(splits["test"]["dataset"]):
        raise LeakageError("cross-dataset: a dataset ended up in both train and test")
    assert_no_leakage(splits, group_col)
    name = f"cross__{'+'.join(sorted(a))}__to__{'+'.join(sorted(b))}"
    assert_both_classes(splits, name)
    return SplitResult(name, splits, {"protocol": "cross_dataset", "train_datasets": sorted(a),
                                      "test_datasets": sorted(b), "seed": seed, "val_frac": val_frac})


# ---------------------------------------------------------------------------
# Excerpts and balancing
# ---------------------------------------------------------------------------

def expand_to_excerpts(result: SplitResult, excerpt_index: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Map track-level splits to excerpt rows of the feature index (track_id join)."""
    out = {}
    for name, tracks in result.splits.items():
        ex = excerpt_index[excerpt_index["track_id"].isin(set(tracks["track_id"]))].reset_index(drop=True)
        out[name] = ex
    assert_excerpts_follow_tracks(out)
    assert_no_leakage(out, "group_id" if "group_id" in excerpt_index.columns else "track_id")
    assert_both_classes(out, result.name + " (excerpts)")
    return out


def balance_train(train: pd.DataFrame, method: str, seed: int) -> tuple[pd.DataFrame, dict | None]:
    """Balance the TRAINING excerpts only. Returns (train_df, class_weights or None).

    'undersample': random excerpts of the majority class are dropped.
    'weighted':    data unchanged; inverse-frequency class weights for the loss.
    'none':        unchanged.
    """
    counts = train["label"].value_counts().to_dict()
    if set(counts) != {0, 1}:
        raise SplitError(f"cannot balance a training set with classes {sorted(counts)}")
    if method == "none":
        return train, None
    if method == "weighted":
        n = len(train)
        return train, {int(c): n / (2.0 * k) for c, k in counts.items()}
    if method == "undersample":
        rng = np.random.default_rng(seed)
        n_min = min(counts.values())
        keep = []
        for c in (0, 1):
            idx = np.flatnonzero(train["label"].to_numpy() == c)
            keep.extend(rng.choice(idx, size=n_min, replace=False) if len(idx) > n_min else idx)
        return train.iloc[np.sort(np.asarray(keep))].reset_index(drop=True), None
    raise SplitError(f"unknown balance method '{method}' (none | undersample | weighted)")


def apply_balancing(excerpt_splits: dict[str, pd.DataFrame], method: str, seed: int):
    """Balance train; assert val/test are returned untouched (natural class ratio)."""
    before = {k: v.copy() for k, v in excerpt_splits.items() if k != "train"}
    train, weights = balance_train(excerpt_splits["train"], method, seed)
    out = {**excerpt_splits, "train": train}
    for k, v in before.items():
        if not out[k].equals(v):
            raise LeakageError(f"balancing modified '{k}'; only 'train' may be balanced")
    return out, weights


def class_generator_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in splits.items():
        for (ds, gen, lab), n in df.groupby(["dataset", "generator", "label"]).size().items():
            rows.append({"split": name, "dataset": ds, "generator": gen, "label": int(lab), "n": int(n)})
    return pd.DataFrame(rows)
