"""
Shared plumbing for every numbered script: config loading, paths, seeding,
device choice and small I/O helpers.

Same convention as the labs: each numbered script is a standalone program that
reads what the previous step left on disk, does one job and writes its outputs
to processed/, artifacts/ or plots/. Nothing is kept in memory between scripts.

Config: config/default.toml holds every setting. A profile (config/local.toml,
config/wice.toml) overrides only paths/device/quick-check values. Select it with
--config or the AIMUSIC_CONFIG environment variable. TOML is read with the
standard-library tomllib (Python >= 3.11; tomli on older Pythons).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys

try:
    import tomllib  # Python >= 3.11
except ImportError:  # older Python: python -m pip install --user tomli
    import tomli as tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "default.toml"
DEFAULT_PROFILE = os.environ.get("AIMUSIC_CONFIG", str(ROOT / "config" / "local.toml"))

PIPELINE_DISCLAIMER = (
    "NOTE: quick-check / synthetic numbers prove that the pipeline runs end to end. "
    "They say NOTHING about real detection performance."
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class Config(dict):
    """dict with attribute access for sections: cfg.audio.sample_rate."""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as e:
            raise AttributeError(f"config has no key '{name}'") from e
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(dict(self), memo))


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_path(p: str) -> Path:
    """Expand $VARS and ~; relative paths are relative to the repo root."""
    expanded = os.path.expanduser(os.path.expandvars(str(p)))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path '{p}' (is it set on this machine?)")
    path = Path(expanded)
    return path if path.is_absolute() else (ROOT / path)


def load_config(profile: str | Path | None = None, overrides: dict | None = None) -> Config:
    """default.toml, then the profile(s), then explicit overrides (e.g. from a tuning trial).

    Several profiles are merged left to right when separated by commas, e.g.
    "config/wice.toml,config/ast.toml" (machine profile first, then the model preset).
    """
    with open(DEFAULT_CONFIG, "rb") as f:
        cfg = tomllib.load(f)
    used = []
    for item in str(profile or DEFAULT_PROFILE).split(","):
        prof = Path(item.strip())
        if not prof.is_absolute():
            prof = (Path.cwd() / prof) if (Path.cwd() / prof).exists() else ROOT / prof
        if prof.resolve() != DEFAULT_CONFIG.resolve():
            with open(prof, "rb") as f:
                cfg = _deep_merge(cfg, tomllib.load(f))
        used.append(str(prof))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    cfg["_profile"] = ",".join(used)
    return Config(cfg)


def base_argparser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=DEFAULT_PROFILE,
                   help="profile TOML (default: $AIMUSIC_CONFIG or config/local.toml)")
    return p


def apply_cli_overrides(cfg: Config, set_args: list[str] | None) -> Config:
    """--set section.key=value (value parsed as TOML literal, else string)."""
    if not set_args:
        return cfg
    over: dict = {}
    for item in set_args:
        key, _, raw = item.partition("=")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        node = over
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    merged = _deep_merge(cfg, over)
    return Config(merged)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

class Paths:
    """All output folders, derived from the config (processed/ artifacts/ plots/)."""

    def __init__(self, cfg: Config):
        p = cfg.paths
        self.data_root = _resolve_path(p.data_root)
        self.processed = _resolve_path(p.processed_dir)
        self.artifacts = _resolve_path(p.artifacts_dir)
        self.plots = _resolve_path(p.plots_dir)
        self.metadata_csv = _resolve_path(p.metadata_csv)
        self.weights_resnet18 = _resolve_path(p.weights_resnet18)
        self.weights_ast = _resolve_path(p.weights_ast)
        self.features_root = self.processed / "features"
        self.splits = self.processed / "splits"
        self.models = self.artifacts / "models"
        self.histories = self.artifacts / "histories"
        self.results = self.artifacts / "results"
        self.audit = self.artifacts / "shortcut_audit"
        self.tuning = self.artifacts / "tuning"

    def ensure(self) -> "Paths":
        for d in (self.processed, self.artifacts, self.plots, self.features_root, self.splits,
                  self.models, self.histories, self.results, self.audit, self.tuning):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def feature_dir(self, cfg: Config) -> Path:
        from spectrogram import feature_tag  # local import: spectrogram imports common
        return self.features_root / feature_tag(cfg)


def resolve_path(p: str) -> Path:
    return _resolve_path(p)


# ---------------------------------------------------------------------------
# Seeds, device
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(cfg: Config):
    import torch
    want = cfg.runtime.device
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if want == "cuda" and not torch.cuda.is_available():
        print('config asks for device "cuda" but no GPU is visible: falling back to CPU.')
        return torch.device("cpu")
    return torch.device(want)


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------

METADATA_COLUMNS = ["path", "label", "generator", "dataset", "track_id", "duration",
                    "sample_rate", "format"]
LABEL_NAMES = {0: "human", 1: "ai"}


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def load_metadata(path: Path):
    """Read the metadata CSV and check the required columns."""
    import pandas as pd
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with make_local_sample.py (local) or 00b_build_index.py (full data)."
        )
    df = pd.read_csv(path, dtype={"track_id": str, "group_id": str, "generator": str, "dataset": str})
    missing = [c for c in METADATA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks required columns {missing}")
    if "group_id" not in df.columns:
        df["group_id"] = df["track_id"]
    df["group_id"] = df["group_id"].fillna(df["track_id"])
    bad = set(df["label"].unique()) - {0, 1}
    if bad:
        raise ValueError(f"label must be 0 (human) or 1 (AI); found {bad}")
    if df["track_id"].duplicated().any():
        dups = df.loc[df["track_id"].duplicated(), "track_id"].head(5).tolist()
        raise ValueError(f"track_id must be unique per file; duplicates e.g. {dups}")
    return df


def print_header(title: str) -> None:
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def die(msg: str, code: int = 1):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)
