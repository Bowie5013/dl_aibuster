"""
Phase 0.4 - Shortcut audit: can cheap, non-musical properties tell human from AI
(or one dataset from another)? Run on the local sample now, on the full data later.

Stages (same files, same features where they make sense):
  raw         the files as stored: sample rate, channels, bit depth, container, codec,
              bitrate, duration, leading/trailing silence, RMS, LUFS, clipping,
              bandwidth (at the native rate), filename/folder correlates.
  norm        what the CNN sees: the first excerpt after audio.normalize_waveform
              with codec_roundtrip = none.
  norm_mp3    same, with the MP3 round-trip (only if soundfile MP3 or ffmpeg works).

For every feature: single-feature AUROC for label (max(AUC, 1-AUC)) and mean one-vs-rest
AUROC for dataset. AUROC >= shortcut.auroc_warn -> SHORTCUT WARNING.
Shortcut baseline: logistic regression on the signal features of a stage, 5-fold
GroupKFold over group_id (no caption/track in train and test fold). If the baseline on a
normalized stage clearly beats chance, a CNN trained on that stage cannot be trusted to
have learned anything beyond these cheap cues.

Metadata features (filename, folder) are invisible to the CNN; they are reported because
they leak into anything that uses paths (e.g. a split by folder) but are excluded from
the baseline.

Output: artifacts/shortcut_audit/{features,separability}_<stage>.csv, baseline.json,
        verdict.txt; plots/shortcut_auroc.png, plots/mean_spectrum_<stage>.png,
        plots/shortcut_hist_<stage>.png
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import audio as A  # noqa: E402
import metrics  # noqa: E402
from common import (Paths, apply_cli_overrides, base_argparser, load_config, load_metadata,  # noqa: E402
                    print_header, save_json)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x

BIT_DEPTH = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}
SIGNAL_NUMERIC = ["sample_rate", "channels", "bit_depth", "bitrate_kbps", "duration", "lead_silence_s",
                  "trail_silence_s", "rms_db", "lufs", "clip_frac", "bandwidth_hz", "hf_energy_db",
                  "spectral_flatness", "noise_floor_db"]
SIGNAL_CATEG = ["container", "codec"]
META_FEATURES = ["filename_len", "filename_digit_frac", "folder"]
GRID_HZ = np.arange(0, 24001, 50.0)


def file_features(path: str, cfg, stage: str) -> tuple[dict, np.ndarray]:
    """Features + mean spectrum on GRID_HZ (NaN above Nyquist) for one file and stage."""
    sc = cfg.shortcut
    info = A.audio_info(path)
    x, sr = A.read_audio(path)
    if stage == "raw":
        y = A.to_mono(x)
        f = {"sample_rate": sr, "channels": info.channels, "bit_depth": BIT_DEPTH.get(info.subtype, 0),
             "container": info.format, "codec": info.subtype,
             "bitrate_kbps": os.path.getsize(path) * 8 / max(info.duration, 1e-6) / 1000,
             "duration": info.duration}
    else:
        y, sr = A.normalize_waveform(x, sr, cfg)
        ex = A.cut_excerpts(y, sr, float(cfg.audio.excerpt_s), 1, float(cfg.audio.min_excerpt_fraction))
        y = ex[0][1] if ex else y
        f = {"duration": len(y) / sr}
    lead, trail = A.silence_edges(y, sr, float(sc.silence_db))
    lufs = A.lufs(y, sr)
    f.update({"lead_silence_s": lead, "trail_silence_s": trail, "rms_db": A.rms_db(y),
              "lufs": np.nan if lufs is None else lufs, "clip_frac": A.clipping_fraction(np.abs(x).max(axis=1) if stage == "raw" else y),
              "bandwidth_hz": A.bandwidth_hz(y, sr, float(sc.bandwidth_rel_db))})
    f.update(spectral_shape(y, sr))
    name = Path(path).stem
    f.update({"filename_len": len(name), "filename_digit_frac": sum(c.isdigit() for c in name) / max(len(name), 1),
              "folder": Path(path).parent.name})
    freqs, db = A.mean_spectrum_db(y, sr)
    spec = np.interp(GRID_HZ, freqs, db, right=np.nan)
    return f, spec


def spectral_shape(y: np.ndarray, sr: int) -> dict:
    """Coarse spectral cues a CNN could pick up without learning anything musical:
    energy 4-7.5 kHz relative to all energy, spectral flatness below 7.5 kHz, and the
    noise floor (5th percentile of frame energies) relative to the median frame."""
    freqs, db = A.mean_spectrum_db(y, sr)
    p = 10 ** (db / 10)
    band = (freqs >= 4000) & (freqs <= min(7500, sr / 2))
    low = freqs <= min(7500, sr / 2)
    hf = 10 * np.log10(p[band].sum() / p.sum() + 1e-20) if band.any() else np.nan
    flat = float(np.exp(np.mean(np.log(p[low] + 1e-20))) / (np.mean(p[low]) + 1e-20))
    n = int(0.05 * sr)
    m = len(y) // n
    frames = 10 * np.log10(np.mean(np.square(y[: m * n].reshape(m, n)), axis=1) + 1e-12) if m else np.zeros(1)
    return {"hf_energy_db": hf, "spectral_flatness": flat,
            "noise_floor_db": float(np.percentile(frames, 5) - np.median(frames))}


def single_feature_auroc(values: pd.Series, target: np.ndarray, categorical: bool) -> float:
    """max(AUC, 1-AUC) of one feature; categorical features via in-sample target encoding (upper bound)."""
    v = values
    if categorical:
        enc = pd.Series(target).groupby(v.astype(str).to_numpy()).mean()
        v = v.astype(str).map(enc)
    v = pd.to_numeric(v, errors="coerce")
    ok = v.notna().to_numpy()
    if ok.sum() < 4 or len(np.unique(target[ok])) < 2 or v[ok].nunique() < 2:
        return 0.5
    auc = roc_auc_score(target[ok], v[ok])
    return float(max(auc, 1 - auc))


def separability(feat: pd.DataFrame, cols: list[str], categ: set[str]) -> pd.DataFrame:
    rows = []
    datasets = sorted(feat["dataset"].unique())
    for c in cols:
        if c not in feat.columns:
            continue
        r = {"feature": c, "kind": "metadata" if c in META_FEATURES else "signal",
             "auroc_label": single_feature_auroc(feat[c], feat["label"].to_numpy(), c in categ)}
        if len(datasets) >= 2:
            per = [single_feature_auroc(feat[c], (feat["dataset"] == d).to_numpy().astype(int), c in categ)
                   for d in datasets]
            r["auroc_dataset"] = float(np.mean(per))
        else:
            r["auroc_dataset"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows).sort_values("auroc_label", ascending=False).reset_index(drop=True)


def shortcut_baseline(feat: pd.DataFrame, numeric: list[str], categ: list[str], seed: int) -> dict:
    """Out-of-fold logistic regression on cheap signal features, grouped by group_id."""
    X = feat[[c for c in numeric if c in feat.columns]].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.nunique() > 1].fillna(X.median())
    for c in categ:
        if c in feat.columns and feat[c].nunique() > 1:
            X = pd.concat([X, pd.get_dummies(feat[c].astype(str), prefix=c, dtype=float)], axis=1)
    y = feat["label"].to_numpy()
    groups = feat["group_id"].to_numpy()
    if X.shape[1] == 0:
        return {"features": [], "auroc": 0.5, "eer": 0.5, "bal_acc": 0.5, "note": "all features constant"}
    n_splits = min(5, len(np.unique(groups)))
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            scores[te] = 0.5
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                  random_state=seed))
        clf.fit(X.iloc[tr], y[tr])
        scores[te] = clf.predict_proba(X.iloc[te])[:, 1]
    m = metrics.all_metrics(y, scores)
    return {"features": list(X.columns), "auroc": m["auroc"], "eer": m["eer"], "bal_acc": m["bal_acc@0.5"],
            "n": int(len(y)), "folds": n_splits}


def stratified_files(meta: pd.DataFrame, max_files: int, seed: int) -> pd.DataFrame:
    if len(meta) <= max_files:
        return meta
    frac = max_files / len(meta)
    shuffled = meta.sample(frac=1.0, random_state=seed)
    quota = shuffled.groupby(["dataset", "generator"])["track_id"].transform(
        lambda g: max(1, int(math.ceil(len(g) * frac))))
    return shuffled[shuffled.groupby(["dataset", "generator"]).cumcount() < quota].reset_index(drop=True)


def plot_mean_spectra(feat: pd.DataFrame, specs: np.ndarray, stage: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, (col, title) in zip(axes, (("label", "per class"), ("dataset", "per dataset"))):
        for key, idx in feat.groupby(col).groups.items():
            name = {0: "human", 1: "AI"}.get(key, key) if col == "label" else key
            m = np.nanmean(specs[np.asarray(list(idx))], axis=0)
            ax.plot(GRID_HZ / 1000, m, label=f"{name} (n={len(idx)})")
        ax.set_xlabel("frequency (kHz)")
        ax.set_title(f"Mean spectrum {title} - {stage}")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("power (dB)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def plot_hist(feat: pd.DataFrame, sep: pd.DataFrame, stage: str, out: Path) -> None:
    top = [f for f in sep.query("kind == 'signal'")["feature"] if pd.api.types.is_numeric_dtype(feat[f])][:6]
    if not top:
        return
    fig, axes = plt.subplots(1, len(top), figsize=(3.2 * len(top), 3))
    for ax, f in zip(np.atleast_1d(axes), top):
        for lab, name in ((0, "human"), (1, "AI")):
            v = pd.to_numeric(feat.loc[feat["label"] == lab, f], errors="coerce").dropna()
            ax.hist(v, bins=20, alpha=0.6, label=name)
        auc = sep.set_index("feature").loc[f, "auroc_label"]
        ax.set_title(f"{f}\nAUROC {auc:.2f}", fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(f"Most separating cheap features - {stage}")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def plot_auroc_bars(seps: dict[str, pd.DataFrame], warn: float, out: Path) -> None:
    feats = [f for f in seps["raw"]["feature"]]
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(feats)), 4))
    w = 0.8 / len(seps)
    for i, (stage, sep) in enumerate(seps.items()):
        s = sep.set_index("feature")["auroc_label"].reindex(feats).fillna(0.5)
        ax.bar(np.arange(len(feats)) + i * w, s.values, width=w, label=stage)
    ax.axhline(warn, color="red", ls="--", lw=1, label=f"warning ({warn})")
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set_xticks(np.arange(len(feats)) + w * (len(seps) - 1) / 2)
    ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("single-feature AUROC (human vs AI)")
    ax.set_title("Shortcut audit: before vs after normalization")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    seed = int(cfg.project.seed)
    print_header("Shortcut audit")
    meta = stratified_files(load_metadata(paths.metadata_csv), args.max_files or int(cfg.shortcut.max_files), seed)
    print(f"{len(meta)} files | datasets {sorted(meta['dataset'].unique())}")

    stages = {"raw": cfg, "norm": apply_cli_overrides(cfg, ['normalization.codec_roundtrip="none"'])}
    mp3_ok = A.check_soundfile_mp3()["mp3_read"] or A.ffmpeg_path() is not None
    if mp3_ok:
        stages["norm_mp3"] = apply_cli_overrides(cfg, ['normalization.codec_roundtrip="mp3"'])
    else:
        print("MP3 round-trip unavailable (no soundfile MP3, no ffmpeg): stage norm_mp3 skipped")

    warn, base_warn = float(cfg.shortcut.auroc_warn), float(cfg.shortcut.baseline_warn)
    seps, baselines, lines = {}, {}, []
    for stage, scfg in stages.items():
        rows, specs = [], []
        for r in tqdm(list(meta.itertuples(index=False)), desc=stage, unit="file"):
            try:
                f, s = file_features(r.path, scfg, "raw" if stage == "raw" else "norm")
            except Exception as e:  # one undecodable file must not kill the audit
                print(f"SKIPPED {r.path}: {type(e).__name__}: {e}", flush=True)
                continue
            rows.append({"track_id": r.track_id, "group_id": r.group_id, "label": r.label,
                         "generator": r.generator, "dataset": r.dataset, **f})
            specs.append(s)
        feat = pd.DataFrame(rows)
        feat.to_csv(paths.audit / f"features_{stage}.csv", index=False)
        cols = (SIGNAL_NUMERIC + SIGNAL_CATEG if stage == "raw" else
                [c for c in SIGNAL_NUMERIC if c in feat.columns]) + META_FEATURES
        sep = separability(feat, cols, set(SIGNAL_CATEG) | {"folder"})
        sep.to_csv(paths.audit / f"separability_{stage}.csv", index=False)
        seps[stage] = sep
        baselines[stage] = shortcut_baseline(feat, SIGNAL_NUMERIC, SIGNAL_CATEG if stage == "raw" else [], seed)
        plot_mean_spectra(feat, np.stack(specs), stage, paths.plots / f"mean_spectrum_{stage}.png")
        plot_hist(feat, sep, stage, paths.plots / f"shortcut_hist_{stage}.png")

        lines.append(f"\n=== stage: {stage} ===")
        lines.append(sep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        flagged = sep[(sep["auroc_label"] >= warn) & (sep["kind"] == "signal")]
        for f in flagged.itertuples():
            lines.append(f"SHORTCUT WARNING [{stage}]: '{f.feature}' alone separates human/AI (AUROC {f.auroc_label:.2f})")
        for f in sep[(sep["auroc_label"] >= warn) & (sep["kind"] == "metadata")].itertuples():
            lines.append(f"metadata correlate [{stage}]: '{f.feature}' (AUROC {f.auroc_label:.2f}): invisible to the "
                         "CNN, but never split or select data by it")
        b = baselines[stage]
        lines.append(f"shortcut baseline [{stage}] (logistic regression, {b.get('folds', 0)}-fold GroupKFold): "
                     f"AUROC {b['auroc']:.3f}, EER {b['eer']:.3f}, bal.acc {b['bal_acc']:.3f}")

    save_json(baselines, paths.audit / "baseline.json")
    plot_auroc_bars(seps, warn, paths.plots / "shortcut_auroc.png")

    lines.append("\n=== VERDICT ===")
    raw_flags = seps["raw"].query("kind == 'signal' and auroc_label >= @warn")["feature"].tolist()
    lines.append(f"raw files: {len(raw_flags)} signal shortcut(s) {raw_flags}")
    for stage in [s for s in stages if s != "raw"]:
        flags = seps[stage].query("kind == 'signal' and auroc_label >= @warn")["feature"].tolist()
        gone = [f for f in raw_flags if f not in flags]
        lines.append(f"{stage}: removed {gone}; still present {flags}")
        b = baselines[stage]["auroc"]
        if b >= base_warn:
            lines.append(f"  -> shortcut baseline AUROC {b:.2f} >= {base_warn}: cheap features still separate the "
                         "classes after normalization. A high CNN score on this data is NOT evidence of learning "
                         "generation artifacts. (Expected on --synthetic data: artifacts were injected on purpose.)")
        else:
            lines.append(f"  -> shortcut baseline AUROC {b:.2f} < {base_warn}: no cheap cue left that we measure.")
    lines.append("\nRecommended normalization (already the default chain in audio.normalize_waveform): resample to "
                 f"{cfg.audio.sample_rate} Hz, mono, low-pass {cfg.normalization.lowpass_hz:.0f} Hz, loudness "
                 f"{cfg.normalization.loudness} to {cfg.normalization.target_db} dB, fixed {cfg.audio.excerpt_s:.0f} s "
                 "excerpts; optional MP3 round-trip if codec/bitrate features stay separable. Re-run this script after "
                 "any change: a shortcut is gone when its AUROC drops below the warning line in plots/shortcut_auroc.png "
                 "AND the shortcut baseline falls towards 0.5.")
    text = "\n".join(lines)
    (paths.audit / "verdict.txt").write_text(text)
    print(text)
    print(f"\nSaved {paths.audit} and plots/shortcut_*.png, plots/mean_spectrum_*.png")


if __name__ == "__main__":
    main()
