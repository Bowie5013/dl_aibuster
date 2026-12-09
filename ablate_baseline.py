"""Which feature groups carry the shortcut baseline? Leave-one-group-out + single-group AUROC.
Usage: python ablate_baseline.py [artifacts/shortcut_audit/features_norm_mp3.csv]"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUPS = {
    "level (rms, lufs, clip)": ["rms_db", "lufs", "clip_frac"],
    "silence/length (lead, trail, duration)": ["lead_silence_s", "trail_silence_s", "duration"],
    "spectrum (bandwidth, hf_energy, flatness)": ["bandwidth_hz", "hf_energy_db", "spectral_flatness"],
    "noise floor": ["noise_floor_db"],
}
f = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "artifacts/shortcut_audit/features_norm_mp3.csv")
y, g = f["label"].to_numpy(), f["group_id"].to_numpy()

def auroc(cols):
    cols = [c for c in cols if c in f.columns and f[c].nunique() > 1]
    if not cols:
        return float("nan")
    X = f[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(np.unique(g)))).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        m.fit(X.iloc[tr], y[tr]); s[te] = m.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, s)

allc = [c for v in GROUPS.values() for c in v]
print(f"all features: {auroc(allc):.3f}")
for name, cols in GROUPS.items():
    rest = [c for c in allc if c not in cols]
    print(f"{name:45s} alone {auroc(cols):.3f} | without it {auroc(rest):.3f}")
print("\nmean per class:")
print(f.groupby("label")[[c for c in allc if c in f.columns]].mean().T.round(3).to_string())
