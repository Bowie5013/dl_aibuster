"""
Detection metrics. Convention everywhere: label 1 = AI (positive), score = P(AI).

EER is computed from the ROC curve (point where FPR = FNR, linear interpolation).
Balanced accuracy is reported at a fixed threshold 0.5 and at the threshold chosen
on VALIDATION (the val EER threshold), which is the honest operating point for test.
threshold_at_fpr gives a second honest operating point: a fixed false-alarm rate on
HUMAN validation clips, which transfers to unseen generators (the val EER threshold
depends on the generators in validation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def _check(y, s):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    if y.shape != s.shape:
        raise ValueError("labels and scores differ in shape")
    return y, s


def eer(y, s) -> tuple[float, float]:
    """(EER, threshold at EER). Returns (nan, 0.5) when only one class is present."""
    y, s = _check(y, s)
    if len(np.unique(y)) < 2:
        return float("nan"), 0.5
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    # interpolate between i and its neighbour where the sign of (fnr - fpr) changes
    j = i + 1 if i + 1 < len(fpr) and (fnr[i] - fpr[i]) * (fnr[i + 1] - fpr[i + 1]) <= 0 else max(i - 1, 0)
    d1, d2 = fnr[i] - fpr[i], fnr[j] - fpr[j]
    if j != i and d1 != d2:
        w = d1 / (d1 - d2)
        e = fpr[i] + w * (fpr[j] - fpr[i])
    else:
        e = (fpr[i] + fnr[i]) / 2
    t = thr[i] if np.isfinite(thr[i]) else 1.0
    return float(e), float(min(max(t, 0.0), 1.0))


def auroc(y, s) -> float:
    y, s = _check(y, s)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def confusion(y, s, threshold: float = 0.5) -> np.ndarray:
    """2x2 [[TN, FP], [FN, TP]] (rows = true human/AI, cols = predicted human/AI)."""
    y, s = _check(y, s)
    p = (s >= threshold).astype(int)
    return np.array([[np.sum((y == 0) & (p == 0)), np.sum((y == 0) & (p == 1))],
                     [np.sum((y == 1) & (p == 0)), np.sum((y == 1) & (p == 1))]])


def balanced_accuracy(y, s, threshold: float = 0.5) -> float:
    cm = confusion(y, s, threshold)
    rec = [cm[i, i] / cm[i].sum() for i in range(2) if cm[i].sum() > 0]
    return float(np.mean(rec)) if rec else float("nan")


def threshold_at_fpr(human_scores, target_fpr: float) -> float:
    """Threshold t such that at most target_fpr of these HUMAN scores satisfy score >= t.

    Fitted on human validation clips only, so it does not depend on which AI generators are in
    validation: the human class is the same in every protocol, unlike the val EER threshold.
    """
    h = np.sort(np.asarray(human_scores, dtype=float))[::-1]
    if h.size == 0:
        raise ValueError("no human scores to fit a threshold on")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    k = int(np.floor(target_fpr * h.size))  # at most k human scores may lie at or above t
    return float(np.nextafter(h[k], np.inf))  # strictly above the (k+1)-th largest: ties stay below


def at_threshold(y, s, threshold: float) -> dict:
    """Detection rate (TPR on AI), false-alarm rate (FPR on human) and balanced accuracy at one threshold."""
    cm = confusion(y, s, threshold)
    tpr = cm[1, 1] / cm[1].sum() if cm[1].sum() else float("nan")
    fpr = cm[0, 1] / cm[0].sum() if cm[0].sum() else float("nan")
    return {"tpr": float(tpr), "fpr": float(fpr), "bal_acc": balanced_accuracy(y, s, threshold)}


def all_metrics(y, s, threshold: float | None = None) -> dict:
    """EER, AUROC, balanced accuracy at 0.5 and at `threshold` (e.g. the val EER threshold)."""
    e, t_eer = eer(y, s)
    out = {"n": int(len(y)), "n_ai": int(np.sum(y)), "n_human": int(len(y) - np.sum(y)),
           "eer": e, "auroc": auroc(y, s), "eer_threshold": t_eer,
           "bal_acc@0.5": balanced_accuracy(y, s, 0.5)}
    if threshold is not None:
        out["threshold_from_val"] = float(threshold)
        out["bal_acc@val_thr"] = balanced_accuracy(y, s, threshold)
        out["confusion@val_thr"] = confusion(y, s, threshold).tolist()
    out["confusion@0.5"] = confusion(y, s, 0.5).tolist()
    return out


def per_generator(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per generator in df (columns label, generator, score).

    For AI generators: detection rate (recall of AI at `threshold`) and AUROC/EER of
    that generator against ALL human rows of the same split. For 'human': specificity.
    """
    rows = []
    human = df[df["label"] == 0]
    for gen, g in df.groupby("generator"):
        if (g["label"] == 0).all():
            rows.append({"generator": gen, "n": len(g), "rate_pred_ai": float((g["score"] >= threshold).mean()),
                         "specificity": float((g["score"] < threshold).mean()), "auroc_vs_human": np.nan,
                         "eer_vs_human": np.nan})
            continue
        both = pd.concat([human, g[g["label"] == 1]])
        e, _ = eer(both["label"], both["score"])
        rows.append({"generator": gen, "n": len(g), "rate_pred_ai": float((g["score"] >= threshold).mean()),
                     "specificity": np.nan, "auroc_vs_human": auroc(both["label"], both["score"]),
                     "eer_vs_human": e})
    return pd.DataFrame(rows)
