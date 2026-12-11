"""Human-anchored threshold tests: the false-alarm rate on the clips it was fitted on never exceeds
the target, ties cannot push it over, and at_threshold reports TPR/FPR consistently with confusion()."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics  # noqa: E402


@pytest.mark.parametrize("target", [0.0, 0.01, 0.05, 0.2])
@pytest.mark.parametrize("n", [7, 100, 1000])
def test_fpr_on_fitting_set_never_exceeds_target(target, n):
    """Protects the guarantee the poster states: 'at most p% of human clips flagged'."""
    h = np.random.default_rng(n).random(n)
    t = metrics.threshold_at_fpr(h, target)
    assert np.mean(h >= t) <= target + 1e-12


def test_target_is_reached_when_scores_are_distinct():
    h = np.linspace(0, 1, 1000)
    t = metrics.threshold_at_fpr(h, 0.05)
    assert np.mean(h >= t) == pytest.approx(0.05, abs=0.001)


def test_ties_stay_below_threshold():
    """Protects against saturated scores (many humans at exactly 1.0) silently raising the false-alarm rate."""
    h = np.array([1.0] * 30 + [0.1] * 70)
    t = metrics.threshold_at_fpr(h, 0.05)
    assert np.mean(h >= t) == 0.0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        metrics.threshold_at_fpr([], 0.05)
    with pytest.raises(ValueError):
        metrics.threshold_at_fpr([0.1, 0.2], 1.0)


def test_at_threshold_matches_confusion():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.4, 0.6, 0.7, 0.8])
    r = metrics.at_threshold(y, s, 0.5)
    assert r["fpr"] == pytest.approx(0.25)   # one of four humans >= 0.5
    assert r["tpr"] == pytest.approx(0.75)   # three of four AI >= 0.5
    assert r["bal_acc"] == pytest.approx(metrics.balanced_accuracy(y, s, 0.5))
