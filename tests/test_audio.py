"""Silence-trim tests: intro silence must not survive normalization, and trimming must not create
a new length cue (the default "lead" mode keeps the tail, so 10 s AI clips stay 10 s)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import normalize_waveform, silence_edges, trim_silence  # noqa: E402
from common import load_config  # noqa: E402

SR = 16000


def tone(seconds: float, amp: float = 0.5, f: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    # -100 dBFS noise, well below the -50 dB threshold: real "silence" is rarely exact zeros
    return (1e-5 * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)


def padded(lead_s: float = 1.0, body_s: float = 2.0, trail_s: float = 1.0) -> np.ndarray:
    return np.concatenate([silence(lead_s), tone(body_s), silence(trail_s)])


def test_lead_mode_cuts_intro_and_keeps_tail():
    """Protects the default: only the intro goes, so clip length depends on the audio, not the class."""
    y = trim_silence(padded(), SR, edges="lead")
    assert len(y) == pytest.approx(3.0 * SR, abs=SR * 0.02)
    lead, trail = silence_edges(y, SR)
    assert lead == 0.0
    assert trail == pytest.approx(1.0, abs=0.02)


def test_both_mode_cuts_both_edges():
    y = trim_silence(padded(), SR, edges="both")
    assert len(y) == pytest.approx(2.0 * SR, abs=SR * 0.02)
    assert silence_edges(y, SR) == (0.0, 0.0)


def test_unchanged_without_silence():
    x = tone(3.0)
    assert np.array_equal(trim_silence(x, SR), x)


def test_all_silent_input_is_returned_unchanged():
    """Protects against an all-silent file becoming an empty array (crash in excerpting)."""
    x = silence(2.0)
    assert np.array_equal(trim_silence(x, SR), x)


@pytest.mark.parametrize("enabled", [True, False])
def test_normalize_waveform_respects_config(enabled):
    """Protects the wiring: the config switch, not just the function, decides whether trimming happens."""
    cfg = load_config("config/local.toml",
                      overrides={"normalization": {"trim_silence": enabled, "trim_edges": "lead",
                                                   "codec_roundtrip": "none"}})
    y, sr = normalize_waveform(padded(), SR, cfg)
    assert sr == SR
    lead, _ = silence_edges(y, sr)
    if enabled:
        assert lead == 0.0
    else:
        assert lead == pytest.approx(1.0, abs=0.05)
