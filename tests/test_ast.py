"""AST: features match the official extractor, the model keeps the (B,1,F,T) -> (B,2) contract,
and adding it changed nothing for the existing CNN features."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config  # noqa: E402
from spectrogram import compute_spectrogram, expected_frames, feature_tag, kaldi_fbank  # noqa: E402

transformers = pytest.importorskip("transformers")
from model import AST_TINY, build_model  # noqa: E402


def _wave(n=160000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    return (0.1 * rng.standard_normal(n) + 0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_fbank_matches_official_ast_extractor():
    """Protects against feeding the pretrained AST features it was not trained on."""
    x = _wave()
    ref = transformers.ASTFeatureExtractor()._extract_fbank_features(x, max_length=998)
    ours = kaldi_fbank(torch.from_numpy(x), 16000).T.numpy()
    assert ours.shape == ref.shape == (998, 128)
    assert np.abs(ours - ref).max() < 1e-2


def test_ast_preset_features():
    cfg = load_config("config/local.toml,config/ast.toml")
    spec = compute_spectrogram(_wave(), cfg)
    assert spec.shape == (1, 128, expected_frames(cfg)) == (1, 128, 998)
    assert cfg.train.model == "ast" and feature_tag(cfg).startswith("fbank128_win400_hop160_")


def test_cnn_feature_tag_unchanged():
    """Protects the existing cluster feature folder: its name must not move."""
    assert feature_tag(load_config("config/wice.toml")) == "stft_nfft1024_hop320_6f6bbff5"


@pytest.mark.parametrize("t", [998, 400, 1100])
def test_tiny_ast_contract(t):
    m = build_model("ast", ast_config=AST_TINY, dropout=0.0).eval()
    with torch.no_grad():
        assert m(torch.randn(2, 1, 128, t)).shape == (2, 2)


def test_ast_rejects_cnn_features():
    m = build_model("ast", ast_config=AST_TINY)
    with pytest.raises(ValueError, match="fbank"):
        m(torch.randn(1, 1, 513, 501))


def test_ast_missing_weights_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="00d_download_ast"):
        build_model("ast", ast_weights=tmp_path / "nope")


def test_ast_checkpoint_round_trip():
    """08_evaluate rebuilds the model from the checkpoint's ast_config, then loads the weights."""
    a = build_model("ast", ast_config=AST_TINY).eval()
    b = build_model("ast", ast_config=AST_TINY).eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 1, 128, 998)
    with torch.no_grad():
        torch.testing.assert_close(a(x), b(x))
