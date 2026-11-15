"""Model contract tests: every model maps (B, 1, F, T) -> (B, 2) for any F, T."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import build_model, count_parameters  # noqa: E402


@pytest.mark.parametrize("shape", [(2, 1, 513, 501), (2, 1, 257, 200), (3, 1, 128, 64)])
@pytest.mark.parametrize("name", ["small_cnn", "resnet18"])
def test_output_shape_any_input_size(name, shape):
    """Protects against a model that silently depends on one n_fft/hop/crop setting."""
    m = build_model(name, resnet_mode="full", resnet_weights=None).eval()
    with torch.no_grad():
        assert m(torch.randn(*shape)).shape == (shape[0], 2)


def test_resnet_frozen_trains_only_head():
    """Protects against a 'frozen' backbone that is actually being fine-tuned (Lab 2 pattern)."""
    m = build_model("resnet18", resnet_mode="frozen", resnet_weights=None, dropout=0.0)
    assert count_parameters(m) == 512 * 2 + 2
    m.train()
    assert all(not bn.training for bn in m.modules() if isinstance(bn, torch.nn.BatchNorm2d))
    full = build_model("resnet18", resnet_mode="full", resnet_weights=None)
    assert count_parameters(full) == count_parameters(full, trainable_only=False)


def test_resnet_missing_weights_is_a_clear_error(tmp_path):
    """Protects against silently training from random init when the weights file is missing."""
    with pytest.raises(FileNotFoundError, match="resnet18-f37072fd"):
        build_model("resnet18", resnet_weights=tmp_path / "nope.pth")
