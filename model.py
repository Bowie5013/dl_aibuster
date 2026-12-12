"""
Models. Every model takes a batch of spectrograms (B, 1, F, T) and returns logits
(B, 2) (index 1 = AI). That is the whole contract: an audio Transformer only has to
follow it and register itself in MODELS; data, training and evaluation code stay
untouched.

Like the labs, this module imports nothing from common.py: settings are passed in
by build_model().
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """4 x (Conv3x3 -> BN -> ReLU -> MaxPool), global average pool, dropout, linear.

    Global pooling makes it independent of F and T, so crop length and n_fft/hop can
    be tuned without touching the model.
    """

    def __init__(self, n_classes: int = 2, channels=(16, 32, 64, 128), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 1
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class ResNet18Audio(nn.Module):
    """torchvision ResNet18 with ImageNet weights from a LOCAL file (never downloaded here).

    1-channel input: conv1's RGB filters are summed into one channel, which keeps the
    pretrained edge/texture detectors (same response as feeding a grey image).
    mode='frozen': only the new fc head trains (Lab 2 pattern). mode='full': all layers.
    """

    def __init__(self, weights_path: str | Path | None, n_classes: int = 2, mode: str = "frozen",
                 dropout: float = 0.0):
        super().__init__()
        from torchvision.models import resnet18
        self.r = resnet18()
        if weights_path is not None:
            weights_path = Path(weights_path)
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"ResNet18 weights not found at {weights_path}. Copy them from "
                    "/staging/leuven/stg_00220/Labs/Lab2/Pretrained/hub/checkpoints/resnet18-f37072fd.pth "
                    "or download on a LOGIN node (see 00_download_and_upload.sh).")
            self.r.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        w = self.r.conv1.weight.data.sum(dim=1, keepdim=True)  # (64, 1, 7, 7)
        self.r.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.r.conv1.weight.data.copy_(w)
        self.r.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_classes))
        if mode not in ("frozen", "full"):
            raise ValueError("resnet mode must be 'frozen' or 'full'")
        self.mode = mode
        if mode == "frozen":
            for name, p in self.named_parameters():
                p.requires_grad = name.startswith("r.fc")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen":  # keep ImageNet BatchNorm statistics fixed in a frozen backbone
            for m in self.r.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.r(x)


class ASTAudio(nn.Module):
    """Audio Spectrogram Transformer (Gong et al., 2021), pretrained on AudioSet, new 2-class head.

    Input: Kaldi log-mel filterbank features (spectrogram.kind = "fbank", 128 bins, 10 ms hop),
    standardized per bin by our train-only Normalizer, shape (B, 1, 128, T). AST expects
    (B, T, 128) at roughly half unit variance and exactly max_length frames, so forward()
    transposes, scales by 0.5 and pads (with 0 = the train mean) or crops T.
    The weights come from a LOCAL folder written by 00d_download_ast.py (never downloaded here).
    weights_dir=None builds a randomly initialized AST: for code checks, and as the empty shell
    that 08_evaluate fills from a checkpoint. config_overrides (e.g. a tiny model) only for tests.
    """

    def __init__(self, weights_dir: str | Path | None, n_classes: int = 2, dropout: float = 0.1,
                 grad_checkpointing: bool = False, config_overrides: dict | None = None):
        super().__init__()
        from transformers import ASTConfig, ASTModel  # lazy: only this model needs transformers
        if weights_dir is not None:
            weights_dir = Path(weights_dir)
            if not (weights_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"AST weights not found in {weights_dir}. Run 00d_download_ast.py on a LOGIN node "
                    "(compute nodes have no internet), or set paths.weights_ast.")
            self.ast = ASTModel.from_pretrained(str(weights_dir))
        else:
            self.ast = ASTModel(ASTConfig(**(config_overrides or {})))
        cfg = self.ast.config
        self.n_mels, self.max_length = int(cfg.num_mel_bins), int(cfg.max_length)
        if grad_checkpointing:
            self.ast.gradient_checkpointing_enable()
        self.head = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Dropout(dropout),
                                  nn.Linear(cfg.hidden_size, n_classes))

    def forward(self, x):
        if x.shape[2] != self.n_mels:
            raise ValueError(f"AST needs {self.n_mels} mel bins, got input {tuple(x.shape)}: use the AST "
                             "features (config/ast.toml: spectrogram.kind = 'fbank').")
        x = 0.5 * x[:, 0].transpose(1, 2)  # (B, T, F)
        t = x.shape[1]
        if t < self.max_length:
            x = nn.functional.pad(x, (0, 0, 0, self.max_length - t))
        elif t > self.max_length:
            x = x[:, :self.max_length]
        return self.head(self.ast(input_values=x).pooler_output)


MODELS = {"small_cnn", "resnet18", "ast"}
# Random tiny AST (~2M params) for CPU code checks only: train.ast_tiny = true.
AST_TINY = {"hidden_size": 192, "num_hidden_layers": 4, "num_attention_heads": 3, "intermediate_size": 768}


def build_model(name: str, *, dropout: float = 0.3, resnet_mode: str = "frozen",
                resnet_weights: str | Path | None = None, ast_weights: str | Path | None = None,
                ast_grad_checkpointing: bool = False, ast_config: dict | None = None) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(dropout=dropout)
    if name == "resnet18":
        return ResNet18Audio(resnet_weights, mode=resnet_mode, dropout=dropout)
    if name == "ast":
        return ASTAudio(ast_weights, dropout=dropout, grad_checkpointing=ast_grad_checkpointing,
                        config_overrides=ast_config)
    raise ValueError(f"unknown model '{name}'. Known: {sorted(MODELS)}. "
                     "New models follow the same (B,1,F,T) -> (B,2) contract.")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
