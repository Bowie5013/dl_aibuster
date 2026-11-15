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


MODELS = {"small_cnn", "resnet18"}


def build_model(name: str, *, dropout: float = 0.3, resnet_mode: str = "frozen",
                resnet_weights: str | Path | None = None) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(dropout=dropout)
    if name == "resnet18":
        return ResNet18Audio(resnet_weights, mode=resnet_mode, dropout=dropout)
    raise ValueError(f"unknown model '{name}'. Known: {sorted(MODELS)}. "
                     "A Transformer goes here: same (B,1,F,T) -> (B,2) contract.")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
