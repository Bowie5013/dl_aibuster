"""
Dataset, DataLoaders, the training loop (lab-style restore_best with copy.deepcopy)
and prediction. Shared by steps 05, 06, 07 and 08.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import metrics
from spectrogram import FeatureStore, Normalizer, fit_normalizer, normalizer_path


class SpectrogramDataset(Dataset):
    """Returns (spectrogram (1, F, T) float32, label, row index)."""

    def __init__(self, store: FeatureStore, excerpts: pd.DataFrame, normalizer: Normalizer,
                 crop_frames: int = 0, freq_mask: int = 0, time_mask: int = 0, train: bool = False,
                 labels: np.ndarray | None = None, seed: int = 0):
        self.store = store
        self.ids = excerpts["excerpt_id"].tolist()
        self.labels = np.asarray(labels if labels is not None else excerpts["label"], dtype=np.int64)
        self.norm = normalizer
        self.crop = int(crop_frames)
        self.freq_mask, self.time_mask = int(freq_mask), int(time_mask)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.norm(self.store.get(self.ids[i]))  # (1, F, T)
        T = x.shape[-1]
        if self.crop and self.crop < T:
            start = int(self.rng.integers(0, T - self.crop + 1)) if self.train else (T - self.crop) // 2
            x = x[..., start:start + self.crop]
        if self.train and (self.freq_mask or self.time_mask):
            x = x.copy()
            if self.freq_mask:  # SpecAugment-style masks, train only; 0 = the normalized mean
                w = int(self.rng.integers(0, self.freq_mask + 1))
                f0 = int(self.rng.integers(0, max(1, x.shape[1] - w)))
                x[:, f0:f0 + w, :] = 0.0
            if self.time_mask:
                w = int(self.rng.integers(0, self.time_mask + 1))
                t0 = int(self.rng.integers(0, max(1, x.shape[2] - w)))
                x[:, :, t0:t0 + w] = 0.0
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.labels[i]), i


def _worker_init(worker_id: int):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def load_split_frames(split_dir: Path) -> dict[str, pd.DataFrame]:
    if not split_dir.exists():
        raise FileNotFoundError(f"{split_dir} not found. Run 04_split_and_balance.py first.")
    out = {}
    for name in ("train", "val", "test", "test_seen"):
        p = split_dir / f"{name}.csv"
        if p.exists():
            out[name] = pd.read_csv(p, dtype={"track_id": str, "group_id": str, "excerpt_id": str,
                                              "generator": str, "dataset": str})
    return out


def get_normalizer(store: FeatureStore, feature_dir: Path, protocol: str, train_df: pd.DataFrame,
                   max_excerpts: int, seed: int) -> Normalizer:
    """Load the protocol's normalizer, fitting it on TRAIN excerpts if it does not exist yet."""
    path = normalizer_path(feature_dir, protocol)
    if path.exists():
        return Normalizer.load(path)
    norm = fit_normalizer(store.get, train_df["excerpt_id"], max_excerpts=max_excerpts, seed=seed)
    norm.save(path, protocol, len(train_df))
    return norm


def subset(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified random subset (quick-check mode). Keeps both classes."""
    if n <= 0 or len(df) <= n:
        return df
    parts = [g.sample(n=max(1, int(round(n * len(g) / len(df)))), random_state=seed)
             for _, g in df.groupby("label")]
    return pd.concat(parts).sort_index().reset_index(drop=True)


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), generator=g, drop_last=False,
                      worker_init_fn=_worker_init if num_workers > 0 else None,
                      persistent_workers=num_workers > 0)


def make_optimizer(name: str, params, lr: float, weight_decay: float):
    params = [p for p in params if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"unknown optimizer '{name}' (adamw | adam | sgd)")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device, amp: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """(labels, P(AI), mean CE loss) over a loader."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    ys, ps, total = [], [], 0.0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        total += loss_fn(logits, y).item()
        ps.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        ys.append(y.cpu().numpy())
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    return y_all, p_all, total / max(len(y_all), 1)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, optimizer, device,
                epochs: int, patience: int, class_weights: dict | None = None, amp: bool = True,
                grad_clip: float = 0.0, restore_best: bool = True, log=print, epoch_callback=None) -> dict:
    """Lab-style loop: history per epoch, best epoch = lowest val loss, early stopping,
    and restore_best loads the best weights (kept with copy.deepcopy) at the end.
    epoch_callback(epoch, model, optimizer, history) runs after every epoch (last checkpoint)."""
    use_amp = amp and device.type == "cuda"
    w = None
    if class_weights:
        w = torch.tensor([class_weights[0], class_weights[1]], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = {"train_loss": [], "val_loss": [], "val_auroc": [], "val_eer": [], "val_bal_acc": [],
               "epoch_time_s": [], "best_epoch": 0}
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        yv, pv, val_loss = predict(model, val_loader, device, amp)
        m = metrics.all_metrics(yv, pv)
        history["train_loss"].append(total / max(n, 1))
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(m["auroc"])
        history["val_eer"].append(m["eer"])
        history["val_bal_acc"].append(m["bal_acc@0.5"])
        history["epoch_time_s"].append(time.time() - t0)
        improved = val_loss < best_loss
        if improved:
            best_loss, bad_epochs = val_loss, 0
            history["best_epoch"] = epoch
            if restore_best:
                best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
        log(f"epoch {epoch:03d}/{epochs} | train {history['train_loss'][-1]:.4f} | val {val_loss:.4f} "
            f"| AUROC {m['auroc']:.3f} EER {m['eer']:.3f} balacc {m['bal_acc@0.5']:.3f} "
            f"| {history['epoch_time_s'][-1]:.1f}s{' *' if improved else ''}")
        if epoch_callback is not None:
            epoch_callback(epoch, model, optimizer, history)
        if patience and bad_epochs >= patience:
            log(f"early stopping: no val-loss improvement for {patience} epochs")
            break
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    return history


def summarize(history: dict) -> str:
    i = history["best_epoch"] - 1
    return (f"best epoch {i + 1}: val loss {history['val_loss'][i]:.4f}, AUROC {history['val_auroc'][i]:.3f}, "
            f"EER {history['val_eer'][i]:.3f} | last: train {history['train_loss'][-1]:.4f}, "
            f"val {history['val_loss'][-1]:.4f}")
