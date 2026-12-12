"""
The ONE spectrogram function (compute_spectrogram) used by step 03, step 09, the
dataloaders and any future Transformer, plus the sharded feature store and the
train-only normalizer.

Storage: features live in processed/features/<tag>/shard_XXXXX.npy, each an array
(N, F, T) in float16, plus index.csv (one row per excerpt). A few hundred large
files instead of tens of thousands of small ones keeps Lustre happy. FeatureStore
reads one excerpt with a single positioned read (seek + readinto) instead of a memmap:
same bytes, but one request to the file system instead of ~130 page faults, which
is much faster on Lustre (read_mode="mmap" keeps the old path for comparison).
The tag is a hash of every setting that changes the features, so a tuning trial
with another n_fft/hop gets its own folder instead of silently reusing old ones.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

FEATURE_KEYS_AUDIO = ("sample_rate", "excerpt_s", "max_excerpts_per_track", "min_excerpt_fraction")
FEATURE_KEYS_NORM = ("loudness", "target_db", "lowpass_hz", "codec_roundtrip", "codec_bitrate_kbps")
FEATURE_KEYS_SPEC = ("kind", "n_fft", "hop", "win_length", "window", "top_db", "n_mels", "fmin", "fmax")


def feature_settings(cfg) -> dict:
    return {
        "audio": {k: cfg.audio[k] for k in FEATURE_KEYS_AUDIO},
        "normalization": {k: cfg.normalization[k] for k in FEATURE_KEYS_NORM},
        "spectrogram": {k: cfg.spectrogram[k] for k in FEATURE_KEYS_SPEC},
    }


def feature_tag(cfg) -> str:
    s = cfg.spectrogram
    digest = hashlib.sha1(json.dumps(feature_settings(cfg), sort_keys=True).encode()).hexdigest()[:8]
    if s.kind == "fbank":  # n_fft is not a setting there (the frame is padded to a power of 2)
        return f"fbank{s.n_mels}_win{s.win_length}_hop{s.hop}_{digest}"
    return f"{s.kind}_nfft{s.n_fft}_hop{s.hop}_{digest}"


# ---------------------------------------------------------------------------
# Spectrogram
# ---------------------------------------------------------------------------

_WINDOWS = {"hann": torch.hann_window, "hamming": torch.hamming_window, "blackman": torch.blackman_window}


def mel_filterbank(n_freqs: int, n_mels: int, sr: int, fmin: float, fmax: float) -> torch.Tensor:
    """Triangular HTK-style mel filterbank, shape (n_mels, n_freqs)."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    fmax = fmax or sr / 2
    freqs = np.linspace(0, sr / 2, n_freqs)
    mel_pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = mel_pts[i], mel_pts[i + 1], mel_pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return torch.from_numpy(fb)


def kaldi_fbank(x: torch.Tensor, sr: int, n_mels: int = 128, frame_length: int = 400, frame_shift: int = 160,
                low_freq: float = 20.0, preemph: float = 0.97) -> torch.Tensor:
    """Kaldi-style log mel filterbank, as used to pretrain AST: shape (n_mels, frames).

    Same recipe as torchaudio.compliance.kaldi.fbank(htk_compat=True, window_type='hanning',
    dither=0, use_energy=False) that the AST authors use, in plain torch (no torchaudio needed):
    snip_edges framing, per-frame DC removal, pre-emphasis, Hann window, FFT padded to a
    power of 2, triangular filters spaced on the Kaldi mel scale, natural log of the energy.
    """
    if x.numel() < frame_length:
        x = torch.nn.functional.pad(x, (0, frame_length - x.numel()))
    frames = x.unfold(0, frame_length, frame_shift)  # (T, L), snip_edges=True
    frames = frames - frames.mean(dim=1, keepdim=True)
    prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)
    frames = frames - preemph * prev
    frames = frames * torch.hann_window(frame_length, periodic=False, dtype=frames.dtype, device=frames.device)
    n_fft = 1 << (frame_length - 1).bit_length()
    power = torch.fft.rfft(frames, n=n_fft).abs().pow(2)  # (T, n_fft/2 + 1)

    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    n_bins = n_fft // 2
    lo, hi = mel(low_freq), mel(sr / 2)
    delta = (hi - lo) / (n_mels + 1)
    fft_mel = mel(np.arange(n_bins) * sr / n_fft)
    bank = np.zeros((n_mels, n_bins + 1), dtype=np.float32)  # last FFT bin (Nyquist) gets no weight
    for m in range(n_mels):
        left, center, right = lo + m * delta, lo + (m + 1) * delta, lo + (m + 2) * delta
        up = (fft_mel - left) / (center - left)
        down = (right - fft_mel) / (right - center)
        bank[m, :n_bins] = np.maximum(0.0, np.minimum(up, down))
    energies = power @ torch.from_numpy(bank).to(power.device).T
    return torch.log(energies.clamp_min(torch.finfo(torch.float32).eps)).T


def compute_spectrogram(wave, cfg) -> torch.Tensor:
    """Log-magnitude spectrogram in dB, shape (1, F, T).

    wave: 1-D numpy array or tensor at cfg.audio.sample_rate (already normalized).
    Values are clamped to [max - top_db, max] and then shifted so the per-excerpt
    maximum is 0 dB: absolute level carries no information the model could exploit.
    F = n_fft // 2 + 1 for 'stft', n_mels for 'mel'.
    kind 'fbank' is different on purpose: the Kaldi log filterbank AST was pretrained on
    (natural log, no top_db, no peak shift), so the pretrained weights see familiar input.
    """
    s = cfg.spectrogram
    x = torch.as_tensor(np.asarray(wave, dtype=np.float32)) if not torch.is_tensor(wave) else wave.float()
    if x.ndim != 1:
        raise ValueError(f"compute_spectrogram expects a mono 1-D waveform, got shape {tuple(x.shape)}")
    if s.kind == "fbank":
        return kaldi_fbank(x, int(cfg.audio.sample_rate), int(s.n_mels), int(s.win_length), int(s.hop)).unsqueeze(0)
    win_length = int(s.win_length or s.n_fft)
    window = _WINDOWS[s.window](win_length, device=x.device)
    spec = torch.stft(x, n_fft=int(s.n_fft), hop_length=int(s.hop), win_length=win_length,
                      window=window, center=True, return_complex=True)
    power = spec.abs().pow(2)
    if s.kind == "mel":
        fb = mel_filterbank(power.shape[0], int(s.n_mels), int(cfg.audio.sample_rate),
                            float(s.fmin), float(s.fmax)).to(power.device)
        power = fb @ power
    elif s.kind != "stft":
        raise ValueError(f"spectrogram.kind must be 'stft', 'mel' or 'fbank', got '{s.kind}'")
    db = 10.0 * torch.log10(power.clamp_min(1e-10))
    db = torch.maximum(db, db.max() - float(s.top_db))
    db = db - db.max()
    return db.unsqueeze(0)


def expected_frames(cfg) -> int:
    n = int(round(cfg.audio.excerpt_s * cfg.audio.sample_rate))
    if cfg.spectrogram.kind == "fbank":  # snip_edges framing, no centre padding
        return 1 + (n - int(cfg.spectrogram.win_length)) // int(cfg.spectrogram.hop)
    return n // int(cfg.spectrogram.hop) + 1


# ---------------------------------------------------------------------------
# Sharded store
# ---------------------------------------------------------------------------

class ShardWriter:
    """Buffers excerpts and writes (N, F, T) float16 shards + index rows."""

    def __init__(self, out_dir: Path, shard_size: int, dtype: str = "float16"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.dtype = np.dtype(dtype)
        self.buffer: list[np.ndarray] = []
        self.rows: list[dict] = []
        self.index_rows: list[dict] = []
        self.shard_id = 0

    def add(self, spec: np.ndarray, row: dict) -> None:
        self.buffer.append(spec.astype(self.dtype))
        self.rows.append(row)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        name = f"shard_{self.shard_id:05d}.npy"
        np.save(self.out_dir / name, np.stack(self.buffer))
        for i, row in enumerate(self.rows):
            self.index_rows.append({**row, "shard": name, "row": i})
        self.buffer, self.rows = [], []
        self.shard_id += 1

    def close(self):
        import pandas as pd
        self.flush()
        df = pd.DataFrame(self.index_rows)
        df.to_csv(self.out_dir / "index.csv", index=False)
        return df


class FeatureStore:
    """Read-only access to a feature folder written by step 03."""

    def __init__(self, feature_dir: Path, read_mode: str = "read"):
        import pandas as pd
        if read_mode not in ("read", "mmap"):
            raise ValueError(f"read_mode must be 'read' or 'mmap', got {read_mode!r}")
        self.dir = Path(feature_dir)
        self.read_mode = read_mode
        index_path = self.dir / "index.csv"
        if not index_path.exists():
            raise FileNotFoundError(f"{index_path} not found. Run 03_make_spectrograms.py first.")
        self.index = pd.read_csv(index_path, dtype={"track_id": str, "group_id": str,
                                                    "excerpt_id": str, "generator": str, "dataset": str})
        self._pos = {eid: i for i, eid in enumerate(self.index["excerpt_id"])}
        self._loc = list(zip(self.index["shard"].astype(str), self.index["row"].astype(int)))
        self._shards: dict[str, np.ndarray] = {}
        self._files: dict[str, tuple] = {}
        meta_path = self.dir / "features.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def _shard(self, name: str) -> np.ndarray:
        if name not in self._shards:  # opened lazily: each DataLoader worker gets its own memmap
            self._shards[name] = np.load(self.dir / name, mmap_mode="r")
        return self._shards[name]

    def _file(self, name: str) -> tuple:
        """(open file, data offset, row shape, dtype) of a shard, from its .npy header."""
        if name not in self._files:
            f = open(self.dir / name, "rb")
            version = np.lib.format.read_magic(f)
            read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                           else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = read_header(f)
            if fortran:
                raise ValueError(f"{name}: Fortran-ordered shard, rewrite it with step 03")
            self._files[name] = (f, f.tell(), tuple(shape[1:]), np.dtype(dtype))
        return self._files[name]

    def get(self, excerpt_id: str) -> np.ndarray:
        name, row = self._loc[self._pos[excerpt_id]]
        if self.read_mode == "mmap":
            return np.asarray(self._shard(name)[row], dtype=np.float32)
        f, offset, shape, dtype = self._file(name)
        out = np.empty(shape, dtype=dtype)
        f.seek(offset + row * out.nbytes)
        if f.readinto(memoryview(out).cast("B")) != out.nbytes:
            raise IOError(f"{name}: short read at row {row}")
        return out.astype(np.float32)

    def __getstate__(self):  # do not pickle open memmaps/files into worker processes
        state = self.__dict__.copy()
        state["_shards"] = {}
        state["_files"] = {}
        return state


# ---------------------------------------------------------------------------
# Normalization: statistics from TRAIN excerpts only
# ---------------------------------------------------------------------------

class Normalizer:
    """Per-frequency-bin standardization: (x - mean[f]) / std[f]."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, fitted_on: list[str] | None = None):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-3)
        self.fitted_on = fitted_on or []

    def __call__(self, spec: np.ndarray) -> np.ndarray:
        return (spec - self.mean[None, :, None]) / self.std[None, :, None]

    def save(self, path: Path, protocol: str, n_excerpts: int) -> None:
        np.savez(path, mean=self.mean, std=self.std, protocol=protocol, n_excerpts=n_excerpts,
                 fitted_on_hash=hashlib.sha1("|".join(sorted(self.fitted_on)).encode()).hexdigest())

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        d = np.load(path)
        return cls(d["mean"], d["std"])


def fit_normalizer(get_spec, train_excerpt_ids, max_excerpts: int = 5000, seed: int = 0) -> Normalizer:
    """Mean/std per frequency bin over (a random subset of) TRAIN excerpts only.

    get_spec: callable excerpt_id -> (1, F, T) array. Only the ids passed in are ever
    read, which is what tests/test_splits.py checks.
    """
    ids = list(train_excerpt_ids)
    if not ids:
        raise ValueError("fit_normalizer: empty training set")
    if len(ids) > max_excerpts:
        rng = np.random.default_rng(seed)
        ids = list(rng.choice(ids, size=max_excerpts, replace=False))
    total = total_sq = None
    count = 0
    for eid in ids:
        x = np.asarray(get_spec(eid), dtype=np.float64)[0]  # (F, T)
        s, sq = x.sum(axis=1), np.square(x).sum(axis=1)
        total = s if total is None else total + s
        total_sq = sq if total_sq is None else total_sq + sq
        count += x.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0.0))
    return Normalizer(mean, std, fitted_on=ids)


def normalizer_path(feature_dir: Path, protocol: str) -> Path:
    return Path(feature_dir) / f"norm_{protocol}.npz"
