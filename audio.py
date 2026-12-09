"""
Audio I/O and the shared normalization chain. Used by steps 02, 03, 09 and the
shortcut audit, so every script sees exactly the same waveform.

Decisions (fixed, do not drift):
- Files are read with soundfile only (no torchaudio / librosa / ffmpeg for decoding).
  MP3 needs libsndfile >= 1.1; check_soundfile_mp3() reports whether it works.
- Resampling: scipy.signal.resample_poly (scipy comes with scikit-learn).
- Optional codec round-trip (MP3): soundfile's MP3 writer if libsndfile supports it,
  else the ffmpeg binary if present, else a clear error. Never silently skipped.

Normalization chain, in this order: mono -> resample -> low-pass -> codec round-trip
-> loudness. Loudness goes last so the round-trip cannot change the final level.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

# ---------------------------------------------------------------------------
# Capability checks
# ---------------------------------------------------------------------------


def libsndfile_version() -> tuple[int, ...]:
    v = sf.__libsndfile_version__
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def check_soundfile_mp3() -> dict:
    """Round-trip a short tone through MP3 with soundfile. Returns a report dict."""
    report = {"soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
              "mp3_listed": "MP3" in sf.available_formats(), "mp3_write": False,
              "mp3_read": False, "error": ""}
    try:
        sr = 16000
        tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, tone, sr, format="MP3")
        report["mp3_write"] = True
        buf.seek(0)
        data, sr2 = sf.read(buf, dtype="float32")
        report["mp3_read"] = len(data) > 0 and sr2 == sr
    except Exception as e:  # noqa: BLE001 - we want the message in the report
        report["error"] = f"{type(e).__name__}: {e}"
    return report


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

@dataclass
class AudioInfo:
    sample_rate: int
    channels: int
    frames: int
    duration: float
    format: str
    subtype: str


def audio_info(path: str | Path) -> AudioInfo:
    info = sf.info(str(path))
    return AudioInfo(int(info.samplerate), int(info.channels), int(info.frames),
                     float(info.duration), str(info.format), str(info.subtype))


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Raw read: float32 array (frames, channels) at the native rate."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sr)


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    frac = Fraction(sr_out, sr_in).limit_denominator(1000)
    y = signal.resample_poly(x, frac.numerator, frac.denominator, axis=0)
    return y.astype(np.float32)


def lowpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 8) -> np.ndarray:
    """Zero-phase Butterworth low-pass. Puts every source on a common bandwidth."""
    if not cutoff_hz or cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return x
    sos = signal.butter(order, cutoff_hz, btype="low", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Loudness
# ---------------------------------------------------------------------------

def rms_db(x: np.ndarray, eps: float = 1e-10) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + eps))


def active_rms_db(x: np.ndarray, sr: int, frame_s: float = 0.1, gate_db: float = -60.0) -> float:
    """RMS over frames above an absolute gate, so silence does not lower the level."""
    n = max(1, int(frame_s * sr))
    frames = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x.reshape(1, -1)
    levels = 10 * np.log10(np.mean(np.square(frames), axis=1) + 1e-12)
    active = levels[levels > gate_db]
    if active.size == 0:
        return float(levels.max())
    return float(10 * np.log10(np.mean(10 ** (active / 10))))


def lufs(x: np.ndarray, sr: int) -> float | None:
    """Integrated loudness (ITU-R BS.1770) if pyloudnorm is installed, else None."""
    try:
        import pyloudnorm
    except ImportError:
        return None
    try:
        value = pyloudnorm.Meter(sr).integrated_loudness(x.astype(np.float64))
        return float(value) if math.isfinite(value) else None
    except ValueError:  # clip shorter than one 400 ms block
        return None


def normalize_loudness(x: np.ndarray, sr: int, method: str, target_db: float) -> np.ndarray:
    if method == "none":
        return x
    if method == "rms":
        level = active_rms_db(x, sr)
    elif method == "lufs":
        level = lufs(x, sr)
        if level is None:
            raise RuntimeError("normalization.loudness = 'lufs' needs pyloudnorm (pip install --user pyloudnorm)")
    else:
        raise ValueError(f"unknown loudness method '{method}'")
    y = x * (10 ** ((target_db - level) / 20))
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0.999:  # avoid creating clipping; report it in the audit instead of hiding it
        y = y * (0.999 / peak)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Codec round-trip
# ---------------------------------------------------------------------------

def codec_roundtrip(x: np.ndarray, sr: int, codec: str, bitrate_kbps: int, backend: str = "auto") -> np.ndarray:
    """Encode + decode so every source carries the same codec fingerprint."""
    if codec == "none":
        return x
    if codec != "mp3":
        raise ValueError(f"unsupported codec '{codec}'")
    if backend in ("auto", "soundfile") and "MP3" in sf.available_formats():
        buf = io.BytesIO()
        # soundfile has no bitrate argument; compression_level 0..1 maps to VBR quality.
        level = float(np.clip(1.0 - (bitrate_kbps - 32) / (320 - 32), 0.0, 1.0))
        sf.write(buf, x, sr, format="MP3", compression_level=level)
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32")
        return _match_length(to_mono(y) if y.ndim == 2 else y, len(x))
    if backend in ("auto", "ffmpeg") and ffmpeg_path():
        with tempfile.TemporaryDirectory() as tmp:
            wav_in, mp3, wav_out = (Path(tmp) / n for n in ("in.wav", "x.mp3", "out.wav"))
            sf.write(wav_in, x, sr, subtype="FLOAT")
            run = lambda args: subprocess.run(args, check=True, capture_output=True)  # noqa: E731
            run([ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(wav_in), "-b:a", f"{bitrate_kbps}k", str(mp3)])
            run([ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(mp3), "-ar", str(sr), "-ac", "1", str(wav_out)])
            y, _ = sf.read(wav_out, dtype="float32")
        return _match_length(y, len(x))
    raise RuntimeError(
        "codec_roundtrip='mp3' requested but neither soundfile MP3 (libsndfile >= 1.1) nor ffmpeg is available. "
        "Set normalization.codec_roundtrip = 'none' or install one of them (see 01_check_environment.py)."
    )


def _match_length(y: np.ndarray, n: int) -> np.ndarray:
    """MP3 adds encoder delay/padding; trim/pad back to the input length."""
    if len(y) >= n:
        return y[:n].astype(np.float32)
    return np.pad(y, (0, n - len(y))).astype(np.float32)


# ---------------------------------------------------------------------------
# The full chain
# ---------------------------------------------------------------------------

def normalize_waveform(x: np.ndarray, sr: int, cfg) -> tuple[np.ndarray, int]:
    """x (frames, channels) or (frames,) at native sr -> mono float32 at cfg.audio.sample_rate."""
    norm = cfg.normalization
    target_sr = int(cfg.audio.sample_rate)
    y = to_mono(x)
    y = resample(y, sr, target_sr)
    y = lowpass(y, target_sr, float(norm.lowpass_hz))
    if bool(getattr(norm, "trim_silence", False)):
        y = trim_silence(y, target_sr, float(getattr(norm, "trim_db", -50.0)),
                          edges=str(getattr(norm, "trim_edges", "lead")))
    y = codec_roundtrip(y, target_sr, norm.codec_roundtrip, int(norm.codec_bitrate_kbps), norm.codec_backend)
    y = normalize_loudness(y, target_sr, norm.loudness, float(norm.target_db))
    return y, target_sr


def load_normalized(path: str | Path, cfg) -> tuple[np.ndarray, int]:
    x, sr = read_audio(path)
    return normalize_waveform(x, sr, cfg)


def cut_excerpts(y: np.ndarray, sr: int, excerpt_s: float, max_excerpts: int,
                 min_fraction: float) -> list[tuple[int, np.ndarray]]:
    """Non-overlapping fixed-length excerpts: [(start_sample, excerpt), ...].

    A last excerpt shorter than min_fraction * excerpt_s is dropped; a longer one is
    zero-padded. Clips shorter than that produce no excerpt at all (reported by step 03).
    """
    n = int(round(excerpt_s * sr))
    out = []
    start = 0
    while start < len(y) and (max_excerpts <= 0 or len(out) < max_excerpts):
        seg = y[start:start + n]
        if len(seg) < n:
            if len(seg) < min_fraction * n:
                break
            seg = np.pad(seg, (0, n - len(seg)))
        out.append((start, seg.astype(np.float32)))
        start += n
    return out


# ---------------------------------------------------------------------------
# Cheap descriptors (shortcut audit, step 02, step 09)
# ---------------------------------------------------------------------------

def silence_edges(x: np.ndarray, sr: int, thresh_db: float = -50.0, frame_s: float = 0.02) -> tuple[float, float]:
    """Seconds of leading and trailing silence (frames below thresh_db dBFS)."""
    n = max(1, int(frame_s * sr))
    m = len(x) // n
    if m == 0:
        return 0.0, 0.0
    levels = 10 * np.log10(np.mean(np.square(x[: m * n].reshape(m, n)), axis=1) + 1e-12)
    loud = np.flatnonzero(levels > thresh_db)
    if loud.size == 0:
        return len(x) / sr, len(x) / sr
    return loud[0] * n / sr, (m - 1 - loud[-1]) * n / sr


def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -50.0, frame_s: float = 0.02,
                 edges: str = "lead") -> np.ndarray:
    """Cut leading (edges="lead") or leading+trailing (edges="both") frames below thresh_db dBFS.

    "lead" is the default: trimming the tail shortens generated 10 s clips, which are then zero-padded
    or dropped, creating new length/trailing-silence cues that only the AI class has.

    Applied to every file of both classes so intro silence/fade-in (human tracks) and the
    abrupt start of generated clips cannot be used as a shortcut. All-silent input is returned unchanged.
    """
    lead, trail = silence_edges(x, sr, thresh_db, frame_s)
    start = int(round(lead * sr))
    end = len(x) - (int(round(trail * sr)) if edges == "both" else 0)
    if end - start < int(frame_s * sr):
        return x
    return x[start:end]


def clipping_fraction(x: np.ndarray, level: float = 0.999) -> float:
    return float(np.mean(np.abs(x) >= level)) if x.size else 0.0


def mean_spectrum_db(x: np.ndarray, sr: int, n_fft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Welch average power spectrum in dB (freqs, dB)."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    f, p = signal.welch(x, fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
    return f, 10 * np.log10(p + 1e-20)


def bandwidth_hz(x: np.ndarray, sr: int, rel_db: float = -60.0, n_fft: int = 2048) -> float:
    """Highest frequency whose mean power is within rel_db of the spectral peak.

    Catches MP3 low-pass (~16 kHz) and generators that output 16/24 kHz audio
    that was later upsampled (no energy above 8/12 kHz).
    """
    f, db = mean_spectrum_db(x, sr, n_fft)
    above = np.flatnonzero(db > db.max() + rel_db)
    return float(f[above[-1]]) if above.size else 0.0
