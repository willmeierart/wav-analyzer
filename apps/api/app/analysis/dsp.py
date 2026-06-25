"""Shared DSP helpers used across analysis modules."""

from __future__ import annotations

import numpy as np
from scipy import signal

EPS = 1e-12


def db(x: np.ndarray | float) -> np.ndarray | float:
    """Linear amplitude -> dB."""
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS))


def power_db(x: np.ndarray | float) -> np.ndarray | float:
    """Linear power -> dB."""
    return 10.0 * np.log10(np.maximum(x, EPS))


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def butter_band(
    x: np.ndarray,
    sr: int,
    low_hz: float | None,
    high_hz: float | None,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band/low/high-pass filter.

    Pass `low_hz=None` for a low-pass at `high_hz`, `high_hz=None` for a
    high-pass at `low_hz`. Uses SOS + filtfilt for stability and zero phase.
    """
    nyq = sr / 2.0
    if low_hz is not None and low_hz <= 0:
        low_hz = None
    if high_hz is not None and high_hz >= nyq:
        high_hz = None

    if low_hz is None and high_hz is None:
        return x
    if low_hz is None:
        sos = signal.butter(order, high_hz / nyq, btype="low", output="sos")
    elif high_hz is None:
        sos = signal.butter(order, low_hz / nyq, btype="high", output="sos")
    else:
        sos = signal.butter(
            order, [low_hz / nyq, high_hz / nyq], btype="band", output="sos"
        )
    # filtfilt needs enough samples; fall back to plain filtering otherwise.
    if x.shape[-1] <= 3 * (order * 2):
        return signal.sosfilt(sos, x)
    return signal.sosfiltfilt(sos, x)


def frame_signal(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Split a 1-D signal into overlapping frames (n_frames, frame)."""
    if x.shape[-1] < frame:
        pad = frame - x.shape[-1]
        x = np.pad(x, (0, pad))
    n_frames = 1 + (x.shape[-1] - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def downsample_curve(values: np.ndarray, n: int) -> np.ndarray:
    """Downsample a curve to n points using block max-abs (good for envelopes)."""
    if values.size <= n:
        return values
    edges = np.linspace(0, values.size, n + 1, dtype=int)
    out = np.empty(n, dtype=values.dtype)
    for i in range(n):
        seg = values[edges[i] : edges[i + 1]]
        out[i] = seg[np.argmax(np.abs(seg))] if seg.size else 0.0
    return out


def oversample_true_peak(x: np.ndarray, factor: int = 4) -> float:
    """Estimate true (inter-sample) peak in dBTP via polyphase upsampling."""
    if x.size == 0:
        return -np.inf
    up = signal.resample_poly(x, factor, 1)
    peak = float(np.max(np.abs(up)))
    return float(db(peak))
