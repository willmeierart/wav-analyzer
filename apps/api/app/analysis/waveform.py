"""Rekordbox-style 3-band waveform peak extraction.

Splits the mono mixdown into low / mid / high bands, then computes a per-column
peak envelope for each band. The frontend colors each column by blending the
band magnitudes (low=blue, mid=amber, high=white).
"""

from __future__ import annotations

import numpy as np

from .dsp import butter_band
from .loader import LoadedAudio

# Crossover points roughly matching rekordbox's perceptual split.
LOW_HZ = 200.0
HIGH_HZ = 2000.0


def compute_waveform(audio: LoadedAudio, columns: int = 2000) -> dict:
    mono = audio.mono.astype(np.float64)
    sr = audio.sample_rate

    columns = int(min(columns, max(1, mono.size)))

    low = butter_band(mono, sr, None, LOW_HZ)
    mid = butter_band(mono, sr, LOW_HZ, HIGH_HZ)
    high = butter_band(mono, sr, HIGH_HZ, None)

    low_p = _column_peaks(low, columns)
    mid_p = _column_peaks(mid, columns)
    high_p = _column_peaks(high, columns)
    peak = _column_peaks(mono, columns)

    # Normalize all bands by the global peak so relative band loudness is kept.
    norm = max(float(peak.max()), 1e-9)
    low_p /= norm
    mid_p /= norm
    high_p /= norm
    peak /= norm

    return {
        "columns": columns,
        "durationSec": audio.duration_sec,
        "sampleRate": sr,
        "peak": _round(peak),
        "low": _round(low_p),
        "mid": _round(mid_p),
        "high": _round(high_p),
    }


def _column_peaks(x: np.ndarray, columns: int) -> np.ndarray:
    """Max absolute amplitude per column block."""
    n = x.size
    edges = np.linspace(0, n, columns + 1, dtype=np.int64)
    out = np.zeros(columns, dtype=np.float64)
    for i in range(columns):
        a, b = edges[i], edges[i + 1]
        if b > a:
            out[i] = np.max(np.abs(x[a:b]))
    return out


def _round(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in x]
