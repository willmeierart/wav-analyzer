"""Loudness & dynamics analysis (EBU R128 / ITU-R BS.1770 via pyloudnorm)."""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln

from ..schema import Assessment, LoudnessReport, TimeSeries
from .dsp import db, downsample_curve, oversample_true_peak, rms
from .loader import LoadedAudio

# Common streaming normalization target.
STREAMING_TARGET_LUFS = -14.0


def analyze_loudness(audio: LoadedAudio) -> LoudnessReport:
    sr = audio.sample_rate
    # pyloudnorm wants (frames, channels).
    data = audio.samples.T.astype(np.float64)
    mono = audio.mono.astype(np.float64)

    meter = pyln.Meter(sr)
    try:
        integrated = float(meter.integrated_loudness(data))
    except Exception:
        integrated = -np.inf
    if not np.isfinite(integrated):
        integrated = -70.0

    short_term, st_times = _windowed_loudness(meter, data, sr, window=3.0, hop=1.0)
    momentary, _ = _windowed_loudness(meter, data, sr, window=0.4, hop=0.1)

    st_valid = short_term[np.isfinite(short_term)]
    mo_valid = momentary[np.isfinite(momentary)]
    short_term_max = float(st_valid.max()) if st_valid.size else integrated
    momentary_max = float(mo_valid.max()) if mo_valid.size else integrated
    lra = _loudness_range(short_term)

    sample_peak = float(np.max(np.abs(audio.samples))) if audio.frames else 0.0
    sample_peak_db = float(db(sample_peak))
    true_peak_db = max(oversample_true_peak(audio.samples[ch]) for ch in range(audio.channels))

    crest = sample_peak_db - float(db(rms(mono)))

    clip_count, clip_regions = _detect_clipping(audio.samples)

    # Peak-to-loudness ratios (headroom / punch indicators).
    plr = sample_peak_db - integrated
    psr = true_peak_db - short_term_max
    dr = _dynamic_range(audio.mono.astype(np.float64), sr)

    curve = TimeSeries(
        times=[round(t, 3) for t in st_times.tolist()],
        values=[round(float(v) if np.isfinite(v) else -70.0, 2) for v in short_term],
    )

    assessments = _assess(
        integrated, lra, true_peak_db, crest, clip_count, psr, dr
    )

    return LoudnessReport(
        integratedLufs=round(integrated, 2),
        loudnessRangeLu=round(lra, 2),
        momentaryMaxLufs=round(momentary_max, 2),
        shortTermMaxLufs=round(short_term_max, 2),
        truePeakDbtp=round(true_peak_db, 2),
        samplePeakDbfs=round(sample_peak_db, 2),
        crestFactorDb=round(crest, 2),
        plrDb=round(plr, 2),
        psrDb=round(psr, 2),
        dynamicRangeDr=round(dr, 1),
        clippingSampleCount=int(clip_count),
        clippingRegions=int(clip_regions),
        shortTermCurve=curve,
        assessments=assessments,
    )


def _windowed_loudness(
    meter: pyln.Meter, data: np.ndarray, sr: int, window: float, hop: float
) -> tuple[np.ndarray, np.ndarray]:
    n = data.shape[0]
    win = int(window * sr)
    step = int(hop * sr)
    if win <= 0 or n < win:
        return np.array([]), np.array([])
    starts = np.arange(0, n - win + 1, step)
    out = np.empty(starts.size, dtype=np.float64)
    times = np.empty(starts.size, dtype=np.float64)
    for i, s in enumerate(starts):
        block = data[s : s + win]
        try:
            out[i] = meter.integrated_loudness(block)
        except Exception:
            out[i] = -np.inf
        times[i] = (s + win / 2) / sr
    return out, times


def _loudness_range(short_term: np.ndarray) -> float:
    """EBU R128 Loudness Range (LRA) approximation from short-term values."""
    vals = short_term[np.isfinite(short_term)]
    if vals.size < 2:
        return 0.0
    # Absolute gate at -70 LUFS, then relative gate at -20 LU below the mean.
    gated = vals[vals >= -70.0]
    if gated.size < 2:
        return 0.0
    rel_gate = _mean_loudness(gated) - 20.0
    gated = gated[gated >= rel_gate]
    if gated.size < 2:
        return 0.0
    lo = float(np.percentile(gated, 10))
    hi = float(np.percentile(gated, 95))
    return hi - lo


def _mean_loudness(vals: np.ndarray) -> float:
    energy = np.power(10.0, vals / 10.0)
    return float(10.0 * np.log10(np.mean(energy)))


def _dynamic_range(mono: np.ndarray, sr: int) -> float:
    """TT-style dynamic range: peak minus RMS of the loudest 20% of 3s blocks.

    Approximates the DR meter used in mastering. Higher = more dynamic.
    """
    block = int(3.0 * sr)
    if block <= 0 or mono.size < block:
        peak = float(db(np.max(np.abs(mono)))) if mono.size else -70.0
        rms_db = float(db(rms(mono)))
        return max(0.0, peak - rms_db)
    n = mono.size // block
    blocks = mono[: n * block].reshape(n, block)
    rms_vals = np.sqrt(np.mean(blocks**2, axis=1))
    peak_vals = np.max(np.abs(blocks), axis=1)
    # Use the loudest 20% of blocks (min 1).
    k = max(1, int(round(n * 0.2)))
    order = np.argsort(rms_vals)[::-1][:k]
    loud_rms = np.sqrt(np.mean(rms_vals[order] ** 2))
    loud_peak = np.max(peak_vals[order])
    return float(db(loud_peak) - db(loud_rms))


def _detect_clipping(samples: np.ndarray, thresh: float = 0.9995) -> tuple[int, int]:
    """Count near-full-scale samples and contiguous clipped regions."""
    clipped = np.any(np.abs(samples) >= thresh, axis=0)
    count = int(np.count_nonzero(clipped))
    if count == 0:
        return 0, 0
    # Count runs of >= 3 consecutive clipped samples as distinct regions.
    edges = np.diff(clipped.astype(np.int8))
    starts = np.where(edges == 1)[0] + 1
    ends = np.where(edges == -1)[0] + 1
    if clipped[0]:
        starts = np.r_[0, starts]
    if clipped[-1]:
        ends = np.r_[ends, clipped.size]
    regions = int(np.count_nonzero((ends - starts) >= 3))
    return count, regions


def _assess(
    integrated: float,
    lra: float,
    true_peak: float,
    crest: float,
    clip_count: int,
    psr: float,
    dr: float,
) -> list[Assessment]:
    out: list[Assessment] = []

    out.append(
        Assessment(
            id="integrated_lufs",
            label="Integrated loudness",
            value=f"{integrated:.1f} LUFS",
            numeric=integrated,
            unit="LUFS",
            reference=f"Streaming target ~ {STREAMING_TARGET_LUFS:.0f} LUFS",
            kind="measured",
            confidence=0.98,
            verdict="good" if -16 <= integrated <= -7 else "warn",
            detail=(
                "Louder than streaming targets; platforms will turn this down."
                if integrated > -9
                else "Within a typical range for modern masters."
                if integrated >= -16
                else "Quieter than typical masters."
            ),
        )
    )
    out.append(
        Assessment(
            id="true_peak",
            label="True peak",
            value=f"{true_peak:.2f} dBTP",
            numeric=true_peak,
            unit="dBTP",
            reference="Keep <= -1.0 dBTP",
            kind="measured",
            confidence=0.95,
            verdict="bad" if true_peak > -0.1 else "warn" if true_peak > -1.0 else "good",
            detail=(
                "Exceeds 0 dBFS on inter-sample peaks; risk of codec distortion."
                if true_peak > -0.1
                else "Leave at least 1 dB of true-peak headroom for lossy codecs."
                if true_peak > -1.0
                else "Healthy true-peak headroom."
            ),
        )
    )
    out.append(
        Assessment(
            id="lra",
            label="Macro-dynamics (LRA)",
            value=f"{lra:.1f} LU",
            numeric=lra,
            unit="LU",
            reference="Typical 4-12 LU for club/pop",
            kind="measured",
            confidence=0.9,
            verdict="good" if 4 <= lra <= 14 else "warn",
            detail=(
                "Very flat across the arrangement: little light-and-shade between "
                "sections (a near-constant wall of energy)."
                if lra < 4
                else "Wide arrangement dynamics; check level consistency between sections."
                if lra > 14
                else "Healthy section-to-section contrast across the arrangement."
            ),
        )
    )
    out.append(
        Assessment(
            id="micro_dynamics",
            label="Micro-dynamics (punch)",
            value=f"PSR {psr:.1f} dB",
            numeric=psr,
            unit="dB",
            reference="PSR ~ 6-12 dB = open, punchy transients",
            kind="measured",
            confidence=0.9,
            verdict="good" if psr >= 6 else "warn" if psr >= 4 else "bad",
            detail=(
                f"Transients are wide open and uncompressed (DR {dr:g} dB) — kicks and "
                "snares hit hard moment to moment."
                if psr >= 9
                else f"Healthy transient punch (DR {dr:g} dB)."
                if psr >= 6
                else f"Transients are getting squashed by limiting (DR {dr:g} dB); "
                "the track will feel less punchy."
                if psr >= 4
                else f"Heavily limited transients (DR {dr:g} dB); little punch left "
                "moment to moment."
            ),
        )
    )
    out.append(
        Assessment(
            id="crest_factor",
            label="Crest factor",
            value=f"{crest:.1f} dB",
            numeric=crest,
            unit="dB",
            reference="~6-12 dB common after mastering",
            kind="measured",
            confidence=0.92,
            verdict="good" if crest >= 6 else "warn",
            detail=(
                "Low crest factor suggests heavy limiting/compression."
                if crest < 6
                else "Reasonable peak-to-RMS headroom (supports transient punch)."
            ),
        )
    )
    out.append(
        Assessment(
            id="clipping",
            label="Clipping",
            value=(f"{clip_count} samples" if clip_count else "None detected"),
            numeric=float(clip_count),
            unit="samples",
            reference="0 clipped samples",
            kind="measured",
            confidence=0.85,
            verdict="bad" if clip_count > 50 else "warn" if clip_count else "good",
            detail=(
                "Digital clipping detected; reduce gain before the limiter."
                if clip_count
                else "No hard digital clipping detected."
            ),
        )
    )
    return out


def short_term_for_structure(audio: LoadedAudio) -> np.ndarray:
    """Cheap RMS-dB envelope reused by structure analysis."""
    mono = audio.mono.astype(np.float64)
    n = min(2000, mono.size)
    env = np.abs(mono)
    return downsample_curve(env, n)
