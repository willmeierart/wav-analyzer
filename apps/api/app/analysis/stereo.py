"""Stereo field, phase correlation and mono-compatibility analysis."""

from __future__ import annotations

import numpy as np

from ..schema import Assessment, BandTimeSeries, BandWidth, StereoReport, TimeSeries
from .dsp import butter_band, db, frame_signal
from .loader import LoadedAudio

# Band edges for per-band stereo inspection.
_BANDS = [
    ("low", None, 200.0),
    ("mid", 200.0, 2000.0),
    ("high", 2000.0, None),
]

# A LOW-band per-window correlation under this is not mono-safe (mirrors the
# whole-track ``bassMonoSafe = bassCorrelation > 0.5`` rule); used to flag the
# moments in the arrangement where the low end goes mono-fragile.
_BASS_DIP_CORR = 0.5


def analyze_stereo(audio: LoadedAudio) -> StereoReport:
    sr = audio.sample_rate
    dc = [round(float(np.mean(audio.samples[ch])), 6) for ch in range(audio.channels)]

    if audio.channels < 2:
        # Mono file: everything is perfectly correlated by definition.
        curve = TimeSeries(times=[0.0], values=[1.0])
        return StereoReport(
            isMono=True,
            correlation=1.0,
            widthIndex=0.0,
            midEnergyDb=round(float(db(np.sqrt(np.mean(audio.samples[0] ** 2)))), 2),
            sideEnergyDb=-120.0,
            bandWidth=[BandWidth(band=b[0], width=0.0, correlation=1.0) for b in _BANDS],
            correlationCurve=curve,
            monoCompatible=True,
            bassCorrelation=1.0,
            bassMonoSafe=True,
            dcOffset=dc,
            assessments=_assess(True, 1.0, 0.0, 1.0, True, dc),
        )

    left = audio.samples[0].astype(np.float64)
    right = audio.samples[1].astype(np.float64)
    mid = (left + right) / 2.0
    side = (left - right) / 2.0

    mid_e = float(np.sqrt(np.mean(mid**2)))
    side_e = float(np.sqrt(np.mean(side**2)))
    correlation = _correlation(left, right)
    width_index = side_e / (mid_e + 1e-12)

    band_width: list[BandWidth] = []
    band_curves: list[BandTimeSeries] = []
    low_dip_times: list[float] = []
    bass_corr = 1.0
    for name, lo, hi in _BANDS:
        lb = butter_band(left, sr, lo, hi)
        rb = butter_band(right, sr, lo, hi)
        mb = (lb + rb) / 2.0
        sb = (lb - rb) / 2.0
        w = float(np.sqrt(np.mean(sb**2)) / (np.sqrt(np.mean(mb**2)) + 1e-12))
        c = _correlation(lb, rb)
        band_width.append(BandWidth(band=name, width=round(w, 3), correlation=round(c, 3)))
        # Per-band over-time curves (same windowing as the whole-mix curve), so
        # mono-safety can be tracked per band across the arrangement.
        corr_curve, width_curve, dips = _band_over_time(lb, rb, sr, flag_dips=(name == "low"))
        band_curves.append(BandTimeSeries(band=name, correlation=corr_curve, width=width_curve))
        if name == "low":
            bass_corr = c
            low_dip_times = dips

    curve = _correlation_curve(left, right, sr)
    mono_compatible = correlation > 0.2
    bass_mono_safe = bass_corr > 0.5

    return StereoReport(
        isMono=False,
        correlation=round(correlation, 3),
        widthIndex=round(width_index, 3),
        midEnergyDb=round(float(db(mid_e)), 2),
        sideEnergyDb=round(float(db(side_e)), 2),
        bandWidth=band_width,
        correlationCurve=curve,
        monoCompatible=mono_compatible,
        bassCorrelation=round(bass_corr, 3),
        bassMonoSafe=bass_mono_safe,
        dcOffset=dc,
        bandCorrelationCurves=band_curves,
        lowCorrDipTimes=low_dip_times,
        assessments=_assess(
            False, correlation, width_index, bass_corr, bass_mono_safe, dc
        ),
    )


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    na = np.sqrt(np.sum(a**2))
    nb = np.sqrt(np.sum(b**2))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(np.dot(a, b) / (na * nb))


def _correlation_curve(left: np.ndarray, right: np.ndarray, sr: int) -> TimeSeries:
    win = int(0.1 * sr)
    hop = win
    if win <= 0 or left.size < win:
        return TimeSeries(times=[0.0], values=[_correlation(left, right)])
    lf = frame_signal(left, win, hop)
    rf = frame_signal(right, win, hop)
    n = min(lf.shape[0], rf.shape[0], 1500)
    times = []
    values = []
    step = max(1, lf.shape[0] // n)
    for i in range(0, lf.shape[0], step):
        values.append(round(_correlation(lf[i], rf[i]), 3))
        times.append(round((i * hop + win / 2) / sr, 3))
    return TimeSeries(times=times, values=values)


def _band_over_time(
    lb: np.ndarray, rb: np.ndarray, sr: int, *, flag_dips: bool
) -> tuple[TimeSeries, TimeSeries, list[float]]:
    """Per-window correlation + width for one already-band-filtered stereo pair.

    Uses the same 0.1 s non-overlapping windowing as the whole-mix correlation
    curve. When ``flag_dips`` is set (the low band) it also returns the
    window-centre times where the correlation dips below the mono-safe
    threshold — the moments the low end goes mono-fragile.
    """
    win = int(0.1 * sr)
    if win <= 0 or lb.size < win:
        c = round(_correlation(lb, rb), 3)
        ts = TimeSeries(times=[0.0], values=[c])
        dips = [0.0] if (flag_dips and c < _BASS_DIP_CORR) else []
        return ts, TimeSeries(times=[0.0], values=[0.0]), dips
    lf = frame_signal(lb, win, win)
    rf = frame_signal(rb, win, win)
    n = min(lf.shape[0], rf.shape[0])
    step = max(1, n // 1500)
    times: list[float] = []
    corr_vals: list[float] = []
    width_vals: list[float] = []
    dips: list[float] = []
    for i in range(0, n, step):
        c = _correlation(lf[i], rf[i])
        mb = (lf[i] + rf[i]) / 2.0
        sb = (lf[i] - rf[i]) / 2.0
        w = float(np.sqrt(np.mean(sb**2)) / (np.sqrt(np.mean(mb**2)) + 1e-12))
        t = round((i * win + win / 2) / sr, 3)
        times.append(t)
        corr_vals.append(round(c, 3))
        width_vals.append(round(w, 3))
        if flag_dips and c < _BASS_DIP_CORR:
            dips.append(t)
    return (
        TimeSeries(times=times, values=corr_vals),
        TimeSeries(times=times, values=width_vals),
        dips,
    )


def _assess(
    is_mono: bool,
    correlation: float,
    width: float,
    bass_corr: float,
    bass_mono_safe: bool,
    dc: list[float],
) -> list[Assessment]:
    out: list[Assessment] = []
    out.append(
        Assessment(
            id="phase_correlation",
            label="Phase correlation",
            value=f"{correlation:+.2f}",
            numeric=correlation,
            unit=None,
            reference="+1 mono, 0 wide, <0 phase problems",
            kind="measured",
            confidence=0.95,
            verdict="good" if correlation >= 0.2 else "warn" if correlation >= -0.2 else "bad",
            detail=(
                "Negative correlation risks cancellation on mono systems."
                if correlation < 0
                else "Mono-safe overall correlation."
            ),
        )
    )
    out.append(
        Assessment(
            id="bass_mono",
            label="Low-end mono compatibility",
            value=f"corr {bass_corr:+.2f}",
            numeric=bass_corr,
            unit=None,
            reference="Bass should be near-mono for club playback",
            kind="measured",
            confidence=0.9,
            verdict="good" if bass_mono_safe else "bad",
            detail=(
                "Sub/bass is mono-safe; translates well on big systems."
                if bass_mono_safe
                else "Wide/out-of-phase low end can vanish on mono club rigs; "
                "mono the signal below ~120 Hz."
            ),
        )
    )
    out.append(
        Assessment(
            id="stereo_width",
            label="Stereo width",
            value=f"{width:.2f}",
            numeric=width,
            unit=None,
            reference="~0.3-0.8 typical; >1 very wide",
            kind="measured",
            confidence=0.85,
            verdict="good" if 0.15 <= width <= 1.0 else "warn",
            detail="Side/Mid energy ratio. Very high values can feel hollow in mono.",
        )
    )
    max_dc = max((abs(x) for x in dc), default=0.0)
    out.append(
        Assessment(
            id="dc_offset",
            label="DC offset",
            value=f"{max_dc:.5f}",
            numeric=max_dc,
            unit=None,
            reference="Should be ~0",
            kind="measured",
            confidence=0.95,
            verdict="good" if max_dc < 0.002 else "warn",
            detail=(
                "Measurable DC offset; high-pass to remove and reclaim headroom."
                if max_dc >= 0.002
                else "No meaningful DC offset."
            ),
        )
    )
    return out
