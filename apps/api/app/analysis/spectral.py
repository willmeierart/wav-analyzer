"""Tonal / frequency-balance analysis."""

from __future__ import annotations

import numpy as np

from ..schema import (
    Assessment,
    FrequencyBandEnergy,
    SpectralReport,
    SpectrumCurve,
)
from .dsp import power_db
from .loader import LoadedAudio

# (id, label, low_hz, high_hz)
BANDS = [
    ("sub", "Sub", 20.0, 60.0),
    ("bass", "Bass", 60.0, 250.0),
    ("low_mid", "Low mids", 250.0, 500.0),
    ("mid", "Mids", 500.0, 2000.0),
    ("high_mid", "High mids", 2000.0, 4000.0),
    ("presence", "Presence", 4000.0, 8000.0),
    ("air", "Air", 8000.0, 20000.0),
]


def analyze_spectral(
    audio: LoadedAudio,
    *,
    target_curve: SpectrumCurve | dict | None = None,
) -> SpectralReport:
    """Tonal analysis.

    `target_curve` optionally overrides the built-in synthetic genre curve with a
    corpus-averaged target (freqs/db from the reference library). When provided it
    is interpolated onto the spectrum grid and used both for the ``targetCurve``
    overlay and the ``targetDeviationDb`` computation. When ``None`` the behavior
    is unchanged: the trustworthy built-in synthetic curve is used.
    """
    mono = audio.mono.astype(np.float64)
    sr = audio.sample_rate

    n_fft = 4096
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))

    # Long-term average spectrum via Welch-style averaging of windowed FFTs.
    hop = n_fft // 2
    window = np.hanning(n_fft)
    n_frames = 1 + (mono.size - n_fft) // hop
    n_frames = max(1, n_frames)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + n_fft]
        if seg.size < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.size))
        spec = np.fft.rfft(seg * window)
        psd += np.abs(spec) ** 2
    psd /= n_frames
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    spectrum = _log_spectrum(freqs, psd)
    target = (
        _resolve_target_override(target_curve, spectrum.freqs)
        if target_curve is not None
        else _target_curve(spectrum.freqs)
    )
    bands = _band_energies(freqs, psd)

    centroid = float(np.sum(freqs * psd) / max(np.sum(psd), 1e-12))
    rolloff = _rolloff(freqs, psd, 0.85)
    flatness = _flatness(psd)
    tilt = _spectral_tilt(np.asarray(spectrum.freqs), np.asarray(spectrum.db))
    deviation = _target_deviation(spectrum, target)
    sub_rumble = _sub_rumble(freqs, psd)

    descriptors, assessments = _assess(
        bands, centroid, flatness, tilt, deviation, sub_rumble
    )

    return SpectralReport(
        spectrum=spectrum,
        targetCurve=target,
        bands=bands,
        spectralCentroidHz=round(centroid, 1),
        spectralRolloffHz=round(rolloff, 1),
        spectralFlatness=round(flatness, 4),
        tiltDbPerOct=round(tilt, 2),
        targetDeviationDb=round(deviation, 2),
        subRumbleDb=round(sub_rumble, 2),
        tonalDescriptors=descriptors,
        assessments=assessments,
    )


def _target_curve(freqs: list[float]) -> SpectrumCurve:
    """Reference tonal target grounded in published long-term-average-spectrum data.

    Rather than a hand-drawn ideal, the contour follows measured LTAS of
    commercial recordings:
    - ~-4.53 dB/octave between ~90 Hz and 4.5 kHz (Elowsson & Friberg, 2017),
      consistent with the ~5 dB/oct over 100 Hz-4 kHz reported by Pestana et al.
      (2013, AES 134th Convention);
    - a gradually steeper roll-off above ~4.5 kHz (both papers);
    - an extended, fairly flat low end below ~90 Hz easing off in the deep sub,
      reflecting the extended low end typical of electronic/dance material.

    Normalized to a 0 dB peak; deviation is compared shape-only (mean-removed),
    so this is a reference contour, not a hard rule.
    """
    f = np.asarray(freqs, dtype=np.float64)
    lf = np.log2(np.maximum(f, 1.0))
    corner = 90.0  # low corner where the main slope begins
    knee = 4500.0  # high-frequency steepening point
    slope = -4.53  # dB/oct, Elowsson & Friberg (2017), 89 Hz-4.5 kHz
    extra_hf = -1.6  # additional dB/oct above the knee (gradual steepening)
    deep_sub = -3.0  # dB/oct deep-sub roll-off below 30 Hz

    db = slope * (lf - np.log2(corner))
    db = np.where(f < corner, 0.0, db)  # flat-ish extended low end below the corner
    db = db + np.where(f > knee, extra_hf * (lf - np.log2(knee)), 0.0)
    db = db + np.where(f < 30.0, deep_sub * (np.log2(30.0) - lf), 0.0)
    db = db - float(np.max(db))
    return SpectrumCurve(freqs=freqs, db=[round(float(x), 2) for x in db])


def _resolve_target_override(
    override: SpectrumCurve | dict, freqs: list[float]
) -> SpectrumCurve:
    """Interpolate a corpus-averaged target onto the spectrum's freq grid.

    The override (a corpus-averaged curve from the reference library) lives on its
    own log-frequency grid which generally differs from the analyzed spectrum, so
    we resample it onto `freqs` before it can be used for overlay + deviation.
    Normalized to 0 dB peak to match the synthetic curve's convention. Falls back
    to the synthetic curve if the override is malformed.
    """
    if isinstance(override, SpectrumCurve):
        of, od = override.freqs, override.db
    else:
        of, od = override.get("freqs", []), override.get("db", [])

    target_f = np.asarray(of, dtype=np.float64)
    target_db = np.asarray(od, dtype=np.float64)
    if target_f.size < 2 or target_f.size != target_db.size:
        return _target_curve(freqs)

    order = np.argsort(target_f)
    target_f, target_db = target_f[order], target_db[order]
    grid = np.asarray(freqs, dtype=np.float64)
    interp = np.interp(grid, target_f, target_db)
    interp = interp - float(np.max(interp))  # 0 dB peak, like the synthetic curve
    return SpectrumCurve(freqs=list(freqs), db=[round(float(x), 2) for x in interp])


def reeval_spectral_target(
    spectral: SpectralReport, target_curve: SpectrumCurve | dict | None
) -> SpectralReport:
    """Recompute ONLY the target-relative spectral fields against a new target.

    Cheap re-evaluation path: the measured ``spectrum``, ``bands``, centroid,
    tilt, rumble, flatness, etc. are all target-INDEPENDENT, so re-evaluating an
    already-analyzed track against a different tonal target reuses them verbatim
    and recomputes just the ``targetCurve`` overlay, the ``targetDeviationDb`` and
    its surfaced assessment from the STORED measured spectrum + the new target —
    no audio is reloaded. ``target_curve`` is a corpus/genre override
    (``{freqs, db}``) or ``None`` for the built-in synthetic default. Uses the
    exact same target construction (:func:`_resolve_target_override` /
    :func:`_target_curve`) and deviation metric (:func:`_target_deviation`) as
    :func:`analyze_spectral`, so the result is identical to a fresh analysis
    against the same target. Returns a NEW ``SpectralReport``; the input is not
    mutated.
    """
    spectrum = spectral.spectrum
    target = (
        _resolve_target_override(target_curve, spectrum.freqs)
        if target_curve is not None
        else _target_curve(spectrum.freqs)
    )
    deviation = round(_target_deviation(spectrum, target), 2)
    updated = spectral.model_copy(deep=True)
    updated.targetCurve = target
    updated.targetDeviationDb = deviation
    # Keep the surfaced "Deviation from genre target" assessment in sync with the
    # recomputed value (mirrors the verdict bands used in :func:`_assess`).
    for a in updated.assessments:
        if a.id == "target_deviation":
            a.value = f"{deviation:.1f} dB RMS"
            a.numeric = deviation
            a.verdict = "good" if deviation < 4 else "warn" if deviation < 7 else "bad"
            break
    return updated


def _spectral_tilt(freqs: np.ndarray, db: np.ndarray) -> float:
    """Linear slope of magnitude vs log2(freq), expressed in dB/octave."""
    mask = freqs >= 100.0
    if np.count_nonzero(mask) < 4:
        return 0.0
    x = np.log2(freqs[mask])
    y = db[mask]
    slope = float(np.polyfit(x, y, 1)[0])
    return slope


def _target_deviation(spectrum: SpectrumCurve, target: SpectrumCurve) -> float:
    a = np.asarray(spectrum.db)
    b = np.asarray(target.db)
    # Align both to their mean so we compare shape, not absolute level.
    a = a - np.mean(a)
    b = b - np.mean(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _sub_rumble(freqs: np.ndarray, psd: np.ndarray) -> float:
    """Energy below 30 Hz relative to 30-120 Hz, in dB (rumble/DC indicator)."""
    sub = float(np.sum(psd[(freqs > 0) & (freqs < 30)]))
    bass = float(np.sum(psd[(freqs >= 30) & (freqs < 120)])) + 1e-12
    return float(power_db(sub / bass))


def _log_spectrum(freqs: np.ndarray, psd: np.ndarray, points: int = 256) -> SpectrumCurve:
    fmin, fmax = 20.0, min(20000.0, freqs[-1])
    targets = np.logspace(np.log10(fmin), np.log10(fmax), points)
    # Interpolate PSD (in dB) onto log-spaced frequency grid.
    valid = freqs > 0
    f = freqs[valid]
    p = power_db(psd[valid])
    interp = np.interp(targets, f, p)
    interp -= np.max(interp)  # normalize so 0 dB = loudest bin
    return SpectrumCurve(
        freqs=[round(float(x), 1) for x in targets],
        db=[round(float(x), 2) for x in interp],
    )


def _band_energies(freqs: np.ndarray, psd: np.ndarray) -> list[FrequencyBandEnergy]:
    total = float(np.sum(psd)) + 1e-12
    out: list[FrequencyBandEnergy] = []
    energies = []
    for _id, _label, lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        e = float(np.sum(psd[mask]))
        energies.append(e)
    max_e = max(energies) + 1e-12
    for (band_id, label, lo, hi), e in zip(BANDS, energies, strict=True):
        out.append(
            FrequencyBandEnergy(
                id=band_id,
                label=label,
                lowHz=lo,
                highHz=hi,
                energyDb=round(float(power_db(e / max_e)), 2),
                share=round(e / total, 4),
            )
        )
    return out


def _rolloff(freqs: np.ndarray, psd: np.ndarray, pct: float) -> float:
    cumsum = np.cumsum(psd)
    if cumsum[-1] <= 0:
        return 0.0
    threshold = pct * cumsum[-1]
    idx = int(np.searchsorted(cumsum, threshold))
    idx = min(idx, freqs.size - 1)
    return float(freqs[idx])


def _flatness(psd: np.ndarray) -> float:
    p = psd[psd > 0]
    if p.size == 0:
        return 0.0
    geo = np.exp(np.mean(np.log(p)))
    arith = np.mean(p)
    return float(geo / (arith + 1e-12))


def _assess(
    bands: list[FrequencyBandEnergy],
    centroid: float,
    flatness: float,
    tilt: float,
    deviation: float,
    sub_rumble: float,
) -> tuple[list[str], list[Assessment]]:
    by_id = {b.id: b for b in bands}
    descriptors: list[str] = []
    assessments: list[Assessment] = []

    low_share = by_id["sub"].share + by_id["bass"].share
    high_share = by_id["presence"].share + by_id["air"].share
    mid_share = by_id["low_mid"].share + by_id["mid"].share + by_id["high_mid"].share

    if low_share > 0.55:
        descriptors.append("bass-heavy")
    elif low_share < 0.18:
        descriptors.append("bass-light")
    if high_share > 0.18:
        descriptors.append("bright")
    elif high_share < 0.04:
        descriptors.append("dull")
    if by_id["high_mid"].share > 0.22:
        descriptors.append("harsh")
    if not descriptors:
        descriptors.append("balanced")

    assessments.append(
        Assessment(
            id="tonal_balance",
            label="Tonal balance",
            value=", ".join(descriptors),
            numeric=None,
            unit=None,
            reference="Smooth, gently downward-tilting spectrum",
            kind="inferred",
            confidence=0.7,
            verdict="good" if descriptors == ["balanced"] else "warn",
            detail=(
                f"Low end {low_share*100:.0f}%, mids {mid_share*100:.0f}%, "
                f"highs {high_share*100:.0f}% of total energy."
            ),
        )
    )
    assessments.append(
        Assessment(
            id="spectral_centroid",
            label="Spectral centroid (brightness)",
            value=f"{centroid:.0f} Hz",
            numeric=centroid,
            unit="Hz",
            reference="Bright, full-range masters typically land ~1.5-3 kHz",
            kind="measured",
            confidence=0.9,
            verdict="good" if 1200 <= centroid <= 3500 else "warn",
            detail=(
                "Center of spectral mass (the 'brightness' of the mix). "
                + (
                    f"At {centroid:.0f} Hz this is very dark / bass-dominated — well "
                    "below the ~1.5-3 kHz of bright modern masters, so it can read "
                    "muddy or closed-in."
                    if centroid < 1200
                    else f"At {centroid:.0f} Hz this is brighter than the typical "
                    "~1.5-3 kHz, which can edge toward harsh on club systems."
                    if centroid > 3500
                    else f"At {centroid:.0f} Hz this sits in the bright, full-range "
                    "~1.5-3 kHz zone typical of polished masters."
                )
            ),
        )
    )
    assessments.append(
        Assessment(
            id="spectral_flatness",
            label="Spectral flatness",
            value=f"{flatness:.3f}",
            numeric=flatness,
            unit=None,
            reference="0 = tonal, 1 = noise-like",
            kind="measured",
            confidence=0.85,
            verdict="info",
            detail="Higher values indicate noisier / less tonal content.",
        )
    )
    assessments.append(
        Assessment(
            id="spectral_tilt",
            label="Spectral tilt",
            value=f"{tilt:.2f} dB/oct",
            numeric=tilt,
            unit="dB/oct",
            reference="~ -3 to -4.5 dB/oct for dance masters",
            kind="measured",
            confidence=0.88,
            verdict="good" if -5.5 <= tilt <= -2.0 else "warn",
            detail=(
                "Brighter/flatter than typical; can sound harsh on club systems."
                if tilt > -2.0
                else "Darker than typical; may lack air/clarity."
                if tilt < -5.5
                else "Tilt sits in the expected range for the genre."
            ),
        )
    )
    assessments.append(
        Assessment(
            id="target_deviation",
            label="Deviation from genre target",
            value=f"{deviation:.1f} dB RMS",
            numeric=deviation,
            unit="dB",
            reference="Lower = closer to reference curve",
            kind="inferred",
            confidence=0.65,
            verdict="good" if deviation < 4 else "warn" if deviation < 7 else "bad",
            detail="RMS distance from a melodic/electro/IDM reference spectrum.",
        )
    )
    assessments.append(
        Assessment(
            id="sub_rumble",
            label="Sub-30 Hz rumble",
            value=f"{sub_rumble:.1f} dB vs bass",
            numeric=sub_rumble,
            unit="dB",
            reference="Low is good; high suggests rumble/DC to high-pass",
            kind="measured",
            confidence=0.8,
            verdict="good" if sub_rumble < -12 else "warn" if sub_rumble < -6 else "bad",
            detail=(
                "Significant energy below 30 Hz; consider a high-pass to tighten "
                "the low end and reclaim headroom."
                if sub_rumble >= -12
                else "Clean sub region with little inaudible rumble."
            ),
        )
    )
    return descriptors, assessments
