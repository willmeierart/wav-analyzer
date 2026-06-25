"""Reference-track comparison: diff a target mix against a commercial reference.

Given two finished `AnalysisReport`s this builds a structured, honest diff across
the dimensions that matter for mixing/mastering melodic / electro / IDM dance
music — loudness & dynamics, spectral balance, stereo image and musical key —
so a producer can A/B their mix against a reference they trust.

Two layers mirror `narrative.py`:
1. `compare_reports` does the deterministic, faithful diffing (no fabrication).
2. An optional LLM pass rephrases the deterministic summary into natural prose
   under strict guardrails; with no API key / on any error it returns the draft.
"""

from __future__ import annotations

import json

import requests

from ..config import LLMConfig, load_llm_config
from ..schema import (
    ActionItem,
    AnalysisReport,
    ArrangementComparison,
    ComparisonReport,
    ComparisonRow,
    ComparisonSection,
    ComparisonVerdict,
    DeepAnalysisReport,
    DynamicsComparison,
    GapBar,
    MetricKind,
    SpectralBandGap,
    SpectralComparison,
    StemBandGap,
    StemCompareRow,
    StemComparison,
    TimbreComparison,
    TimeSeries,
    Verdict,
)

# Bands where a positive energy delta reads as "brighter" rather than "hotter".
_BRIGHT_BANDS = {"high_mid", "presence", "air"}


def _fmt(value: float, digits: int = 1, unit: str | None = None) -> str:
    text = f"{value:.{digits}f}"
    return f"{text} {unit}" if unit else text


def _delta_text(delta: float, digits: int, unit: str | None) -> str:
    body = f"{delta:+.{digits}f}"
    return f"{body} {unit}" if unit else body


def _row(
    *,
    id: str,
    label: str,
    target: float,
    reference: float,
    unit: str | None,
    higher_word: ComparisonVerdict,
    lower_word: ComparisonVerdict,
    close_tol: float,
    warn_tol: float,
    guidance: str,
    digits: int = 1,
    kind: MetricKind = "measured",
    target_str: str | None = None,
    reference_str: str | None = None,
) -> ComparisonRow:
    """Build a numeric comparison row, classifying severity from |delta|."""
    delta = target - reference
    adelta = abs(delta)
    if adelta <= close_tol:
        verdict: ComparisonVerdict = "matched"
        severity: Verdict = "good"
    else:
        verdict = higher_word if delta > 0 else lower_word
        severity = "warn" if adelta <= warn_tol else "bad"
    return ComparisonRow(
        id=id,
        label=label,
        targetValue=target_str or _fmt(target, digits, unit),
        referenceValue=reference_str or _fmt(reference, digits, unit),
        targetNumeric=round(target, 4),
        referenceNumeric=round(reference, 4),
        delta=round(delta, 4),
        deltaText=_delta_text(delta, digits, unit),
        unit=unit,
        kind=kind,
        verdict=verdict,
        severity=severity,
        guidance=guidance,
    )


def _g(
    label: str,
    delta: float,
    severity: Verdict,
    *,
    digits: int,
    unit: str,
    up: str,
    down: str,
    matched: str,
) -> str:
    """Compose a guidance sentence keyed off the delta direction/size."""
    if severity == "good":
        return matched
    direction = up if delta > 0 else down
    return f"{label} is {abs(delta):.{digits}f} {unit} {direction}."


# --------------------------------------------------------------- loudness --- #


def _loudness_rows(t: AnalysisReport, r: AnalysisReport) -> list[ComparisonRow]:
    tl, rl = t.loudness, r.loudness
    rows = [
        _row(
            id="integratedLufs",
            label="Integrated loudness",
            target=tl.integratedLufs,
            reference=rl.integratedLufs,
            unit="LUFS",
            higher_word="louder",
            lower_word="quieter",
            close_tol=1.0,
            warn_tol=3.0,
            guidance=_g(
                "Your master",
                tl.integratedLufs - rl.integratedLufs,
                "warn" if abs(tl.integratedLufs - rl.integratedLufs) > 1.0 else "good",
                digits=1,
                unit="LU",
                up="louder than the reference — ease the limiter for a fairer A/B",
                down="quieter than the reference — push level (mind true peak) to match",
                matched="Overall level matches the reference closely.",
            ),
        ),
        _row(
            id="loudnessRangeLu",
            label="Loudness range (LRA)",
            target=tl.loudnessRangeLu,
            reference=rl.loudnessRangeLu,
            unit="LU",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=4.0,
            guidance=_g(
                "Your macro-dynamics (LRA)",
                tl.loudnessRangeLu - rl.loudnessRangeLu,
                "warn" if abs(tl.loudnessRangeLu - rl.loudnessRangeLu) > 1.5 else "good",
                digits=1,
                unit="LU",
                up="wider — the arrangement breathes more than the reference",
                down="narrower — flatter than the reference; add section contrast",
                matched="Macro-dynamics track the reference well.",
            ),
        ),
        _row(
            id="crestFactorDb",
            label="Crest factor",
            target=tl.crestFactorDb,
            reference=rl.crestFactorDb,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance=_g(
                "Transient crest",
                tl.crestFactorDb - rl.crestFactorDb,
                "warn" if abs(tl.crestFactorDb - rl.crestFactorDb) > 1.5 else "good",
                digits=1,
                unit="dB",
                up="higher — more transient headroom than the reference",
                down="lower — more compressed/limited than the reference",
                matched="Transient punch matches the reference.",
            ),
        ),
        _row(
            id="psrDb",
            label="PSR (peak / short-term)",
            target=tl.psrDb,
            reference=rl.psrDb,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance=_g(
                "Micro-dynamics (PSR)",
                tl.psrDb - rl.psrDb,
                "warn" if abs(tl.psrDb - rl.psrDb) > 1.5 else "good",
                digits=1,
                unit="dB",
                up="higher — punchier short-term peaks than the reference",
                down="lower — peaks are more squashed than the reference",
                matched="Short-term punch matches the reference.",
            ),
        ),
        _row(
            id="dynamicRangeDr",
            label="Dynamic range (DR)",
            target=tl.dynamicRangeDr,
            reference=rl.dynamicRangeDr,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance=_g(
                "TT dynamic range",
                tl.dynamicRangeDr - rl.dynamicRangeDr,
                "warn" if abs(tl.dynamicRangeDr - rl.dynamicRangeDr) > 1.5 else "good",
                digits=1,
                unit="dB",
                up="higher — more open than the reference",
                down="lower — denser/more limited than the reference",
                matched="Dynamic range matches the reference.",
            ),
        ),
        _row(
            id="truePeakDbtp",
            label="True peak",
            target=tl.truePeakDbtp,
            reference=rl.truePeakDbtp,
            unit="dBTP",
            higher_word="hotter",
            lower_word="softer",
            close_tol=0.5,
            warn_tol=1.5,
            digits=2,
            guidance=_g(
                "True peak",
                tl.truePeakDbtp - rl.truePeakDbtp,
                "warn" if abs(tl.truePeakDbtp - rl.truePeakDbtp) > 0.5 else "good",
                digits=2,
                unit="dB",
                up="hotter than the reference — keep ceiling at -1 dBTP for streaming",
                down="lower than the reference — you have peak headroom to spare",
                matched="True-peak ceiling matches the reference.",
            ),
        ),
    ]
    return rows


# --------------------------------------------------------------- spectrum --- #


def _spectrum_rows(t: AnalysisReport, r: AnalysisReport) -> list[ComparisonRow]:
    rows: list[ComparisonRow] = []
    ref_bands = {b.id: b for b in r.spectral.bands}
    for tb in t.spectral.bands:
        rb = ref_bands.get(tb.id)
        if rb is None:
            continue
        bright = tb.id in _BRIGHT_BANDS
        delta = tb.energyDb - rb.energyDb
        higher: ComparisonVerdict = "brighter" if bright else "hotter"
        lower: ComparisonVerdict = "darker" if bright else "softer"
        up_txt = (
            "louder here than the reference"
            if not bright
            else "brighter here than the reference"
        )
        down_txt = (
            "quieter here than the reference"
            if not bright
            else "darker here than the reference"
        )
        rows.append(
            _row(
                id=f"band_{tb.id}",
                label=tb.label,
                target=tb.energyDb,
                reference=rb.energyDb,
                unit="dB",
                higher_word=higher,
                lower_word=lower,
                close_tol=1.5,
                warn_tol=4.0,
                guidance=_g(
                    tb.label,
                    delta,
                    "warn" if abs(delta) > 1.5 else "good",
                    digits=1,
                    unit="dB",
                    up=up_txt,
                    down=down_txt,
                    matched=f"{tb.label} balance matches the reference.",
                ),
            )
        )

    ts, rs = t.spectral, r.spectral
    rows.append(
        _row(
            id="spectralCentroidHz",
            label="Spectral centroid",
            target=ts.spectralCentroidHz,
            reference=rs.spectralCentroidHz,
            unit="Hz",
            higher_word="brighter",
            lower_word="darker",
            close_tol=400.0,
            warn_tol=1200.0,
            digits=0,
            guidance=_g(
                "Centre of mass",
                ts.spectralCentroidHz - rs.spectralCentroidHz,
                "warn" if abs(ts.spectralCentroidHz - rs.spectralCentroidHz) > 400 else "good",
                digits=0,
                unit="Hz",
                up="higher — your mix is brighter overall than the reference",
                down="lower — your mix is darker overall than the reference",
                matched="Overall brightness matches the reference.",
            ),
        )
    )
    rows.append(
        _row(
            id="tiltDbPerOct",
            label="Spectral tilt",
            target=ts.tiltDbPerOct,
            reference=rs.tiltDbPerOct,
            unit="dB/oct",
            higher_word="brighter",
            lower_word="darker",
            close_tol=0.5,
            warn_tol=1.5,
            digits=2,
            guidance=_g(
                "Tonal tilt",
                ts.tiltDbPerOct - rs.tiltDbPerOct,
                "warn" if abs(ts.tiltDbPerOct - rs.tiltDbPerOct) > 0.5 else "good",
                digits=2,
                unit="dB/oct",
                up="brighter-tilted than the reference (less high-end roll-off)",
                down="darker-tilted than the reference (more high-end roll-off)",
                matched="Spectral tilt matches the reference.",
            ),
        )
    )
    return rows


# ----------------------------------------------------------------- stereo --- #


def _stereo_rows(t: AnalysisReport, r: AnalysisReport) -> list[ComparisonRow]:
    ts, rs = t.stereo, r.stereo
    rows = [
        _row(
            id="widthIndex",
            label="Stereo width",
            target=ts.widthIndex,
            reference=rs.widthIndex,
            unit="",
            higher_word="wider",
            lower_word="narrower",
            close_tol=0.12,
            warn_tol=0.35,
            digits=2,
            guidance=_g(
                "Stereo image",
                ts.widthIndex - rs.widthIndex,
                "warn" if abs(ts.widthIndex - rs.widthIndex) > 0.12 else "good",
                digits=2,
                unit="width",
                up="wider than the reference — check mono fold-down",
                down="narrower than the reference — add width in the sides/highs",
                matched="Stereo width matches the reference.",
            ),
        ),
        # Higher correlation = more mono/correlated => effectively narrower image.
        _row(
            id="correlation",
            label="Phase correlation",
            target=ts.correlation,
            reference=rs.correlation,
            unit="",
            higher_word="narrower",
            lower_word="wider",
            close_tol=0.1,
            warn_tol=0.3,
            digits=2,
            guidance=_g(
                "Phase correlation",
                ts.correlation - rs.correlation,
                "warn" if abs(ts.correlation - rs.correlation) > 0.1 else "good",
                digits=2,
                unit="",
                up="higher (more mono) than the reference",
                down="lower (wider / more out-of-phase) than the reference",
                matched="Phase correlation matches the reference.",
            ),
        ),
    ]

    # Bass mono-safety is a categorical safety check, not a smooth dial.
    t_safe, r_safe = ts.bassMonoSafe, rs.bassMonoSafe
    bass_delta = ts.bassCorrelation - rs.bassCorrelation
    if t_safe and r_safe:
        verdict: ComparisonVerdict = "matched"
        severity: Verdict = "good"
        guidance = "Low end is mono-safe, like the reference."
    elif not t_safe and r_safe:
        verdict = "clash"
        severity = "bad"
        guidance = (
            "Your low end is NOT mono-safe while the reference is — mono the sub/bass "
            "below ~120 Hz to avoid phase cancellation on club/mono systems."
        )
    elif t_safe and not r_safe:
        verdict = "info"
        severity = "good"
        guidance = "Your low end is mono-safe (the reference is looser there)."
    else:
        verdict = "info"
        severity = "warn"
        guidance = "Neither track is fully mono-safe in the low end."
    rows.append(
        ComparisonRow(
            id="bassMonoSafe",
            label="Bass mono-safety",
            targetValue=f"{'safe' if t_safe else 'risky'} ({ts.bassCorrelation:.2f})",
            referenceValue=f"{'safe' if r_safe else 'risky'} ({rs.bassCorrelation:.2f})",
            targetNumeric=round(ts.bassCorrelation, 4),
            referenceNumeric=round(rs.bassCorrelation, 4),
            delta=round(bass_delta, 4),
            deltaText=_delta_text(bass_delta, 2, None),
            unit=None,
            kind="measured",
            verdict=verdict,
            severity=severity,
            guidance=guidance,
        )
    )
    return rows


# ---------------------------------------------------------------- musical --- #


def _parse_camelot(code: str) -> tuple[int, str] | None:
    code = code.strip().upper()
    if len(code) < 2 or code[-1] not in ("A", "B"):
        return None
    try:
        return int(code[:-1]), code[-1]
    except ValueError:
        return None


def _harmonic_relation(t_cam: str, r_cam: str) -> tuple[ComparisonVerdict, Verdict, str]:
    tp, rp = _parse_camelot(t_cam), _parse_camelot(r_cam)
    if tp is None or rp is None:
        return "info", "info", "Could not assess harmonic compatibility."
    (tn, tl), (rn, rl) = tp, rp
    if tn == rn and tl == rl:
        return "compatible", "good", "Same key as the reference — fully compatible."
    if tn == rn and tl != rl:
        return (
            "related",
            "good",
            "Relative major/minor of the reference — harmonically compatible.",
        )
    # Adjacent on the Camelot wheel (±1, wrapping 1..12), same letter.
    if tl == rl and (abs(tn - rn) == 1 or abs(tn - rn) == 11):
        return (
            "related",
            "good",
            "Adjacent on the Camelot wheel — an easy harmonic move from the reference.",
        )
    return (
        "clash",
        "warn",
        "Different, non-adjacent key from the reference — expect a harmonic clash if layered.",
    )


def _musical_rows(t: AnalysisReport, r: AnalysisReport) -> list[ComparisonRow]:
    tm, rm = t.musical, r.musical
    bpm_delta = tm.bpm - rm.bpm
    abpm = abs(bpm_delta)
    if abpm <= 0.5:
        bpm_verdict: ComparisonVerdict = "matched"
        bpm_sev: Verdict = "good"
        bpm_guide = "Tempo matches the reference."
    else:
        bpm_verdict = "info"
        bpm_sev = "good" if abpm <= 2 else "warn"
        bpm_guide = f"Tempo differs by {abpm:.1f} BPM from the reference."
    rows = [
        ComparisonRow(
            id="bpm",
            label="Tempo",
            targetValue=f"{tm.bpm:.1f} BPM",
            referenceValue=f"{rm.bpm:.1f} BPM",
            targetNumeric=round(tm.bpm, 3),
            referenceNumeric=round(rm.bpm, 3),
            delta=round(bpm_delta, 3),
            deltaText=_delta_text(bpm_delta, 1, "BPM"),
            unit="BPM",
            kind="measured",
            verdict=bpm_verdict,
            severity=bpm_sev,
            guidance=bpm_guide,
        )
    ]

    verdict, severity, guidance = _harmonic_relation(tm.camelot, rm.camelot)
    rows.append(
        ComparisonRow(
            id="key",
            label="Key",
            targetValue=f"{tm.keyNotation} ({tm.camelot})",
            referenceValue=f"{rm.keyNotation} ({rm.camelot})",
            targetNumeric=None,
            referenceNumeric=None,
            delta=None,
            deltaText=None,
            unit=None,
            kind="inferred",
            verdict=verdict,
            severity=severity,
            guidance=guidance,
        )
    )
    return rows


# ============================================================================ #
# In-depth comparison: gap dashboard + per-dimension structured diffs           #
# Everything below is DERIVED from the two reports (and best-effort their cached #
# deep results). No fabrication — every number traces back to a measured value. #
# ============================================================================ #

# Friendly stem labels (mirrors the frontend STEM_META): Demucs' "vocals" stem
# is the lead/melody element in instrumental electronic music.
_STEM_LABELS = {
    "drums": "Drums",
    "bass": "Bass",
    "vocals": "Lead / Melody",
    "other": "Other / harmony",
}

# Per-metric tolerance scale (warn boundary) used to normalize a signed gap into
# the diverging-bar magnitude. Bands fall back to a shared dB scale.
_GAP_SCALES: dict[str, float] = {
    "integratedLufs": 3.0,
    "loudnessRangeLu": 4.0,
    "crestFactorDb": 3.0,
    "psrDb": 3.0,
    "plrDb": 3.0,
    "dynamicRangeDr": 3.0,
    "truePeakDbtp": 1.5,
    "spectralCentroidHz": 1200.0,
    "tiltDbPerOct": 1.5,
    "widthIndex": 0.35,
    "correlation": 0.3,
    "transientPunch": 0.3,
    "attackMs": 12.0,
    "transientDensity": 1.5,
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _scale_for(row_id: str) -> float:
    if row_id in _GAP_SCALES:
        return _GAP_SCALES[row_id]
    if row_id.startswith("band_"):
        return 4.0
    return 3.0


def _stem_label(name: str) -> str:
    return _STEM_LABELS.get(name, name)


# ----------------------------------------------------------- gap dashboard --- #


def _gap_bars(sections: list[ComparisonSection]) -> list[GapBar]:
    """Flatten the numeric rows into diverging-bar dashboard entries.

    `magnitude` is the signed gap normalized by each metric's tolerance and
    clamped to [-1, 1] (positive = the target is ABOVE the reference), used only
    to size/direct the bar — the honest figure stays in `deltaText`.
    """
    bars: list[GapBar] = []
    for section in sections:
        for row in section.rows:
            if row.delta is None:
                continue
            scale = _scale_for(row.id)
            magnitude = _clamp(row.delta / scale, -1.0, 1.0) if scale else 0.0
            bars.append(
                GapBar(
                    id=f"{section.id}_{row.id}",
                    label=row.label,
                    targetValue=row.targetValue,
                    referenceValue=row.referenceValue,
                    delta=row.delta,
                    deltaText=row.deltaText,
                    unit=row.unit,
                    magnitude=round(magnitude, 4),
                    severity=row.severity,
                    verdict=row.verdict,
                    group=section.id,
                )
            )
    return bars


# -------------------------------------------------------- spectral detail --- #


def _spectral_comparison(t: AnalysisReport, r: AnalysisReport) -> SpectralComparison:
    """Per-band tonal gaps + both LTAS curves, flagging the largest deviations."""
    ref_bands = {b.id: b for b in r.spectral.bands}
    gaps: list[SpectralBandGap] = []
    for tb in t.spectral.bands:
        rb = ref_bands.get(tb.id)
        if rb is None:
            continue
        gap = round(tb.energyDb - rb.energyDb, 2)
        adelta = abs(gap)
        severity: Verdict = "good" if adelta <= 1.5 else "warn" if adelta <= 4.0 else "bad"
        lo, hi = tb.lowHz, tb.highHz
        rng = f"{lo:.0f}–{hi:.0f} Hz" if hi < 1000 else f"{lo/1000:.1f}–{hi/1000:.1f} kHz"
        if adelta <= 1.0:
            note = f"{tb.label} ({rng}) matches the reference."
        else:
            direction = "hotter than" if gap > 0 else "lighter than"
            note = f"{gap:+.1f} dB {direction} the reference at {rng}."
        gaps.append(
            SpectralBandGap(
                id=tb.id,
                label=tb.label,
                lowHz=lo,
                highHz=hi,
                targetDb=round(tb.energyDb, 2),
                referenceDb=round(rb.energyDb, 2),
                gapDb=gap,
                severity=severity,
                flagged=False,
                note=note,
            )
        )
    # Flag the largest meaningful deviations (>=2 dB), up to three bands.
    flag_order = sorted(
        (g for g in gaps if abs(g.gapDb) >= 2.0), key=lambda g: -abs(g.gapDb)
    )
    for g in flag_order[:3]:
        g.flagged = True

    centroid_gap = round(t.spectral.spectralCentroidHz - r.spectral.spectralCentroidHz, 1)
    tilt_gap = round(t.spectral.tiltDbPerOct - r.spectral.tiltDbPerOct, 2)

    flagged = [g for g in gaps if g.flagged]
    if not flagged:
        summary = "Tonal balance closely tracks the reference across every band."
    else:
        worst = max(flagged, key=lambda g: abs(g.gapDb))
        rng = (
            f"{worst.lowHz:.0f}–{worst.highHz:.0f} Hz"
            if worst.highHz < 1000
            else f"{worst.lowHz/1000:.1f}–{worst.highHz/1000:.1f} kHz"
        )
        summary = (
            f"Biggest tonal gap: {worst.gapDb:+.1f} dB at {worst.label} ({rng}). "
            f"{len(flagged)} band(s) deviate meaningfully from the reference."
        )

    return SpectralComparison(
        bands=gaps,
        targetCurve=t.spectral.spectrum,
        referenceCurve=r.spectral.spectrum,
        centroidGapHz=centroid_gap,
        tiltGap=tilt_gap,
        summary=summary,
    )


# -------------------------------------------------------- dynamics detail --- #


def _dynamics_comparison(t: AnalysisReport, r: AnalysisReport) -> DynamicsComparison:
    """Deeper dynamics rows (LRA/PLR/PSR/crest/DR + transient) + ST overlays."""
    tl, rl = t.loudness, r.loudness
    rows: list[ComparisonRow] = []
    rows.append(
        _row(
            id="integratedLufs",
            label="Integrated loudness",
            target=tl.integratedLufs,
            reference=rl.integratedLufs,
            unit="LUFS",
            higher_word="louder",
            lower_word="quieter",
            close_tol=1.0,
            warn_tol=3.0,
            guidance="Match level fairly before judging tone (ease/raise the limiter).",
        )
    )
    rows.append(
        _row(
            id="loudnessRangeLu",
            label="Macro-dynamics (LRA)",
            target=tl.loudnessRangeLu,
            reference=rl.loudnessRangeLu,
            unit="LU",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=4.0,
            guidance="LRA is the whole-arrangement swing — add/cut section contrast to match.",
        )
    )
    rows.append(
        _row(
            id="plrDb",
            label="PLR (peak / loudness)",
            target=tl.plrDb,
            reference=rl.plrDb,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance="PLR is total headroom over the integrated level (overall density).",
        )
    )
    rows.append(
        _row(
            id="psrDb",
            label="Micro-dynamics (PSR)",
            target=tl.psrDb,
            reference=rl.psrDb,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance="PSR is short-term peak punch — lower means peaks are more squashed.",
        )
    )
    rows.append(
        _row(
            id="crestFactorDb",
            label="Crest factor",
            target=tl.crestFactorDb,
            reference=rl.crestFactorDb,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance="Crest is peak-to-RMS transient headroom across the track.",
        )
    )
    rows.append(
        _row(
            id="dynamicRangeDr",
            label="Dynamic range (DR)",
            target=tl.dynamicRangeDr,
            reference=rl.dynamicRangeDr,
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=1.5,
            warn_tol=3.0,
            guidance="TT-style DR over the loudest sections — denser masters read lower.",
        )
    )
    rows.append(
        _row(
            id="truePeakDbtp",
            label="True peak",
            target=tl.truePeakDbtp,
            reference=rl.truePeakDbtp,
            unit="dBTP",
            higher_word="hotter",
            lower_word="softer",
            close_tol=0.5,
            warn_tol=1.5,
            digits=2,
            guidance="Keep the ceiling near -1 dBTP for streaming codecs.",
        )
    )

    # Transient / punch comparison when BOTH fast reports carry it (additive).
    if t.transient is not None and r.transient is not None:
        tt, rt = t.transient, r.transient
        rows.append(
            _row(
                id="transientPunch",
                label="Transient punch",
                target=tt.punch,
                reference=rt.punch,
                unit="",
                higher_word="punchier",
                lower_word="flatter",
                close_tol=0.08,
                warn_tol=0.2,
                digits=2,
                guidance="0..1 blend of onset crest + attack sharpness (drum impact).",
            )
        )
        rows.append(
            _row(
                id="attackMs",
                label="Mean attack time",
                target=tt.attackMs,
                reference=rt.attackMs,
                unit="ms",
                higher_word="softer",
                lower_word="punchier",
                close_tol=4.0,
                warn_tol=12.0,
                digits=1,
                guidance="Longer attacks read softer; shorter attacks read snappier.",
            )
        )
        rows.append(
            _row(
                id="transientDensity",
                label="Transient density",
                target=tt.transientDensity,
                reference=rt.transientDensity,
                unit="/s",
                higher_word="punchier",
                lower_word="flatter",
                close_tol=0.5,
                warn_tol=1.5,
                digits=2,
                guidance="Onsets per second — rhythmic activity / busyness.",
            )
        )

    off = [r_ for r_ in rows if r_.severity != "good"]
    if not off:
        summary = "Loudness and dynamics track the reference closely end to end."
    else:
        worst = max(off, key=lambda x: 0 if x.severity == "warn" else 1)
        summary = (
            f"{len(off)} of {len(rows)} dynamics metrics differ; biggest: "
            f"{worst.label} ({worst.deltaText})."
        )

    return DynamicsComparison(
        rows=rows,
        targetShortTerm=tl.shortTermCurve,
        referenceShortTerm=rl.shortTermCurve,
        summary=summary,
    )


# ----------------------------------------------------- arrangement detail --- #


def _normalize_curve(series: TimeSeries, duration: float) -> TimeSeries:
    """Re-base a (time, value) curve's x-axis onto 0..1 fraction of the track."""
    span = duration if duration and duration > 0 else (series.times[-1] if series.times else 1.0)
    span = span or 1.0
    return TimeSeries(
        times=[round(_clamp(x / span, 0.0, 1.0), 5) for x in series.times],
        values=list(series.values),
    )


def _arrangement_comparison(
    t: AnalysisReport, r: AnalysisReport
) -> ArrangementComparison:
    """Form / section / transition diff + time-normalized energy-curve overlay."""
    ts, rs = t.structure, r.structure

    def _labels(struct) -> list[str]:
        out: list[str] = []
        for s in struct.sections:
            label = s.label
            if label == "groove" and s.grooveVariant:
                label = f"groove {s.grooveVariant}"
            out.append(label)
        return out

    def _energy_swing(struct) -> float:
        energies = [s.energyDb for s in struct.sections]
        return (max(energies) - min(energies)) if energies else 0.0

    rows: list[ComparisonRow] = []
    rows.append(
        _row(
            id="sectionCount",
            label="Section count",
            target=float(len(ts.sections)),
            reference=float(len(rs.sections)),
            unit="",
            higher_word="info",
            lower_word="info",
            close_tol=1.0,
            warn_tol=3.0,
            digits=0,
            kind="inferred",
            guidance="More/fewer distinct arrangement sections than the reference.",
        )
    )
    rows.append(
        _row(
            id="dropCount",
            label="Drops",
            target=float(len(ts.drops)),
            reference=float(len(rs.drops)),
            unit="",
            higher_word="info",
            lower_word="info",
            close_tol=0.5,
            warn_tol=2.0,
            digits=0,
            kind="inferred",
            guidance="Detected drop moments — arrangement energy resets.",
        )
    )
    t_trans = len(ts.transitions) if ts.transitions else (len(ts.drops) + len(ts.builds))
    r_trans = len(rs.transitions) if rs.transitions else (len(rs.drops) + len(rs.builds))
    rows.append(
        _row(
            id="transitionCount",
            label="Transition moments",
            target=float(t_trans),
            reference=float(r_trans),
            unit="",
            higher_word="info",
            lower_word="info",
            close_tol=1.0,
            warn_tol=3.0,
            digits=0,
            kind="inferred",
            guidance="Drops + builds/lifts at section boundaries.",
        )
    )
    rows.append(
        _row(
            id="energySwing",
            label="Section energy swing",
            target=round(_energy_swing(ts), 2),
            reference=round(_energy_swing(rs), 2),
            unit="dB",
            higher_word="punchier",
            lower_word="flatter",
            close_tol=2.0,
            warn_tol=5.0,
            digits=1,
            kind="inferred",
            guidance="Loudest-to-quietest section gap — structural contrast.",
        )
    )

    off = [r_ for r_ in rows if r_.severity != "good"]
    if not off:
        summary = "Arrangement shape and contrast are close to the reference."
    else:
        worst = max(off, key=lambda x: 0 if x.severity == "warn" else 1)
        summary = f"Arrangement differs most in {worst.label.lower()} ({worst.deltaText})."

    return ArrangementComparison(
        targetForm=ts.form,
        referenceForm=rs.form,
        targetSectionLabels=_labels(ts),
        referenceSectionLabels=_labels(rs),
        rows=rows,
        targetEnergyCurve=_normalize_curve(ts.energyCurve, ts.durationSec),
        referenceEnergyCurve=_normalize_curve(rs.energyCurve, rs.durationSec),
        summary=summary,
    )


# ------------------------------------------------ timbre / embedding (deep) --- #


def _cosine(a: list[float], b: list[float]) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return None
    return dot / (na * nb)


def _confident_leanings(embeddings) -> set[str]:
    """Descriptor poles the track confidently leans toward (skips 'borderline')."""
    out: set[str] = set()
    for d in embeddings.descriptors:
        if d.leaning.startswith("borderline"):
            continue
        out.add(d.leaning)
    return out


def _genre_label(embeddings) -> str | None:
    if embeddings.genre.ranked:
        return embeddings.genre.ranked[0].prompt
    return embeddings.genre.suggestedTargetId or None


def _timbre_comparison(
    t_deep: DeepAnalysisReport | None, r_deep: DeepAnalysisReport | None
) -> TimbreComparison:
    """CLAP timbre similarity — only when BOTH deep results carry embeddings."""
    t_emb = t_deep.embeddings if t_deep else None
    r_emb = r_deep.embeddings if r_deep else None
    if t_emb is None or r_emb is None or not t_emb.embedding or not r_emb.embedding:
        return TimbreComparison(
            available=False,
            note=(
                "CLAP timbre similarity needs a cached deep analysis (with "
                "embeddings) for BOTH tracks. Run deep analysis on each to unlock it."
            ),
            summary="Timbre/embedding comparison unavailable.",
        )

    sim = _cosine(t_emb.embedding, r_emb.embedding)
    t_words = _confident_leanings(t_emb)
    r_words = _confident_leanings(r_emb)
    shared = sorted(t_words & r_words)
    target_only = sorted(t_words - r_words)
    reference_only = sorted(r_words - t_words)

    t_genre = _genre_label(t_emb)
    r_genre = _genre_label(r_emb)
    aligned = (
        t_emb.genre.suggestedTargetId == r_emb.genre.suggestedTargetId
        and bool(t_emb.genre.suggestedTargetId)
    )

    if sim is None:
        summary = "Could not compute timbre similarity from the embeddings."
        sim_pct = None
        dist = None
    else:
        sim_pct = round(sim, 4)
        dist = round(1.0 - sim, 4)
        closeness = (
            "very similar"
            if sim >= 0.85
            else "broadly similar"
            if sim >= 0.6
            else "noticeably different"
            if sim >= 0.35
            else "quite different"
        )
        genre_bit = (
            "same suggested genre family"
            if aligned
            else "different suggested genre families"
        )
        summary = (
            f"Learned-timbre similarity {sim:.2f} (cosine) — {closeness}; {genre_bit}."
        )

    return TimbreComparison(
        available=True,
        cosineSimilarity=sim_pct,
        cosineDistance=dist,
        sharedDescriptors=shared,
        targetOnlyDescriptors=target_only,
        referenceOnlyDescriptors=reference_only,
        targetGenre=t_genre,
        referenceGenre=r_genre,
        genreAligned=aligned,
        note="CLAP is INFERRED learned perception — a character read, not a measurement.",
        summary=summary,
    )


# ------------------------------------------------------ stem-level (deep) --- #


def _stem_comparison(
    t_deep: DeepAnalysisReport | None, r_deep: DeepAnalysisReport | None
) -> StemComparison:
    """Per-stem balance / spectra / mud diff — only when BOTH deep runs exist."""
    if t_deep is None and r_deep is None:
        note = (
            "Run deep analysis on BOTH your track and the reference to unlock the "
            "stem-by-stem comparison (energy balance, per-stem spectra, mud)."
        )
    elif t_deep is None:
        note = (
            "Your track has no cached deep analysis yet. Run deep analysis on it "
            "(the reference already has one) to unlock the stem comparison."
        )
    elif r_deep is None:
        note = (
            "The reference has no cached deep analysis yet. Run deep analysis on it "
            "to unlock the stem-by-stem comparison."
        )
    else:
        note = ""

    if t_deep is None or r_deep is None:
        return StemComparison(
            available=False, note=note, summary="Stem-level comparison unavailable."
        )

    r_stems = {s.name: s for s in r_deep.stems.stems}
    rows: list[StemCompareRow] = []
    for ts_ in t_deep.stems.stems:
        rs_ = r_stems.get(ts_.name)
        if rs_ is None:
            continue
        r_bands = {b.id: b for b in rs_.bands}
        band_gaps: list[StemBandGap] = []
        for tb in ts_.bands:
            rb = r_bands.get(tb.id)
            if rb is None:
                continue
            band_gaps.append(
                StemBandGap(
                    id=tb.id,
                    label=tb.label,
                    targetSharePct=round(tb.sharePct, 1),
                    referenceSharePct=round(rb.sharePct, 1),
                    gapPct=round(tb.sharePct - rb.sharePct, 1),
                )
            )
        share_gap = round(ts_.energySharePct - rs_.energySharePct, 1)
        label = _stem_label(ts_.name)
        if abs(share_gap) <= 3.0:
            note_row = f"{label} carries a similar share of the mix ({share_gap:+.1f}%)."
        else:
            direction = "more" if share_gap > 0 else "less"
            note_row = (
                f"{label} takes {abs(share_gap):.1f}% {direction} of your mix's energy "
                f"than in the reference."
            )
        rows.append(
            StemCompareRow(
                name=ts_.name,
                targetEnergySharePct=round(ts_.energySharePct, 1),
                referenceEnergySharePct=round(rs_.energySharePct, 1),
                shareGapPct=share_gap,
                targetCentroidHz=round(ts_.centroidHz, 1),
                referenceCentroidHz=round(rs_.centroidHz, 1),
                bands=band_gaps,
                note=note_row,
            )
        )

    t_mud = t_deep.stems.mud.stem if t_deep.stems.mud else None
    r_mud = r_deep.stems.mud.stem if r_deep.stems.mud else None
    t_mud_label = _stem_label(t_mud) if t_mud else None
    r_mud_label = _stem_label(r_mud) if r_mud else None
    if t_mud_label and r_mud_label and t_mud != r_mud:
        mud_note = (
            f"Your low-mid (250–500 Hz) energy is led by {t_mud_label}, but in the "
            f"reference it's {r_mud_label} — different mud sources to manage."
        )
    elif t_mud_label and r_mud_label:
        mud_note = f"Both tracks' low-mids are led by {t_mud_label}."
    else:
        mud_note = "Low-mid energy could not be localized to a single stem on both tracks."

    if rows:
        worst = max(rows, key=lambda x: abs(x.shareGapPct))
        summary = (
            f"{len(rows)} stems compared; biggest balance gap is "
            f"{_stem_label(worst.name)} ({worst.shareGapPct:+.1f}% of mix energy)."
        )
    else:
        summary = "No overlapping stems to compare."

    return StemComparison(
        available=True,
        stems=rows,
        targetMud=t_mud_label,
        referenceMud=r_mud_label,
        mudNote=mud_note,
        note="",
        summary=summary,
    )


# --------------------------------------------------------------- action plan --- #


def _action_plan(
    dynamics: DynamicsComparison,
    spectral: SpectralComparison,
    arrangement: ArrangementComparison,
    stereo_rows: list[ComparisonRow],
    stems: StemComparison,
) -> list[ActionItem]:
    """Rank the biggest measured gaps into prioritized, technique-suggestive steps.

    Hallucination-safe: every item is derived strictly from a measured/inferred
    diff already computed above; no item is invented.
    """
    # (rank, metric, detail, gapText, severity)
    candidates: list[tuple[float, str, str, str | None, Verdict]] = []

    def _rank(sev: Verdict, mag: float) -> float:
        base = 100.0 if sev == "bad" else (10.0 if sev == "warn" else 0.0)
        return base + min(mag, 9.0)

    def _from_rows(rows: list[ComparisonRow]) -> None:
        for row in rows:
            if row.severity not in ("warn", "bad") or row.delta is None:
                continue
            rank = _rank(row.severity, abs(row.delta))
            candidates.append((rank, row.label, row.guidance, row.deltaText, row.severity))

    _from_rows(dynamics.rows)
    _from_rows(arrangement.rows)
    _from_rows(stereo_rows)
    for g in spectral.bands:
        if g.flagged and g.severity in ("warn", "bad"):
            rank = _rank(g.severity, abs(g.gapDb))
            candidates.append((rank, g.label, g.note, f"{g.gapDb:+.1f} dB", g.severity))
    if stems.available:
        for s in stems.stems:
            if abs(s.shareGapPct) <= 6.0:
                continue
            sev: Verdict = "warn" if abs(s.shareGapPct) <= 12.0 else "bad"
            rank = _rank(sev, abs(s.shareGapPct))
            metric = f"{_stem_label(s.name)} balance"
            candidates.append((rank, metric, s.note, f"{s.shareGapPct:+.1f}%", sev))

    candidates.sort(key=lambda c: -c[0])
    items: list[ActionItem] = []
    for i, (_rank_val, metric, detail, gap_text, sev) in enumerate(candidates[:6]):
        items.append(
            ActionItem(
                id=f"action_{i + 1}",
                priority=i + 1,
                title=f"Address {metric.lower()}",
                detail=detail,
                metric=metric,
                gapText=gap_text,
                severity=sev,
            )
        )
    return items


# --------------------------------------------------------- scoring / prose --- #


def _section_summary(rows: list[ComparisonRow]) -> str:
    off = [row for row in rows if row.severity != "good"]
    if not off:
        return "Closely matches the reference."
    worst = max(off, key=lambda x: 0 if x.severity == "warn" else 1)
    return f"{len(off)} of {len(rows)} metrics differ; biggest: {worst.label} ({worst.verdict})."


_SEVERITY_PENALTY = {"good": 0.0, "info": 0.0, "warn": 4.0, "bad": 10.0}


def _match_score(sections: list[ComparisonSection]) -> float:
    penalty = 0.0
    for section in sections:
        for row in section.rows:
            penalty += _SEVERITY_PENALTY.get(row.severity, 0.0)
    return round(max(0.0, min(100.0, 100.0 - penalty)), 1)


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 65:
        return "C"
    if score >= 50:
        return "D"
    return "E"


def _rank_key(row: ComparisonRow) -> float:
    """Bigger = more important difference (severity first, then magnitude)."""
    base = 100.0 if row.severity == "bad" else (10.0 if row.severity == "warn" else 0.0)
    mag = abs(row.delta) if row.delta is not None else 0.0
    return base + min(mag, 9.0)


def _highlights(sections: list[ComparisonSection]) -> list[ComparisonRow]:
    candidates = [
        row
        for section in sections
        for row in section.rows
        if row.severity in ("warn", "bad")
    ]
    candidates.sort(key=_rank_key, reverse=True)
    return candidates[:3]


def _deterministic_summary(
    t_name: str,
    r_name: str,
    score: float,
    grade: str,
    highlights: list[ComparisonRow],
) -> str:
    parts = [
        f"Compared to {r_name}, your mix '{t_name}' scores {score:g}/100 ({grade}) "
        f"for overall closeness."
    ]
    if not highlights:
        parts.append(
            "Every measured dimension lands within tolerance of the reference — "
            "it is a very close match."
        )
    else:
        diffs = "; ".join(
            f"{h.label.lower()} {h.deltaText or h.verdict}".strip() for h in highlights
        )
        parts.append(f"The biggest differences are: {diffs}.")
        parts.append(highlights[0].guidance)
    return " ".join(parts)


_SYSTEM_PROMPT = (
    "You are an expert mix and mastering engineer assistant for melodic/electro/IDM "
    "dance music. You will receive a VERIFIED JSON diff between a producer's mix "
    "(the target) and a commercial reference track, plus a factual draft summary. "
    "Rewrite it into a natural, confident, plain-English comparison of 3-5 sentences "
    "addressed to the producer, focused on the most important differences and how to "
    "close the gap (loudness, dynamics/punch, tonal balance, stereo, key). Hard rules: "
    "use ONLY facts present in the JSON; never invent, round differently, or alter any "
    "number or value; do not add claims you cannot support from the JSON. No markdown, "
    "no lists, no preamble - just the paragraph."
)


def _facts(report: ComparisonReport) -> dict:
    return {
        "target_name": report.targetName,
        "reference_name": report.referenceName,
        "match_score": report.matchScore,
        "match_grade": report.matchGrade,
        "biggest_differences": [
            {
                "metric": h.label,
                "target": h.targetValue,
                "reference": h.referenceValue,
                "delta": h.deltaText,
                "verdict": h.verdict,
                "guidance": h.guidance,
            }
            for h in report.highlights
        ],
        "sections": [
            {
                "section": s.label,
                "rows": [
                    {
                        "metric": row.label,
                        "target": row.targetValue,
                        "reference": row.referenceValue,
                        "delta": row.deltaText,
                        "verdict": row.verdict,
                    }
                    for row in s.rows
                ],
            }
            for s in report.sections
        ],
    }


def _call_llm(cfg: LLMConfig, facts: dict, draft: str) -> str:
    payload = {
        "model": cfg.model,
        "temperature": 0.4,
        "max_tokens": 320,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "VERIFIED DIFF (JSON):\n"
                    + json.dumps(facts, indent=2)
                    + "\n\nFACTUAL DRAFT:\n"
                    + draft
                    + "\n\nRewrite the draft following the rules."
                ),
            },
        ],
    }
    resp = requests.post(
        f"{cfg.base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=cfg.timeout_sec,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("empty LLM response")
    return text


def compare_reports(
    target: AnalysisReport,
    reference: AnalysisReport,
    *,
    cfg: LLMConfig | None = None,
    target_deep: DeepAnalysisReport | None = None,
    reference_deep: DeepAnalysisReport | None = None,
) -> ComparisonReport:
    """Diff a target mix against a reference track across mixing dimensions.

    Deterministic and faithful: every number comes straight from the two reports.
    An optional LLM pass only rephrases the summary (never invents numbers); with
    no API key / on any error the deterministic summary is used as the narrative.

    ``target_deep`` / ``reference_deep`` are best-effort cached deep results: when
    BOTH are present the timbre (CLAP) and stem-level comparisons are populated;
    when either is missing those sections degrade gracefully with a note. They
    are NEVER computed inline here (no Demucs / CLAP run on the request path) —
    the caller passes whatever is already cached.
    """
    stereo_rows = _stereo_rows(target, reference)
    sections = [
        ComparisonSection(
            id="loudness",
            label="Loudness & Dynamics",
            summary="",
            rows=_loudness_rows(target, reference),
        ),
        ComparisonSection(
            id="spectrum",
            label="Spectral Balance",
            summary="",
            rows=_spectrum_rows(target, reference),
        ),
        ComparisonSection(
            id="stereo",
            label="Stereo Image",
            summary="",
            rows=stereo_rows,
        ),
        ComparisonSection(
            id="musical",
            label="Musical",
            summary="",
            rows=_musical_rows(target, reference),
        ),
    ]
    for section in sections:
        section.summary = _section_summary(section.rows)

    score = _match_score(sections)
    grade = _grade(score)
    highlights = _highlights(sections)
    t_name = target.info.filename
    r_name = reference.info.filename
    summary = _deterministic_summary(t_name, r_name, score, grade, highlights)

    # In-depth, derived comparison surfaces (all additive; no version bump).
    spectral_cmp = _spectral_comparison(target, reference)
    dynamics_cmp = _dynamics_comparison(target, reference)
    arrangement_cmp = _arrangement_comparison(target, reference)
    timbre_cmp = _timbre_comparison(target_deep, reference_deep)
    stem_cmp = _stem_comparison(target_deep, reference_deep)
    gap_dashboard = _gap_bars(sections)
    action_plan = _action_plan(
        dynamics_cmp, spectral_cmp, arrangement_cmp, stereo_rows, stem_cmp
    )

    report = ComparisonReport(
        targetName=t_name,
        referenceName=r_name,
        sections=sections,
        highlights=highlights,
        matchScore=score,
        matchGrade=grade,
        summary=summary,
        narrative=summary,
        gapDashboard=gap_dashboard,
        spectral=spectral_cmp,
        dynamics=dynamics_cmp,
        arrangement=arrangement_cmp,
        timbre=timbre_cmp,
        stems=stem_cmp,
        actionPlan=action_plan,
    )

    cfg = cfg or load_llm_config()
    if cfg.usable:
        try:
            report.narrative = _call_llm(cfg, _facts(report), summary)
        except Exception:
            report.narrative = summary

    return report
