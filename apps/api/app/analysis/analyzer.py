"""Top-level orchestrator: runs every analysis module and assembles the report."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from ..schema import (
    AnalysisReport,
    Assessment,
    AudioInfo,
    SectionTransient,
    SpectrumCurve,
    TransientReport,
)
from .loader import load_audio
from .loudness import analyze_loudness
from .musical import analyze_musical
from .narrative import generate_narrative
from .quality import analyze_quality
from .rhythm import analyze_beats, analyze_transients
from .spectral import analyze_spectral, reeval_spectral_target
from .stereo import analyze_stereo
from .structure import analyze_structure
from .waveform import compute_waveform

# Monotonic stamp of the analysis *code* version. Bump this whenever a change
# to any analysis module would alter a produced report (e.g. the structure
# label merge), so cached reports in the reference library / history are
# detected as stale and recomputed on next read instead of serving old output.
# v3: reference (gold-standard) reports now suppress quality recommendations and
# omit improvement-suggestion sentences from the narrative. Bumping the version
# invalidates existing reference caches (e.g. Pinwheel's) so their stored
# suggestions are dropped on next read via a deterministic, LLM-free recompute.
# v4: shared beat/downbeat/bar grid (rhythm.py) feeds both the musical report
# (bars, downbeat/time-signature confidence) and bar-snapped structure
# boundaries, plus a new transient/punch report (track + per-section). The bump
# invalidates older caches so they recompute with the new fields on next read.
# v6: A/B groove discrimination (structure stamps grooveVariant/grooveConfidence
# on repeated vs distinct grooves), and references are now fully judgment-free
# (quality recommendations + verdicts and the transient verdict neutralised, the
# narrative drops its grade sentence). The bump invalidates older caches so they
# recompute with the new groove fields and the de-judged reference output.
# v7: scoring re-calibration. The safety cap is now GRADED by clip DENSITY (a few
# isolated inter-sample overs no longer slam a long track to F; the danger floor
# is reserved for gross sustained clipping), and the tonal low-mid "mud" score is
# now a PLATEAU so a deeply scooped/hollow low-mid no longer earns a perfect 100.
# The bump invalidates older caches so overall grades + tonal sub-scores recompute.
# v8: OVERNIGHT CORPUS RE-CALIBRATION (n=46 good + 3 anchors). The user's "good" is
# multi-modal (club/storytelling/soft/lofi/peak-techno) and the good masters are
# LOUD, routinely CLIP and go OVER 0 dBTP, while the flawed anchors are quieter +
# cleaner — so loudness / clipping / true-peak overs are no longer graded down
# (the safety cap is inert except for destroyed audio; cleanliness scores only
# DC/rumble). Discrimination moved to the cross-archetype universals that actually
# separated the good from the anchors: TEMPORAL transient PUNCH (judged in the
# loud groove/drop sections, not a misleading whole-track average) and CLARITY
# (controlled low-mid + the learned CLAP clean-vs-muddy flag). Macro-dynamics is
# now a wide floor (it no longer rewards the over-dynamic quiet anchors), the mud
# band is widened (warm/bass-heavy good mixes pass), and the report carries an
# explainable matched ARCHETYPE + rationale. The bump invalidates older caches.
# v9: TEMPORAL tonal pass (additive, informational). The structure pass now stamps
# a per-section spectral fingerprint (band shares + 250-500/500-2000 mud ratio +
# centroid + tilt) from a cheap Welch PSD of each section's audio. This powers the
# flagship tonal-over-time heatmap. A full-corpus sweep showed loud-body mud is
# NOT a usable grade lever for this corpus (loud bodies are uniformly bass-denser,
# so it sinks 6 good tracks to B/B- while the 3 anchors have clean loud bodies and
# don't separate) — so the grade stays on the robust whole-track mud ratio and the
# loud-body read is surfaced as an informational input/detail only (see
# _calibration_log.md §7). Also additive: per-band stereo width/correlation curves
# over time + low-band mono-safety dip flags, and an energy-step (stepDb) on each
# detected transition. The bump invalidates older caches so the new over-time
# fields recompute (LLM-free).
# v10: harshness now grades on the 2-4 kHz vs core-mid RATIO (the raw share edge
# never fired); the STEREO sub-score now reflects an out-of-phase low end
# (bassCorrelation), not only low_end; and a transparent, bounded compound
# multi-axis flaw penalty docks the composite when several axes are simultaneously
# mildly off (see quality.py §6b, _calibration_log.md). The bump invalidates older
# caches so the new grade + explainability fields recompute (LLM-free).
ANALYSIS_VERSION = 10

ProgressFn = Callable[[float, str], None]


def _noop(_progress: float, _stage: str) -> None:
    return None


def analyze_file(
    path: str | Path,
    *,
    display_name: str | None = None,
    waveform_columns: int = 2000,
    progress: ProgressFn | None = None,
    target_curve: SpectrumCurve | dict | None = None,
    use_llm: bool = True,
    is_reference: bool = False,
) -> AnalysisReport:
    """Decode an audio file and produce the full analysis report.

    `display_name` overrides the reported filename (e.g. the original upload name
    rather than a server-side temp file). `progress(fraction, stage)` is called
    between stages for the async job path. `target_curve` optionally overrides the
    built-in synthetic genre target used by the tonal analysis with a corpus
    average (see :func:`app.analysis.spectral.analyze_spectral`); when ``None`` the
    default synthetic behavior is unchanged. `is_reference` marks the track as a
    trusted gold standard so the narrative omits improvement suggestions (the
    reference layer separately suppresses the structured quality recommendations).
    """
    report_progress = progress or _noop
    started = time.perf_counter()

    report_progress(0.02, "Decoding audio")
    audio = load_audio(path)

    info = AudioInfo(
        filename=display_name or audio.filename,
        durationSec=round(audio.duration_sec, 3),
        sampleRate=audio.sample_rate,
        channels=audio.channels,
        bitDepth=audio.bit_depth,
        codec=audio.codec,
    )

    report_progress(0.10, "Rendering waveform")
    waveform = compute_waveform(audio, columns=waveform_columns)

    report_progress(0.25, "Measuring loudness & dynamics")
    loudness = analyze_loudness(audio)

    report_progress(0.45, "Analyzing tonal balance")
    spectral = analyze_spectral(audio, target_curve=target_curve)

    report_progress(0.58, "Analyzing stereo field")
    stereo = analyze_stereo(audio)

    report_progress(0.70, "Detecting tempo & key")
    # One shared beat/downbeat/bar grid drives both the musical report and the
    # bar-snapped structure boundaries (compute beats once, reuse twice).
    grid = analyze_beats(audio.mono.astype("float32"), audio.sample_rate)
    musical = analyze_musical(audio, grid)

    report_progress(0.85, "Mapping arrangement")
    structure = analyze_structure(audio, grid)

    report_progress(0.88, "Measuring transients")
    transient = _build_transient_report(audio, structure, is_reference=is_reference)

    report_progress(0.92, "Scoring quality")
    quality = analyze_quality(
        loudness,
        spectral,
        stereo,
        musical,
        structure,
        target_is_trustworthy=target_curve is not None,
        transient=transient,
        is_reference=is_reference,
    )

    report_progress(0.96, "Writing summary")
    narrative = generate_narrative(
        info,
        loudness,
        spectral,
        stereo,
        musical,
        structure,
        quality,
        use_llm=use_llm,
        is_reference=is_reference,
    )

    summary = _build_summary(loudness, spectral, stereo, musical, quality)

    processing = time.perf_counter() - started
    report_progress(1.0, "Done")

    return AnalysisReport(
        analysisVersion=ANALYSIS_VERSION,
        info=info,
        waveform=waveform,
        loudness=loudness,
        spectral=spectral,
        stereo=stereo,
        structure=structure,
        musical=musical,
        quality=quality,
        transient=transient,
        narrative=narrative,
        summary=summary,
        processingSec=round(processing, 2),
    )


def reeval_report(
    report: AnalysisReport, target_curve: SpectrumCurve | dict | None
) -> AnalysisReport:
    """Re-evaluate an ALREADY-ANALYZED report against a new tonal target — cheap.

    Recomputes ONLY the target-dependent parts of an existing report from its
    STORED measured data — the tonal target overlay + ``targetDeviationDb``
    (:func:`spectral.reeval_spectral_target`) and the quality sub-scores that
    consume them (:func:`quality.analyze_quality`) — without reloading audio or
    re-running any of the (target-independent) loudness / stereo / structure /
    transient passes. Because it calls the SAME scoring function with the SAME
    stored loudness/stereo/musical/structure/transient and the new target, the
    output is identical to what a fresh :func:`analyze_file` against the same
    ``target_curve`` would produce on the fast path — so a recalled track
    evaluated against references N matches a fresh upload against references N.

    ``target_curve`` is the resolved override (``{freqs, db}``) for the selected
    reference-average / genre preset, or ``None`` for the trustworthy built-in
    default; ``target_is_trustworthy`` is set accordingly, exactly as the analyze
    path does. The base grade calibration in :mod:`quality` is NOT changed — the
    target is only an input. Returns a NEW report; ``report`` is not mutated.
    """
    spectral = reeval_spectral_target(report.spectral, target_curve)
    quality = analyze_quality(
        report.loudness,
        spectral,
        report.stereo,
        report.musical,
        report.structure,
        target_is_trustworthy=target_curve is not None,
        transient=report.transient,
        is_reference=False,
    )
    summary = _build_summary(
        report.loudness, spectral, report.stereo, report.musical, quality
    )
    updated = report.model_copy(deep=True)
    updated.spectral = spectral
    updated.quality = quality
    updated.summary = summary
    return updated


def _build_transient_report(audio, structure, *, is_reference: bool = False) -> TransientReport:
    """Track + per-section transient/punch read, and stamp per-section punch
    back onto the structure section features (single source of truth).

    Computed once at native rate via :func:`rhythm.analyze_transients` over the
    structure's section spans, so the per-section punch shown in the structure
    view and the per-section rows here are identical.

    ``is_reference`` neutralises the track-level transient *verdict* to ``"info"``
    (a reference is described, never graded "good"); the measured numbers and the
    descriptor are unchanged.
    """
    spans = [(s.startSec, s.endSec) for s in structure.sections]
    track, per_section = analyze_transients(
        audio.mono.astype("float32"), audio.sample_rate, spans
    )

    by_index = {ps.index: ps for ps in per_section}
    rows: list[SectionTransient] = []
    for s in structure.sections:
        ps = by_index.get(s.index)
        if ps is None:
            continue
        # Stamp punch onto the section's measured feature fingerprint.
        s.features.punch = round(ps.stats.punch, 3)
        rows.append(
            SectionTransient(
                index=s.index,
                startSec=round(ps.start_sec, 3),
                endSec=round(ps.end_sec, 3),
                punch=round(ps.stats.punch, 3),
                crestDb=round(ps.stats.crest_db, 2),
                transientDensity=round(ps.stats.density, 3),
                descriptor=ps.stats.descriptor,
            )
        )

    assessments = [
        Assessment(
            id="transient_punch",
            label="Transient punch",
            value=f"{track.punch * 100:.0f}%",
            numeric=round(track.punch, 3),
            unit="%",
            reference="High = sharp, well-defined drum hits",
            kind="measured",
            confidence=0.8,
            verdict="info" if is_reference else ("good" if track.punch >= 0.55 else "info"),
            detail=(
                f"{track.descriptor.capitalize()}: onset crest "
                f"{track.crest_db:.1f} dB, mean attack {track.attack_ms:.0f} ms, "
                f"{track.density:.1f} transients/s."
            ),
        )
    ]

    return TransientReport(
        punch=round(track.punch, 3),
        crestDb=round(track.crest_db, 2),
        attackMs=round(track.attack_ms, 1),
        transientDensity=round(track.density, 3),
        descriptor=track.descriptor,
        perSection=rows,
        assessments=assessments,
    )


def _build_summary(loudness, spectral, stereo, musical, quality) -> list[Assessment]:
    """Surface the few most important headline assessments."""
    out: list[Assessment] = []
    if quality.assessments:
        out.append(quality.assessments[0])
    # Pull the canonical headline metrics by id when present.
    by_id = {}
    for rep in (loudness, spectral, stereo):
        for a in rep.assessments:
            by_id.setdefault(a.id, a)
    for key in ("integrated_lufs", "true_peak", "bass_mono", "tonal_balance"):
        if key in by_id:
            out.append(by_id[key])
    if musical.assessments:
        out.append(musical.assessments[0])
    return out
