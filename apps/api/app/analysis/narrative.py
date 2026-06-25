"""Plain-English summary of the whole analysis.

Two layers:
1. `build_facts` + `deterministic_narrative` turn the verified measurements into a
   structured facts dict and a faithful draft paragraph (no fabrication).
2. `generate_narrative` optionally asks an LLM to rephrase the draft into more
   natural prose, under strict guardrails (rewrite only, never invent numbers).
   With no API key / on any error it returns the deterministic draft.
"""

from __future__ import annotations

import json
import logging

import requests

from ..config import LLMConfig, load_llm_config
from ..schema import (
    AudioInfo,
    LoudnessReport,
    MusicalReport,
    QualityReport,
    SpectralReport,
    StereoReport,
    StructureReport,
)

logger = logging.getLogger("wav_analyzer.narrative")


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def _loudness_phrase(integrated: float) -> str:
    if integrated > -8:
        return "very loud, hot for streaming which will turn it down"
    if integrated >= -11:
        return "loud and club-ready"
    if integrated >= -16:
        return "in a typical range for modern masters"
    return "on the quiet side versus commercial masters"


def _punch_word(crest: float, psr: float, dr: float) -> str:
    """Qualitative micro-dynamics / transient-punch descriptor."""
    score = max(psr, crest - 2.0, dr - 2.0)  # rough punch proxy in dB
    if score >= 11:
        return "wide open and uncompressed"
    if score >= 8:
        return "punchy and lively"
    if score >= 5:
        return "moderately compressed"
    return "heavily limited and squashed"


def _macro_word(lra: float, contrast_db: float) -> str:
    """Qualitative macro-dynamics / arrangement-contrast descriptor."""
    swing = max(lra, contrast_db)
    if swing >= 9:
        return "wide, with plenty of light and shade across the arrangement"
    if swing >= 5:
        return "moderate, with some section-to-section contrast"
    return "very flat — a near-constant wall of energy with little light and shade"


def _section_contrast_db(structure: StructureReport) -> float:
    """Loudness swing (dB) between the busiest and calmest musical sections.

    Excludes intro/outro so a long fade-out doesn't masquerade as dynamics.
    """
    body = [
        s for s in structure.sections if s.label not in ("intro", "outro")
    ] or list(structure.sections)
    if len(body) < 2:
        return 0.0
    energies = [s.energyDb for s in body]
    return float(max(energies) - min(energies))


def build_facts(
    info: AudioInfo,
    loudness: LoudnessReport,
    spectral: SpectralReport,
    stereo: StereoReport,
    musical: MusicalReport,
    structure: StructureReport,
    quality: QualityReport,
) -> dict:
    """Collect the verified numbers the narrative is allowed to talk about."""
    contrast = _section_contrast_db(structure)
    section_energies = [
        {
            "label": s.label,
            "start": round(s.startSec, 1),
            "end": round(s.endSec, 1),
            "energy_db": round(s.energyDb, 1),
            "harmonic_ratio": round(s.features.harmonicRatio, 2),
        }
        for s in structure.sections
    ]
    return {
        "filename": info.filename,
        "duration": _fmt_duration(info.durationSec),
        "sample_rate_hz": info.sampleRate,
        "channels": info.channels,
        "bpm": round(musical.bpm, 1),
        "key": musical.keyNotation,
        "camelot": musical.camelot,
        "tempo_stability_pct": round(musical.tempoStability * 100),
        "integrated_lufs": loudness.integratedLufs,
        "loudness_descriptor": _loudness_phrase(loudness.integratedLufs),
        "true_peak_dbtp": loudness.truePeakDbtp,
        "sample_peak_dbfs": loudness.samplePeakDbfs,
        # --- dynamics: micro (punch) vs macro (arrangement contrast) ---
        "crest_factor_db": loudness.crestFactorDb,
        "psr_db": loudness.psrDb,
        "plr_db": loudness.plrDb,
        "dynamic_range_dr": loudness.dynamicRangeDr,
        "loudness_range_lu": loudness.loudnessRangeLu,
        "section_loudness_swing_db": round(contrast, 1),
        "micro_dynamics": _punch_word(
            loudness.crestFactorDb, loudness.psrDb, loudness.dynamicRangeDr
        ),
        "macro_dynamics": _macro_word(loudness.loudnessRangeLu, contrast),
        "clipping_samples": loudness.clippingSampleCount,
        "tonal_descriptors": spectral.tonalDescriptors,
        "spectral_tilt_db_per_oct": spectral.tiltDbPerOct,
        "spectral_centroid_hz": spectral.spectralCentroidHz,
        "target_deviation_db": spectral.targetDeviationDb,
        "stereo_correlation": stereo.correlation,
        "stereo_width_index": stereo.widthIndex,
        "bass_mono_safe": stereo.bassMonoSafe,
        "arrangement_form": structure.form,
        "section_count": len(structure.sections),
        "sections": section_energies,
        "drops_detected": len(structure.drops),
        "quality_score": quality.overallScore,
        "quality_grade": quality.grade,
        "top_recommendations": quality.recommendations[:3],
    }


def deterministic_narrative(facts: dict, *, is_reference: bool = False) -> str:
    """A faithful, template-built paragraph used as draft and as fallback.

    Deliberately leads with the qualitative *character* of the track (groove,
    dynamics, tone, space) before listing fixes, so the summary reads like an
    engineer describing the record rather than a checklist of faults.

    When ``is_reference`` is set the track is a trusted gold standard: the
    improvement-suggestion sentences (clipping warning + "biggest
    opportunities") are omitted and replaced with a closing line framing the
    mix as a reference to emulate rather than something to fix. The character /
    strengths description above is unchanged, so the read stays faithful and
    deterministic.
    """
    parts: list[str] = []

    chan = "stereo" if facts["channels"] >= 2 else "mono"
    parts.append(
        f"{facts['filename']} is a {facts['duration']} {chan} track at "
        f"{facts['bpm']:g} BPM in {facts['key']} (Camelot {facts['camelot']}), "
        f"riding a {facts['tempo_stability_pct']}%-steady beat grid."
    )

    # --- Loudness positioning -------------------------------------------------
    parts.append(
        f"It sits at {facts['integrated_lufs']:g} LUFS integrated "
        f"({facts['loudness_descriptor']}), with a {facts['true_peak_dbtp']:g} dBTP "
        f"true peak."
    )

    # --- Dynamics: the heart of the qualitative read --------------------------
    # Micro-dynamics (transient punch) and macro-dynamics (arrangement contrast)
    # often tell opposite stories, which is exactly what we want to surface.
    parts.append(
        f"Dynamically the transients are {facts['micro_dynamics']} "
        f"(crest {facts['crest_factor_db']:g} dB, PSR {facts['psr_db']:g} dB, "
        f"DR {facts['dynamic_range_dr']:g} dB) — that's how punchy the kicks and "
        f"snares feel moment to moment."
    )
    parts.append(
        f"Across the arrangement the macro-dynamics are {facts['macro_dynamics']} "
        f"(LRA {facts['loudness_range_lu']:g} LU, with only "
        f"{facts['section_loudness_swing_db']:g} dB of energy swing between its "
        f"busiest and calmest sections)."
    )

    # --- Tone -----------------------------------------------------------------
    descriptors = ", ".join(facts["tonal_descriptors"]) or "balanced"
    parts.append(
        f"Tonally it reads as {descriptors}, tilting "
        f"{facts['spectral_tilt_db_per_oct']:g} dB/octave "
        f"({facts['target_deviation_db']:g} dB off a typical reference curve)."
    )

    # --- Space ----------------------------------------------------------------
    bass = "mono-safe" if facts["bass_mono_safe"] else "wide/out-of-phase in the low end"
    width = facts["stereo_width_index"]
    width_word = "narrow" if width < 0.25 else ("wide" if width > 0.6 else "moderate")
    parts.append(
        f"The stereo image is {width_word} (width {width:g}, "
        f"{facts['stereo_correlation']:+g} correlation) and {bass}."
    )

    # --- Arrangement ----------------------------------------------------------
    drops = (
        f" with {facts['drops_detected']} drop(s)"
        if facts["drops_detected"]
        else ""
    )
    parts.append(
        f"Its arrangement runs {facts['arrangement_form']} across "
        f"{facts['section_count']} sections{drops}."
    )

    # --- Verdict + fixes ------------------------------------------------------
    if is_reference:
        # Gold standard: describe its standing instead of listing fixes. We
        # deliberately omit the overall score/grade sentence, the clipping
        # warning and the "biggest opportunities" so a reference reads purely as a
        # description of its character to emulate — never a grade or a fix list.
        parts.append(
            "As a trusted reference it's treated as a gold standard for its "
            "character above rather than a mix to correct."
        )
        return " ".join(parts)

    parts.append(
        f"Overall it scores {facts['quality_score']:g}/100 ({facts['quality_grade']})."
    )
    if facts["clipping_samples"]:
        parts.append(
            f"Watch the {facts['clipping_samples']} clipped samples — there is "
            f"digital overshoot to tame."
        )
    if facts["top_recommendations"]:
        parts.append("Biggest opportunities: " + " ".join(facts["top_recommendations"]))

    return " ".join(parts)


_SYSTEM_PROMPT = (
    "You are an expert mix and mastering engineer assistant for melodic/electro/IDM "
    "dance music. You will receive VERIFIED measurements of one track as JSON, plus a "
    "factual draft summary. Rewrite it into a natural, confident, plain-English summary "
    "of 4-6 sentences for the producer. Make it qualitatively rich, not just a list of "
    "numbers: describe the track's CHARACTER. Give dynamics real attention — distinguish "
    "micro-dynamics / transient punch (crest, PSR, DR: how hard the kicks and snares hit) "
    "from macro-dynamics (LRA and section energy swing: how much the arrangement breathes "
    "with light and shade). Call out genuine strengths as readily as problems. Hard rules: "
    "use ONLY facts present in the JSON; never invent, round differently, or alter any "
    "number, key, or value; do not add claims you cannot support from the JSON. No "
    "markdown, no lists, no preamble - just the paragraph."
)


_REFERENCE_SYSTEM_PROMPT = (
    "You are an expert mix and mastering engineer assistant for melodic/electro/IDM "
    "dance music. You will receive VERIFIED measurements of one track as JSON, plus a "
    "factual draft summary. This track is a TRUSTED REFERENCE / gold standard the "
    "producer wants to emulate, so describe its CHARACTER and STRENGTHS only. Rewrite "
    "the draft into a natural, confident, plain-English summary of 4-6 sentences. Give "
    "dynamics real attention — distinguish micro-dynamics / transient punch (crest, PSR, "
    "DR: how hard the kicks and snares hit) from macro-dynamics (LRA and section energy "
    "swing: how much the arrangement breathes with light and shade). Hard rules: do NOT "
    "suggest fixes, improvements, corrections, or 'opportunities' — this is a reference, "
    "not a mix to repair; use ONLY facts present in the JSON; never invent, round "
    "differently, or alter any number, key, or value; do not add claims you cannot "
    "support from the JSON. No markdown, no lists, no preamble - just the paragraph."
)


def _call_llm(cfg: LLMConfig, facts: dict, draft: str, *, is_reference: bool = False) -> str:
    payload = {
        "model": cfg.model,
        "temperature": 0.4,
        "max_tokens": 320,
        "messages": [
            {
                "role": "system",
                "content": _REFERENCE_SYSTEM_PROMPT if is_reference else _SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "VERIFIED FACTS (JSON):\n"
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


def generate_narrative(
    info: AudioInfo,
    loudness: LoudnessReport,
    spectral: SpectralReport,
    stereo: StereoReport,
    musical: MusicalReport,
    structure: StructureReport,
    quality: QualityReport,
    *,
    cfg: LLMConfig | None = None,
    use_llm: bool = True,
    is_reference: bool = False,
) -> str:
    facts = build_facts(info, loudness, spectral, stereo, musical, structure, quality)
    if is_reference:
        # A reference is described, never graded or fixed: strip the score, grade
        # and recommendation facts so even the (opt-in) LLM rewrite cannot surface
        # a grade or a suggestion. The deterministic reference draft already omits
        # them.
        for key in ("quality_score", "quality_grade", "top_recommendations", "clipping_samples"):
            facts.pop(key, None)
    draft = deterministic_narrative(facts, is_reference=is_reference)

    if not use_llm:
        logger.info("LLM narrative skipped (AI summary toggle off); using draft.")
        return draft

    cfg = cfg or load_llm_config()
    if not cfg.usable:
        if not cfg.enabled:
            logger.info("LLM narrative disabled; using deterministic draft.")
        elif not cfg.api_key:
            logger.info("LLM narrative has no API key; using deterministic draft.")
        return draft

    try:
        return _call_llm(cfg, facts, draft, is_reference=is_reference)
    except requests.HTTPError as exc:
        # Surface the most common, actionable failure (quota/billing, bad key)
        # instead of failing silently, then fall back to the trustworthy draft.
        body = ""
        if exc.response is not None:
            body = exc.response.text[:300]
        logger.warning(
            "LLM narrative request failed (HTTP %s) — falling back to deterministic "
            "draft. Response: %s",
            getattr(exc.response, "status_code", "?"),
            body,
        )
        return draft
    except Exception as exc:  # noqa: BLE001
        # Any other failure (no network, timeout, malformed response) -> draft.
        logger.warning(
            "LLM narrative unavailable (%s: %s) — falling back to deterministic draft.",
            type(exc).__name__,
            exc,
        )
        return draft
