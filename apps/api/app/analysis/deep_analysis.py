"""Opt-in heavy "deep analysis" pass: stems + per-stem mud + story + cohesion + CLAP.

This is the orchestrator that wires the already-built deep modules
(:mod:`stems`, :mod:`stem_analysis`, :mod:`story`, :mod:`cohesion`,
:mod:`embeddings`) into a single, cached :class:`app.schema.DeepAnalysisReport`.

Design (mirrors the fast engine + the history/reference caching patterns):

- It is SLOW (Demucs separation is minutes), so it only ever runs in a
  background job — never on the fast ``/api/analyze`` request path.
- Results are cached to disk keyed by the source-audio content hash (the same
  sha256 history uses as its dedupe key), so a track's deep result is computed
  once and recalled instantly afterwards. Stems already cache by content hash,
  so a recompute (e.g. to add an LLM story) reuses the separated stems.
- The story engine's LLM is OPT-IN and only fires on the first deep run when
  ``use_llm`` is set; a passive re-view (``use_llm=False``) always returns the
  cached result and never incurs a paid call. A cached result with no LLM prose
  is only upgraded when a caller explicitly re-runs with ``use_llm=True``.
- The deterministic numbers are sanitized to be strictly JSON-serializable (no
  NaN/inf) before caching/returning, so the typed contract is always clean.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from ..config import load_llm_config
from ..schema import AudioInfo, DeepAnalysisReport
from .analyzer import analyze_file
from .loader import load_audio
from .quality import analyze_quality

logger = logging.getLogger("wav_analyzer.deep")

# Monotonic stamp of the deep-analysis *code* version. Bump whenever a change to
# any deep module would alter a produced report, so cached deep results are
# detected as stale and recomputed on next request (mirrors ANALYSIS_VERSION).
# v3: stems display the "vocals" stem as "Lead / Melody" (story + mud/masking +
# deep quality recs), the story stamps A/B groove variants, and a reference's
# deep pass is fully judgment-free (refined quality recs + verdicts suppressed).
# v4: deep re-calibration. Cohesion's inter-band coupling is now a PLATEAU read as
# descriptive "consistency, not quality" (an over-glued wall-of-sound mix no
# longer out-ranks a dynamic master); the CLAP contrastive descriptors are a
# sign-only coarse flag gated by confidence ("borderline" on weak margins); and
# the story merge keeps timbrally-distinct parts apart (cluster/centroid/width
# guard) so a real groove/section/groove survives. Plus the v7 fast-pass cap +
# mud-plateau recompute. The bump invalidates older deep caches.
# v5: OVERNIGHT CORPUS RE-CALIBRATION (see ANALYSIS_VERSION v8). The refined deep
# quality now consumes the deep-only discriminators that separated the user's good
# corpus from the flawed anchors: the CLAP clean-vs-muddy CLARITY flag and genre
# ARCHETYPE, the precise per-stem mud localization, and the TEMPORAL transient
# punch read (loud-section punch). Loudness / clipping / true-peak overs are no
# longer graded down; macro-dynamics is a wide floor; the report carries a matched
# archetype + data-grounded rationale. The bump invalidates older deep caches.
# v6: TEMPORAL tonal pass (see ANALYSIS_VERSION v9) — the per-section spectral
# fingerprint + loud-body mud read are surfaced as informational signals (powering
# the tonal-over-time heatmap), NOT grade levers; the deep quality keeps grading
# low-mid mud on the robust whole-track ratio + precise per-stem localization (a
# corpus sweep showed loud-body mud over-penalizes good bass-dense tracks without
# separating the anchors — see _calibration_log.md §7). Plus a DETERMINISTIC CLAP
# embedding: ``embed_audio`` now embeds fixed, dense, non-overlapping 10 s windows
# (no random feature-fusion sampling) and mean-pools them, so the clean<->muddy
# clarity margin + genre label are reproducible run-to-run (the documented "CLAP
# clarity caveat" is fixed upstream). The bump invalidates older deep caches.
# v7: ratio-based harshness, bass-phase in the stereo sub-score, and the compound
# multi-axis flaw penalty (see analyzer.py ANALYSIS_VERSION v10 + quality.py §6b)
# all affect the deep-refined grade too, so the deep cache must recompute.
DEEP_ANALYSIS_VERSION = 7

ProgressFn = Callable[[float, str], None]


def _noop(_progress: float, _stage: str) -> None:
    return None


# --------------------------------------------------------------------------- #
# Content-hash cache (shared dedupe key with history: sha256 of audio bytes)   #
# --------------------------------------------------------------------------- #
def _cache_root() -> Path:
    env = os.environ.get("WAV_ANALYZER_DEEP_CACHE")
    base = Path(env) if env else Path(__file__).resolve().parents[2] / "deep_cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def content_hash(path: str | Path) -> str | None:
    """sha256 of a file's raw bytes, streamed. ``None`` on read error.

    Identical to :func:`app.history._hash_file` so a track's deep result and its
    saved history record share the same key.
    """
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        logger.exception("Could not hash audio for deep cache: %s", path)
        return None


def _cache_path(file_hash: str) -> Path:
    return _cache_root() / f"{file_hash}.json"


def _hash_is_reference(file_hash: str | None) -> bool:
    """Whether ``file_hash`` belongs to a track in the reference library.

    References are gold standards: their deep pass must be judgment-free too. The
    deep endpoints (which we don't modify) don't pass an ``is_reference`` flag, so
    the deep pass self-detects a reference by matching the content hash of the
    library's cached audio. References are few, so hashing them is cheap; a
    reference's transcoded WAV has its own unique hash, so this never
    misclassifies an ordinary upload.
    """
    if not file_hash:
        return False
    try:
        from . import reference_library as ref_lib

        for ref in ref_lib.list_references():
            p = ref_lib.audio_path(ref.id)
            if p is not None and content_hash(p) == file_hash:
                return True
    except Exception:  # noqa: BLE001 - reference detection must never break a deep run
        logger.exception("Reference detection failed for deep hash %s", file_hash)
    return False


def cached_deep_result(file_hash: str) -> dict | None:
    """Return a cached deep-report dict for ``file_hash`` if present and current.

    A cache written by an older ``DEEP_ANALYSIS_VERSION`` is treated as a miss
    (returns ``None``) so the caller recomputes against current code.
    """
    if not file_hash:
        return None
    p = _cache_path(file_hash)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        logger.exception("Deep cache unreadable; treating as miss: %s", p)
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("deepAnalysisVersion") != DEEP_ANALYSIS_VERSION:
        return None
    return payload


def cached_deep_version(file_hash: str | None) -> int | None:
    """Stored ``deepAnalysisVersion`` for ``file_hash``, or ``None`` if no cache.

    Unlike :func:`cached_deep_result` (which treats an older-version cache as a
    miss and returns ``None``), this returns the stored version EVEN WHEN STALE.
    That lets the background reprocessor tell "an existing deep result is out of
    date" (recompute it) apart from "no deep result was ever computed" (leave it
    alone — the deep pass is opt-in and heavy, so we never spin up brand-new
    Demucs/CLAP runs for the whole corpus, only refresh caches that already
    exist). ``None`` for a missing/unreadable cache.
    """
    if not file_hash:
        return None
    p = _cache_path(file_hash)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    return int(payload.get("deepAnalysisVersion", 0) or 0)


def _write_cache(file_hash: str, payload: dict) -> None:
    if not file_hash:
        return
    try:
        tmp = _cache_path(file_hash).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(_cache_path(file_hash))
    except OSError:
        logger.exception("Failed to write deep cache for %s", file_hash)


# --------------------------------------------------------------------------- #
# Serialization safety: strip NaN/inf so the contract is always valid JSON     #
# --------------------------------------------------------------------------- #
def _finite(obj):
    """Recursively replace non-finite floats with 0.0 so the result is strict JSON.

    NumPy / FFT divisions can in principle yield NaN/inf; JSON.parse rejects the
    ``NaN``/``Infinity`` tokens FastAPI would otherwise emit, so we scrub them
    here before validation and caching.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def run_deep_analysis(
    path: str | Path,
    *,
    display_name: str | None = None,
    use_llm: bool = False,
    progress: ProgressFn | None = None,
    file_hash: str | None = None,
    force: bool = False,
    is_reference: bool | None = None,
) -> DeepAnalysisReport:
    """Run (or recall) the deep pass for ``path`` and return a typed report.

    Caching: keyed by the audio content hash. A current-version cache is returned
    as-is unless ``use_llm`` is requested and the cached story has no LLM prose —
    only then is it recomputed (reusing the cached stems) to add the prose. The
    fast deterministic engine is untouched; this only runs in a background job.

    ``force`` bypasses the cache entirely and recomputes from scratch (the freshly
    computed result overwrites the cache). Use it to iterate on the deep layer:
    after tweaking deep logic, a forced re-run produces a current result even when
    a stale-but-same-version cache exists. The default is cache-first.

    ``is_reference`` marks a gold-standard reference so the deep prose is purely
    DESCRIPTIVE (no suggestions, grades, or "needs improvement"). It defaults to
    auto-detection: ``None`` means "detect from the content hash" (the deep
    endpoints don't pass the flag), while an explicit ``True``/``False`` forces it.
    """
    report_progress = progress or _noop
    started = time.perf_counter()

    fh = file_hash or content_hash(path)

    # Resolve reference status: explicit flag wins, else self-detect by hash so a
    # library reference's deep pass is judgment-free without touching the endpoints.
    if is_reference is None:
        is_reference = _hash_is_reference(fh)

    # Cache check (version-gated). Skipped entirely when ``force`` is set so a
    # caller can recompute after tweaking deep logic. Otherwise return as-is
    # unless an LLM upgrade is asked for.
    cached = cached_deep_result(fh) if (fh and not force) else None
    if cached is not None:
        story_llm_used = bool((cached.get("story") or {}).get("llmUsed"))
        if not use_llm or story_llm_used:
            report_progress(1.0, "Loaded cached deep analysis")
            return DeepAnalysisReport.model_validate(cached)
        logger.info("deep cache hit for %s but LLM prose requested; recomputing", fh)

    # Lazy import the heavy ML modules only when we actually compute (keeps the
    # base install + fast path free of torch/demucs/transformers).
    report_progress(0.04, "Loading audio")
    audio = load_audio(path)

    # Reuse the fast engine for the deterministic sub-reports the deep layer
    # builds on (structure for the story; loudness/spectral/stereo/musical for
    # the refined quality). LLM is DISABLED here — the deep report has no
    # narrative of its own, and the story has its own opt-in LLM gate below, so
    # this never incurs a surprise paid call.
    report_progress(0.10, "Running base analysis")
    base = analyze_file(path, display_name=display_name, use_llm=False, is_reference=is_reference)

    report_progress(0.20, "Separating stems (Demucs) — this is the slow part")
    from .stems import separate

    stem_set = separate(path)

    report_progress(0.62, "Measuring per-stem balance & mud")
    from .stem_analysis import analyze_stems

    stem_report = analyze_stems(stem_set)

    report_progress(0.74, "Narrating the track's story")
    from .story import analyze_story, story_to_dict

    cfg = load_llm_config() if use_llm else None
    story = analyze_story(
        audio, base.structure, stem_set, use_llm=use_llm, cfg=cfg, is_reference=is_reference
    )

    report_progress(0.84, "Reading cohesion / glue")
    from .cohesion import analyze_cohesion

    cohesion = analyze_cohesion(audio, is_reference=is_reference)

    report_progress(0.90, "Embedding with CLAP (learned perception)")
    from .embeddings import analyze_embedding

    embeddings = analyze_embedding(audio)

    # Deep-refined quality: feed the precise stem mud/masking localization into
    # the tonal sub-score (no chosen target here, so guide-mode like a plain
    # upload). The fast report's quality is untouched.
    report_progress(0.96, "Refining quality with stem mud")
    # Feed the deep-only signals into the refined quality: the precise stem
    # mud localization, the CLAP clean-vs-muddy clarity flag + genre archetype,
    # and the (temporal) transient/punch read from the base pass.
    clap_descriptors = embeddings.get("descriptors") if isinstance(embeddings, dict) else None
    clap_genre = None
    if isinstance(embeddings, dict):
        clap_genre = (embeddings.get("genre") or {}).get("suggestedTargetId")
    refined_quality = analyze_quality(
        base.loudness,
        base.spectral,
        base.stereo,
        base.musical,
        base.structure,
        target_is_trustworthy=False,
        stem_report=stem_report,
        transient=base.transient,
        clap_descriptors=clap_descriptors,
        clap_genre=clap_genre,
        is_reference=is_reference,
    )

    info = AudioInfo(
        filename=display_name or audio.filename,
        durationSec=round(audio.duration_sec, 3),
        sampleRate=audio.sample_rate,
        channels=audio.channels,
        bitDepth=audio.bit_depth,
        codec=audio.codec,
    )

    payload = {
        "schemaVersion": 1,
        "deepAnalysisVersion": DEEP_ANALYSIS_VERSION,
        "fileHash": fh,
        "info": info.model_dump(mode="json"),
        "stems": stem_report,
        "story": story_to_dict(story),
        "cohesion": asdict(cohesion),
        "embeddings": embeddings,
        "quality": refined_quality.model_dump(mode="json"),
        "processingSec": round(time.perf_counter() - started, 2),
    }
    payload = _finite(payload)

    # Validate against the typed contract, then cache the validated JSON so a
    # recall is instant (and LLM-free).
    report = DeepAnalysisReport.model_validate(payload)
    if fh:
        _write_cache(fh, report.model_dump(mode="json"))

    report_progress(1.0, "Done")
    return report
