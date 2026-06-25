"""FastAPI DSP engine: upload a WAV, get a full mixdown/arrangement report."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import history
from .analysis import genre_targets, note_parse
from .analysis import labels as mix_labels
from .analysis import reference_library as ref_lib
from .analysis import reference_notes as ref_notes
from .analysis.analyzer import analyze_file, reeval_report
from .analysis.compare import compare_reports
from .analysis.deep_analysis import cached_deep_result, content_hash
from .config import LLMConfig, load_llm_config
from .jobs import job_manager
from .reprocess import reprocessor
from .schema import (
    AnalysisReport,
    AppConfig,
    ComparisonReport,
    CorpusTarget,
    CounterfactualReport,
    DeepAnalysisReport,
    DeepJobState,
    GenreTarget,
    HistorySummary,
    JobState,
    MixLabel,
    ReferenceNote,
    ReferenceSummary,
    ReprocessStatus,
)

_LOG = logging.getLogger(__name__)


def _reprocess_on_startup_enabled() -> bool:
    """Whether to auto-start background reprocessing when the server boots.

    On by default; set ``WAV_ANALYZER_REPROCESS_ON_STARTUP`` to a falsy value to
    disable (the test suite does this so importing/spinning up the app never
    kicks off a real corpus reprocess)."""
    return os.environ.get("WAV_ANALYZER_REPROCESS_ON_STARTUP", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Kick off background reprocessing of stale stored tracks on startup.

    Non-blocking: :meth:`Reprocessor.start` scans and hands off to a daemon
    thread, so the server begins accepting requests immediately while stale
    fast-layer recomputes (and then any stale deep caches) refresh in the
    background. A failure here is logged and never blocks startup."""
    if _reprocess_on_startup_enabled():
        try:
            reprocessor.start()
        except Exception:  # noqa: BLE001 - reprocessing must never block startup
            _LOG.exception("Background reprocessor failed to start")
    yield


app = FastAPI(
    title="WAV Analyzer DSP Engine",
    version="0.1.0",
    description="Rekordbox-style waveform + trustworthy mixdown/arrangement analysis.",
    lifespan=lifespan,
)

# Dev-friendly CORS; the Vite dev server proxies /api so this mainly helps
# direct access during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# MP3 is decoded natively by libsndfile (>=1.1) via soundfile, the same code
# path as WAV/AIFF/FLAC, so no separate transcode step is needed for analysis.
ALLOWED_SUFFIXES = {".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3"}
MAX_BYTES = 500 * 1024 * 1024  # 500 MB safety cap.


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config", response_model=AppConfig)
def get_config() -> AppConfig:
    """Surface runtime config for UI feature gating.

    `llmAvailable` is true only when an LLM API key is configured server-side, so
    the client only shows the "Apply AI to summary" toggle when it can do something.
    """
    cfg = load_llm_config()
    return AppConfig(llmAvailable=bool(cfg.api_key), llmModel=cfg.model)


@app.get("/api/genre-targets", response_model=list[GenreTarget])
def list_genre_targets() -> list[GenreTarget]:
    """Built-in heuristic genre/vibe tonal-target presets."""
    return [GenreTarget(**p) for p in genre_targets.list_presets()]


def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "upload.wav").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_SUFFIXES)}",
        )
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    size = 0
    try:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large.")
            tmp.write(chunk)
    finally:
        tmp.close()
    return Path(tmp.name)


def _parse_ids(raw: str | None) -> list[str]:
    """Split a comma-separated id list into a clean list of ids."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _compare_cfg(use_llm: str | None) -> LLMConfig | None:
    """Resolve the LLM config for a compare narrative from the ``useLlm`` form.

    Returns:
    - ``None`` when the param is ABSENT: ``compare_reports`` then loads the
      server config itself and uses the LLM when a key is available. This
      preserves the legacy upload-compare behavior exactly (it never sent the
      param), so that path is unchanged.
    - The loaded config when the param is explicitly truthy (opt-in narrative).
    - A disabled config when the param is explicitly falsy, forcing the
      deterministic narrative with zero token cost (the by-reference picker
      defaults here so a passive compare never incurs a surprise paid call).
    """
    if use_llm is None:
        return None
    if _parse_bool(use_llm, default=False):
        return load_llm_config()
    return LLMConfig(
        enabled=False, api_key=None, model="", base_url="", timeout_sec=0.0
    )


def _resolve_target_curve(
    target_reference_ids: str | None, genre_target_id: str | None
) -> dict | None:
    """Pick the tonal target: selected references (corpus) > genre preset > default.

    Returns a ``{freqs, db}`` override curve, or ``None`` for the built-in
    synthetic default.
    """
    ids = _parse_ids(target_reference_ids)
    if ids:
        target = ref_lib.averaged_target(ids)
        if target:
            return {"freqs": target["freqs"], "db": target["db"]}
    if genre_target_id:
        curve = genre_targets.get_curve(genre_target_id.strip())
        if curve:
            return curve
    return None


@app.post("/api/analyze", response_model=AnalysisReport)
def analyze(
    file: UploadFile = File(...),
    targetReferenceIds: str | None = Form(default=None),
    genreTargetId: str | None = Form(default=None),
    useLlm: str | None = Form(default=None),
) -> AnalysisReport:
    """Analyze a single track.

    Tonal target precedence: selected library references (their averaged
    spectrum) > a chosen genre/vibe preset (`genreTargetId`) > the built-in
    synthetic target (the trustworthy default). `useLlm` (default true) gates the
    AI narrative; with it off (or no key) the deterministic summary is used.
    Every successful analysis is auto-saved to the recallable history.
    """
    path = _save_upload(file)
    try:
        target_curve = _resolve_target_curve(targetReferenceIds, genreTargetId)
        report = analyze_file(
            path,
            display_name=file.filename,
            target_curve=target_curve,
            use_llm=_parse_bool(useLlm, default=True),
        )
        # Expose the source-audio content hash so the UI can probe the deep cache
        # for this freshly-uploaded track (same key history/deep use).
        report.fileHash = content_hash(path)
        # Auto-save to the recallable history (best-effort, logged; deduped by
        # content hash). The async job path uses this same helper.
        history.autosave_result(
            report.model_dump(mode="json"), name=file.filename, source_path=path
        )
        return report
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)


class CompareResponse(BaseModel):
    target: AnalysisReport
    reference: AnalysisReport
    comparison: ComparisonReport


def _reference_report_by_id(ref_id: str) -> AnalysisReport:
    """Load a library reference's full report (cached/recomputed) for a diff.

    Reuses :func:`reference_library.full_report` — the exact same path the
    "view reference analysis" endpoint uses — so the reference is never
    re-uploaded or re-separated; its cached audio/report is reused (and lazily
    recomputed, LLM-disabled, only when the on-disk cache is stale/missing).
    """
    payload = ref_lib.full_report(ref_id)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail="Reference not found or has no cached audio to compare against.",
        )
    try:
        return AnalysisReport.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - cached by an incompatible version
        raise HTTPException(
            status_code=422, detail=f"Reference report is unreadable: {exc}"
        ) from exc


def _history_report_by_id(history_id: str) -> AnalysisReport:
    """Load a saved analysis's full report (cached/recomputed) as the target.

    Reuses :func:`history.get_report` — the exact same path the recall endpoint
    uses — so a track recalled from history is diffed against its already-saved
    report WITHOUT re-uploading or re-analyzing it (the report is lazily
    recomputed, LLM-disabled, only when its cache is stale).
    """
    payload = history.get_report(history_id)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail="Saved analysis not found to compare against.",
        )
    try:
        return AnalysisReport.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - stored by an incompatible version
        raise HTTPException(
            status_code=422, detail=f"Saved report is unreadable: {exc}"
        ) from exc


def _cached_deep_report(file_hash: str | None) -> DeepAnalysisReport | None:
    """Load a current-version cached deep result by content hash, if any.

    Best-effort and side-effect-free: reads ONLY the on-disk deep cache (it never
    triggers a Demucs/CLAP run), and returns ``None`` on any miss or unreadable
    cache so the compare flow is never blocked by a missing/slow deep result.
    """
    if not file_hash:
        return None
    try:
        cached = cached_deep_result(file_hash)
        if cached is None:
            return None
        return DeepAnalysisReport.model_validate(cached)
    except Exception:  # noqa: BLE001 - a bad cache must not break the comparison
        return None


def _history_report_by_hash(file_hash: str) -> AnalysisReport | None:
    """Reuse a saved report whose source-audio content hash matches, if any.

    Lets a freshly-analyzed track (the server auto-saves every analysis, keyed
    by content hash) be compared without re-uploading its audio. Returns
    ``None`` when no saved record matches or its report is unreadable, so the
    caller can fall back to another target source.
    """
    if not file_hash:
        return None
    for entry in history.list_results():
        if entry.fileHash == file_hash:
            payload = history.get_report(entry.id)
            if payload is None:
                continue
            try:
                return AnalysisReport.model_validate(payload)
            except Exception:  # noqa: BLE001 - stored by an incompatible version
                return None
    return None


@app.post("/api/compare", response_model=CompareResponse)
def compare(
    target: UploadFile | None = File(default=None),
    reference: UploadFile | None = File(default=None),
    targetReferenceId: str | None = Form(default=None),
    targetHistoryId: str | None = Form(default=None),
    targetFileHash: str | None = Form(default=None),
    useLlm: str | None = Form(default=None),
) -> CompareResponse:
    """Diff a target track against a reference track.

    The TARGET (the user's own track) is resolved from the first available of:

    1. ``targetHistoryId``: reuse the saved analysis's report via
       :func:`history.get_report` — NO re-upload, NO re-analysis. This is what a
       track recalled from history sends (it holds a report, not a ``File``).
    2. ``targetFileHash``: reuse a saved report whose source-audio content hash
       matches (every analysis is auto-saved keyed by hash), else analyze the
       matching server-stored audio. Lets a freshly-analyzed track compare
       without re-uploading its bytes.
    3. ``target`` upload: analyze the freshly uploaded audio — the legacy path.

    The REFERENCE is resolved from:

    1. ``targetReferenceId``: reuse that library reference's cached/recomputed
       report (NO re-upload, NO re-separation).
    2. ``reference`` upload: analyze it too — the original behavior.

    Both modes produce the same :class:`CompareResponse` shape. ``useLlm`` gates
    the compare narrative; when absent the server config decides (legacy
    behavior). The by-reference picker sends ``useLlm=false`` so a passive
    compare never incurs a surprise paid LLM call.
    """
    target_path: Path | None = None
    reference_path: Path | None = None
    cfg = _compare_cfg(useLlm)
    ref_id = (targetReferenceId or "").strip()
    hist_id = (targetHistoryId or "").strip()
    file_hash = (targetFileHash or "").strip()
    try:
        # --- Resolve the target report (prefer reusing an already-computed one).
        if hist_id:
            target_report = _history_report_by_id(hist_id)
        elif file_hash and (cached := _history_report_by_hash(file_hash)) is not None:
            target_report = cached
        elif target is not None:
            target_path = _save_upload(target)
            target_report = analyze_file(target_path, display_name=target.filename)
        elif file_hash:
            # Audio is server-stored under this hash but has no saved report —
            # analyze it in place (no re-upload).
            resolved = _resolve_stored_audio(file_hash)
            if resolved is None:
                raise HTTPException(
                    status_code=404,
                    detail="No saved analysis or stored audio found for this track.",
                )
            audio_path, display_name = resolved
            target_report = analyze_file(audio_path, display_name=display_name)
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Provide a target (file, targetHistoryId, or targetFileHash) "
                    "to compare."
                ),
            )

        # --- Resolve the reference report.
        if ref_id:
            reference_report = _reference_report_by_id(ref_id)
        elif reference is not None:
            reference_path = _save_upload(reference)
            reference_report = analyze_file(
                reference_path, display_name=reference.filename
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide a reference file or a targetReferenceId to compare against.",
            )

        # Best-effort cached deep results for the stem + timbre comparisons. We
        # ONLY read the on-disk deep cache (keyed by source-audio content hash) —
        # never run Demucs/CLAP inline on the compare request. A missing deep
        # result for either side simply degrades those two sections to a note.
        target_hash = file_hash or target_report.fileHash
        if not target_hash and hist_id:
            # A track recalled from history sends only its id; its content hash
            # (the deep-cache key) lives in the history index even when the saved
            # report itself predates the stamped `fileHash`.
            entry = history.load_index().get(hist_id)
            target_hash = entry.fileHash if entry else None
        if not target_hash and target_path is not None:
            target_hash = content_hash(target_path)
        if ref_id:
            ref_audio = ref_lib.audio_path(ref_id)
            reference_hash = content_hash(ref_audio) if ref_audio is not None else None
        elif reference_path is not None:
            reference_hash = content_hash(reference_path)
        else:
            reference_hash = reference_report.fileHash
        target_deep = _cached_deep_report(target_hash)
        reference_deep = _cached_deep_report(reference_hash)

        comparison = compare_reports(
            target_report,
            reference_report,
            cfg=cfg,
            target_deep=target_deep,
            reference_deep=reference_deep,
        )
        return CompareResponse(
            target=target_report,
            reference=reference_report,
            comparison=comparison,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc
    finally:
        if target_path is not None:
            target_path.unlink(missing_ok=True)
        if reference_path is not None:
            reference_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Reference-track library + corpus-averaged genre target                      #
# --------------------------------------------------------------------------- #
_AUDIO_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
}


@app.get("/api/references", response_model=list[ReferenceSummary])
def list_references() -> list[ReferenceSummary]:
    """All trusted reference tracks in the persistent library."""
    return [ReferenceSummary(**e.summary()) for e in ref_lib.list_references()]


@app.post("/api/references", response_model=ReferenceSummary)
def add_reference(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
) -> ReferenceSummary:
    """Analyze an uploaded track and persist it in the library (audio cached)."""
    path = _save_upload(file)
    try:
        display = (name or "").strip() or Path(file.filename or "reference").stem
        entry = ref_lib.add_reference(path, name=display)
        return ReferenceSummary(**entry.summary())
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Adding reference failed: {exc}"
        ) from exc
    finally:
        path.unlink(missing_ok=True)


@app.delete("/api/references/{ref_id}")
def delete_reference(ref_id: str) -> dict[str, bool]:
    """Remove a reference (and its cached audio + any user note) from the library."""
    ok = ref_lib.remove_reference(ref_id)
    if ok:
        # The note lives in its own store; drop it so a removed reference leaves
        # no orphaned annotation behind.
        ref_notes.remove_note(ref_id)
    return {"ok": ok}


def _reference_exists(ref_id: str) -> bool:
    return ref_id in ref_lib.load_index()


@app.get("/api/references/{ref_id}/note", response_model=ReferenceNote)
def get_reference_note(ref_id: str) -> ReferenceNote:
    """Read the user's freetext note for a library reference (their own words).

    Always 200 for an existing reference: an un-annotated reference returns a
    fresh empty :class:`ReferenceNote`. This is the user's subjective take on
    why the reference is a gold standard — never an app judgment of the track.
    """
    rid = ref_id.strip()
    if not _reference_exists(rid):
        raise HTTPException(status_code=404, detail="Reference not found.")
    stored = ref_notes.get_note(rid)
    if not stored:
        return ReferenceNote()
    try:
        return ReferenceNote.model_validate(stored)
    except Exception as exc:  # noqa: BLE001 - hand-edited / legacy note shape
        raise HTTPException(
            status_code=422, detail=f"Stored reference note is unreadable: {exc}"
        ) from exc


@app.put("/api/references/{ref_id}/note", response_model=ReferenceNote)
def set_reference_note(ref_id: str, payload: ReferenceNote) -> ReferenceNote:
    """Set/update (or clear) the user's note for a reference; re-parse on edit.

    Setting a non-empty note triggers ONE small, cheap LLM completion that maps
    the user's words onto the grader's known trait axes ("valued traits"), cached
    alongside the note. Re-parsing happens ONLY when the note text changed
    (provenance via ``sourceHash``); an unchanged note reuses cached tags and a
    cleared note drops the entry. The server always derives the parse and ignores
    any client-sent value. With the LLM off/unavailable the parse is empty tags.
    """
    rid = ref_id.strip()
    if not _reference_exists(rid):
        raise HTTPException(status_code=404, detail="Reference not found.")

    note = (payload.note or "").strip()
    parse = _resolve_note_parse(note, ref_notes.get_note(rid), kind="reference")
    try:
        saved = ref_notes.set_note(rid, note, parse)
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not persist reference note: {exc}"
        ) from exc
    return ReferenceNote.model_validate(saved)


@app.get("/api/references/{ref_id}/audio")
def reference_audio(ref_id: str) -> FileResponse:
    """Stream a library reference's cached audio for in-app playback.

    Returns a FileResponse (Starlette serves Range requests + Accept-Ranges) so
    the browser <audio> element can seek.
    """
    path = ref_lib.audio_path(ref_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Reference audio not found.")
    media_type = _AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=path.name)


@app.get("/api/references/{ref_id}/deep-hash")
def reference_deep_hash(ref_id: str) -> dict[str, str]:
    """Content hash of a reference's cached audio (the deep-cache / probe key).

    References store a transcoded WAV rather than the original bytes, so they
    don't carry a persisted content hash. The UI uses this to probe a cached
    deep result and to start a deep job by-hash on the stored reference audio.
    """
    path = ref_lib.audio_path(ref_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Reference audio not found.")
    fh = content_hash(path)
    if fh is None:
        raise HTTPException(status_code=500, detail="Could not hash reference audio.")
    return {"fileHash": fh}


@app.get("/api/references/{ref_id}/report", response_model=AnalysisReport)
def reference_report(ref_id: str) -> AnalysisReport:
    """Full analysis report for a library reference track.

    Reference tracks cache their analysis + audio, so this returns the same
    complete :class:`AnalysisReport` a normal upload produces (computed from the
    cached audio and cached on first request when missing). Lets the UI open a
    reference in the Analyze view exactly like recalling a saved result.
    """
    report = ref_lib.full_report(ref_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Reference not found or has no cached audio to analyze.",
        )
    try:
        return AnalysisReport.model_validate(report)
    except Exception as exc:  # noqa: BLE001 - cached by an incompatible version
        raise HTTPException(
            status_code=422, detail=f"Reference report is unreadable: {exc}"
        ) from exc


@app.get("/api/references/target", response_model=CorpusTarget)
def reference_target(ids: str | None = None) -> CorpusTarget:
    """Corpus-averaged genre target for the selected reference ids (comma list)."""
    target = ref_lib.averaged_target(_parse_ids(ids))
    if target is None:
        raise HTTPException(
            status_code=404, detail="No usable references selected for a target."
        )
    return CorpusTarget(**target)


# --------------------------------------------------------------------------- #
# Recall-vs-reference re-evaluation (cheap target-only recompute)             #
# --------------------------------------------------------------------------- #
@app.post("/api/reeval/{track_id}", response_model=AnalysisReport)
def reeval_against_target(
    track_id: str,
    targetReferenceIds: str | None = Form(default=None),
    genreTargetId: str | None = Form(default=None),
) -> AnalysisReport:
    """Re-evaluate an already-saved track against a newly selected tonal target.

    For a track recalled from history, recompute ONLY the target-dependent parts
    of its stored report — the tonal target curve, ``targetDeviationDb`` and the
    tonal/quality sub-scores — against the selected reference-average (or genre
    preset, or the built-in default). This is the CHEAP path: it reuses the
    track's STORED measured spectrum + loudness/stereo/structure/transient and
    re-runs only the scoring with the new target curve — NO audio is reloaded and
    NO full re-analysis runs (see :func:`analyzer.reeval_report`).

    The target is resolved with the SAME precedence as ``/api/analyze`` (selected
    library references' average > genre preset > built-in default) via
    :func:`_resolve_target_curve`, so a recalled track evaluated against
    references N is byte-for-byte what a fresh upload analyzed against the same
    references N would produce. The base grade calibration is unchanged — the
    target is only an input.

    ``track_id`` is resolved as a saved-history id first (what a recalled track
    holds) and then as a source-audio content hash, so either identity works.
    References (gold standards) are not re-evaluated here — they're exemplars, not
    mixes graded against a chosen target.
    """
    tid = (track_id or "").strip()
    if not tid:
        raise HTTPException(status_code=400, detail="track_id is required.")

    payload = history.get_report(tid)
    if payload is not None:
        try:
            report = AnalysisReport.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - stored by an incompatible version
            raise HTTPException(
                status_code=422, detail=f"Saved report is unreadable: {exc}"
            ) from exc
    else:
        report = _history_report_by_hash(tid)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="No saved analysis found for this track to re-evaluate.",
        )

    target_curve = _resolve_target_curve(targetReferenceIds, genreTargetId)
    try:
        return reeval_report(report, target_curve)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Re-evaluation failed: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Saved analysis history (persists across refreshes / restarts)               #
# --------------------------------------------------------------------------- #
def _label_for(file_hash: str | None) -> MixLabel | None:
    """Resolve the user's stored "rate the mix" label for a content hash, if any.

    Best-effort + side-effect-free: a missing/unreadable label simply yields
    ``None`` so history listing is never blocked by the (additive) labels store.
    """
    stored = mix_labels.get_label(file_hash)
    if not stored:
        return None
    try:
        return MixLabel.model_validate(stored)
    except Exception:  # noqa: BLE001 - a bad label must not break history listing
        return None


def _history_summary(entry: history.HistoryEntry) -> HistorySummary:
    """Build the API summary for a saved result, attaching its label (by hash)."""
    return HistorySummary(**asdict(entry), label=_label_for(entry.fileHash))


@app.get("/api/history", response_model=list[HistorySummary])
def list_history() -> list[HistorySummary]:
    """All saved analysis results, most recent first (each with its label)."""
    return [_history_summary(e) for e in history.list_results()]


@app.get("/api/history/{result_id}", response_model=AnalysisReport)
def get_history(result_id: str) -> AnalysisReport:
    """Recall a saved analysis as a full report."""
    report = history.get_report(result_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Saved result not found.")
    try:
        return AnalysisReport.model_validate(report)
    except Exception as exc:  # noqa: BLE001 - stored by an incompatible version
        raise HTTPException(
            status_code=422, detail=f"Saved result is unreadable: {exc}"
        ) from exc


@app.patch("/api/history/{result_id}", response_model=HistorySummary)
def rename_history(result_id: str, name: str = Form(...)) -> HistorySummary:
    """Rename a saved result."""
    if not history.rename_result(result_id, name.strip() or "Untitled"):
        raise HTTPException(status_code=404, detail="Saved result not found.")
    entry = history.load_index().get(result_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Saved result not found.")
    return _history_summary(entry)


@app.delete("/api/history/{result_id}")
def delete_history(result_id: str) -> dict[str, bool]:
    """Delete a saved result (report + cached audio)."""
    return {"ok": history.delete_result(result_id)}


@app.get("/api/history/{result_id}/audio")
def history_audio(result_id: str) -> FileResponse:
    """Stream a saved result's cached audio for in-app playback."""
    path = history.audio_path(result_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Saved audio not found.")
    media_type = _AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=path.name)


# --------------------------------------------------------------------------- #
# User "rate the mix" labels (USER METADATA — never affects the grade/score)  #
# --------------------------------------------------------------------------- #
# Labels are keyed by the source-audio content hash (``fileHash``) — the same
# key history + the deep cache use — so they attach RETROACTIVELY to any track
# already in history and are directly readable by the offline classifier
# re-tune. Persistence lives in :mod:`app.analysis.labels` (a ``labels.json``).
def _resolve_note_parse(note: str, prior: dict | None, *, kind: str) -> dict | None:
    """Return the structured parse to persist for ``note`` (cheap + cached).

    Re-parses (ONE small LLM completion) only when the note text changed since
    the last save — detected by comparing the new note's hash to the prior
    parse's ``sourceHash``. An unchanged note reuses the cached parse (no LLM
    call); a blank note has no parse. This is the single chokepoint that keeps
    note parsing to at most one completion per genuine edit.
    """
    if not note:
        return None
    new_hash = note_parse.note_hash(note)
    prior_parse = (prior or {}).get("noteParse")
    if isinstance(prior_parse, dict) and prior_parse.get("sourceHash") == new_hash:
        return prior_parse  # note unchanged → reuse cached tags, no LLM call
    return note_parse.parse_note(note, kind=kind).model_dump()


@app.get("/api/labels/{file_hash}", response_model=MixLabel)
def get_mix_label(file_hash: str) -> MixLabel:
    """Read the user's "rate the mix" label for a track by content hash.

    Always 200: an UNLABELED / WIP track returns a fresh empty ``MixLabel``
    (``status: null``) rather than a 404, so the client has one simple shape to
    render. This NEVER affects the analysis grade — it is pure user metadata.
    """
    stored = mix_labels.get_label(file_hash.strip())
    if not stored:
        return MixLabel()
    try:
        return MixLabel.model_validate(stored)
    except Exception as exc:  # noqa: BLE001 - hand-edited / legacy label shape
        raise HTTPException(
            status_code=422, detail=f"Stored label is unreadable: {exc}"
        ) from exc


@app.put("/api/labels/{file_hash}", response_model=MixLabel)
def set_mix_label(file_hash: str, label: MixLabel) -> MixLabel:
    """Set/update (or clear) the user's label for a track by content hash.

    The server stamps ``updatedAt`` and normalizes the payload (e.g. severity /
    reasons only persist for a ``not_working`` status; ``feel`` is clamped to
    1..5). An entirely-empty label CLEARS the entry, returning the track to the
    frictionless UNLABELED default. Returns the stored shape. Pure user metadata
    — it does not touch the analysis grade/score.

    Freetext NOTE handling: the optional ``note`` is parsed into structured flaw
    tags by ONE small, cheap LLM completion — but ONLY when the note text has
    actually CHANGED since the last save (provenance compared via the parse's
    ``sourceHash``). An unchanged note reuses the cached tags (no LLM call); a
    cleared note drops the parse. The server always derives ``noteParse`` itself
    and ignores any client-sent value, so the tags can never drift from the
    stored text. With the LLM off/unavailable the parse degrades to empty tags.
    """
    fh = file_hash.strip()
    if not fh:
        raise HTTPException(status_code=400, detail="file_hash is required.")

    incoming = label.model_dump()
    note = (incoming.get("note") or "").strip()
    incoming["note"] = note
    incoming["noteParse"] = _resolve_note_parse(
        note, mix_labels.get_label(fh), kind="own"
    )

    try:
        saved = mix_labels.set_label(fh, incoming)
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not persist label: {exc}"
        ) from exc
    return MixLabel.model_validate(saved)


@app.post("/api/jobs", response_model=JobState)
def create_job(file: UploadFile = File(...)) -> JobState:
    path = _save_upload(file)
    return job_manager.submit(path, display_name=file.filename)


@app.get("/api/jobs/{job_id}", response_model=JobState)
def get_job(job_id: str) -> JobState:
    state = job_manager.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return state


# --------------------------------------------------------------------------- #
# Deep ML analysis (opt-in, heavy background pass)                            #
# --------------------------------------------------------------------------- #
def _resolve_stored_audio(file_hash: str) -> tuple[Path, str] | None:
    """Find server-stored audio whose content hash matches ``file_hash``.

    Lets the deep pass run on audio already on the server (no re-upload). Checks
    saved history first — its stored ``fileHash`` is the sha256 of the original
    bytes and the same key the deep cache uses, so a match is a direct lookup.
    Then falls back to the reference library, hashing each cached WAV (references
    store a transcoded copy and don't persist a content hash; there are few, so
    this is cheap). Returns ``(audio_path, display_name)`` or ``None``.
    """
    if not file_hash:
        return None
    for entry in history.list_results():
        if entry.fileHash == file_hash:
            p = history.audio_path(entry.id)
            if p is not None:
                return p, entry.name
    for ref in ref_lib.list_references():
        p = ref_lib.audio_path(ref.id)
        if p is not None and content_hash(p) == file_hash:
            return p, ref.name
    return None


@app.post("/api/deep/jobs", response_model=DeepJobState)
def create_deep_job(
    file: UploadFile = File(...),
    useLlm: str | None = Form(default=None),
    force: str | None = Form(default=None),
) -> DeepJobState:
    """Queue a heavy deep-analysis pass (stems + per-stem mud + story + cohesion
    + CLAP embeddings) as a background job, separate from the fast `/api/analyze`.

    Demucs separation takes minutes, so this is always async: poll
    `GET /api/deep/jobs/{jobId}` for status + the final `DeepAnalysisReport`.
    Results are cached by audio content hash, so a track is only ever separated
    once and a re-view returns instantly. The story LLM is OPT-IN (`useLlm`,
    default OFF) and only fires on the first deep run — a passive re-view never
    incurs a paid call. `force` (default off) bypasses the cache and recomputes,
    overwriting it — for iterating on the deep layer after a tweak.
    """
    path = _save_upload(file)
    return job_manager.submit_deep(
        path,
        display_name=file.filename,
        use_llm=_parse_bool(useLlm, default=False),
        force=_parse_bool(force, default=False),
    )


@app.post("/api/deep/jobs/by-hash", response_model=DeepJobState)
def create_deep_job_by_hash(
    fileHash: str = Form(...),
    useLlm: str | None = Form(default=None),
    force: str | None = Form(default=None),
) -> DeepJobState:
    """Queue a deep-analysis pass on SERVER-STORED audio — no re-upload needed.

    Resolves the audio already on the server (a saved history record, or a
    reference-library track) by its content hash and runs the exact same deep
    pass on the same single-worker executor, caching to `deep_cache/<hash>.json`
    just like the upload path. The stored audio is never deleted by the job.

    Lets the user re-run the opt-in deep layer on any recalled track without
    keeping the original file around. `force=true` bypasses the cache and
    recomputes (overwriting it) so the deep layer can be iterated on; the default
    is cache-first. `useLlm` is OPT-IN (default OFF), as on the upload path.
    """
    fh = fileHash.strip()
    if not fh:
        raise HTTPException(status_code=400, detail="fileHash is required.")
    resolved = _resolve_stored_audio(fh)
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No server-stored audio found for this hash. Re-upload the track "
                "to run deep analysis."
            ),
        )
    audio_path, display_name = resolved
    return job_manager.submit_deep(
        audio_path,
        display_name=display_name,
        use_llm=_parse_bool(useLlm, default=False),
        file_hash=fh,
        force=_parse_bool(force, default=False),
        cleanup=False,  # never delete the server-stored source audio
    )


@app.get("/api/deep/jobs/{job_id}", response_model=DeepJobState)
def get_deep_job(job_id: str) -> DeepJobState:
    state = job_manager.get_deep(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Deep job not found.")
    return state


# --------------------------------------------------------------------------- #
# Automatic background reprocessing on version bumps                          #
# --------------------------------------------------------------------------- #
@app.get("/api/reprocess/status", response_model=ReprocessStatus)
def reprocess_status() -> ReprocessStatus:
    """Progress of the background reprocessor refreshing stale stored tracks.

    Returns counts for the most recent pass plus the live engine versions
    everything is being refreshed to. Observational only — it never affects any
    score or grade.
    """
    return ReprocessStatus(**reprocessor.status())


@app.post("/api/reprocess", response_model=ReprocessStatus)
def trigger_reprocess(dryRun: str | None = Form(default=None)) -> ReprocessStatus:
    """Manually (re-)scan stored tracks and refresh any stale layer in the bg.

    Same path the startup hook uses. Non-blocking (work runs on a background
    thread) and idempotent: triggering while a pass is already running just
    returns the current status without starting a duplicate pass. ``dryRun=true``
    reports what WOULD be enqueued without recomputing anything.
    """
    return ReprocessStatus(**reprocessor.start(dry_run=_parse_bool(dryRun, default=False)))


# --------------------------------------------------------------------------- #
# Counterfactual "what would help" projections (on-demand, CPU; own tracks)   #
# --------------------------------------------------------------------------- #
def _resolve_own_audio(file_hash: str) -> tuple[Path, str] | None:
    """Find the user's OWN stored audio (a saved history record) for ``file_hash``.

    Counterfactuals are only ever produced for the user's own critiqued tracks,
    so this deliberately checks history ONLY — reference/gold-standard tracks are
    resolved separately and suppressed (they're exemplars, not mixes to fix).
    """
    if not file_hash:
        return None
    for entry in history.list_results():
        if entry.fileHash == file_hash:
            p = history.audio_path(entry.id)
            if p is not None:
                return p, entry.name
    return None


def _is_reference_hash(file_hash: str) -> bool:
    """True when ``file_hash`` matches a library reference's cached audio."""
    for ref in ref_lib.list_references():
        p = ref_lib.audio_path(ref.id)
        if p is not None and content_hash(p) == file_hash:
            return True
    return False


@app.post("/api/counterfactuals/{file_hash}", response_model=CounterfactualReport)
def compute_counterfactuals_endpoint(
    file_hash: str, force: str | None = Form(default=None)
) -> CounterfactualReport:
    """Measured "what would help" projections for one of the user's OWN tracks.

    On-demand (it costs CPU): for the track's top FLAGGED issues, apply ONE
    targeted corrective DSP move (the inverse of how the offline ablation worker
    models that flaw), re-run only the relevant FAST analysis, and return the
    MEASURED before -> after for the affected metric + quality sub-score. This is
    auxiliary and NEVER changes the base grade.

    Cache-first by content hash (``force=true`` recomputes). Reference/gold
    standards are suppressed — they're exemplars, not mixes to repair — returning
    an empty set with an explanatory note, consistent with how recommendations
    are suppressed for references.
    """
    from .analysis.counterfactual import (
        cache_counterfactuals,
        cached_counterfactuals,
        compute_counterfactuals,
    )

    fh = file_hash.strip()
    if not fh:
        raise HTTPException(status_code=400, detail="file_hash is required.")

    if not _parse_bool(force, default=False):
        cached = cached_counterfactuals(fh)
        if cached is not None:
            return cached

    resolved = _resolve_own_audio(fh)
    if resolved is None:
        if _is_reference_hash(fh):
            return CounterfactualReport(
                fileHash=fh,
                name="",
                note=(
                    "This is a reference / gold standard — no fix suggestions. "
                    "Counterfactuals are only offered for your own tracks."
                ),
                suggestions=[],
            )
        raise HTTPException(
            status_code=404,
            detail=(
                "No server-stored audio found for this hash. Re-upload the track "
                "to compute what would help."
            ),
        )

    audio_path, display_name = resolved
    report = compute_counterfactuals(audio_path, file_hash=fh, name=display_name)
    cache_counterfactuals(fh, report)
    return report


@app.get("/api/deep/result/{file_hash}", response_model=DeepAnalysisReport)
def get_deep_result(file_hash: str) -> DeepAnalysisReport:
    """Recall a cached deep result by audio content hash (no recompute).

    Lets the UI cheaply check whether a track already has a deep analysis (e.g.
    when recalling a saved/history track by its `fileHash`) and render it without
    re-running the slow pass. 404 when nothing is cached for this hash.
    """
    cached = cached_deep_result(file_hash)
    if cached is None:
        raise HTTPException(status_code=404, detail="No cached deep analysis for this hash.")
    try:
        return DeepAnalysisReport.model_validate(cached)
    except Exception as exc:  # noqa: BLE001 - cached by an incompatible version
        raise HTTPException(
            status_code=422, detail=f"Cached deep result is unreadable: {exc}"
        ) from exc
