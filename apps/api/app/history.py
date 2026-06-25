"""Persistent analysis history (saved result sessions).

Every analysis can be saved here so it survives a page refresh or a server
restart and can be recalled later — full report plus the playable audio file.

Design (mirrors :mod:`app.analysis.reference_library`):
- Storage is plain JSON on disk + a copied audio file; no database.
- This module is intentionally decoupled from the Pydantic schema: it stores
  and returns the report as a plain ``dict`` (the API layer validates it back
  into an ``AnalysisReport``). That keeps history stable even as the schema
  evolves, and avoids import cycles.
- A small ``index.json`` holds lightweight summaries for fast listing; the heavy
  full report lives in ``reports/<id>.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

_LOG = logging.getLogger(__name__)

_AUDIO_EXTS = {".wav", ".wave", ".aiff", ".aif", ".flac"}


# --------------------------------------------------------------------------- #
# Storage location                                                            #
# --------------------------------------------------------------------------- #
def history_dir() -> Path:
    """Directory holding saved results (override via env var)."""
    env = os.environ.get("WAV_ANALYZER_HISTORY")
    base = Path(env) if env else Path(__file__).resolve().parents[1] / "analysis_history"
    base.mkdir(parents=True, exist_ok=True)
    (base / "reports").mkdir(parents=True, exist_ok=True)
    (base / "audio").mkdir(parents=True, exist_ok=True)
    return base


def _index_path() -> Path:
    return history_dir() / "index.json"


def _report_path(rid: str) -> Path:
    return history_dir() / "reports" / f"{rid}.json"


# --------------------------------------------------------------------------- #
# Data model                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class HistoryEntry:
    """Lightweight summary of a saved analysis (no heavy report payload)."""

    id: str
    name: str
    createdAt: float
    durationSec: float
    sampleRate: int
    channels: int
    bpm: float
    keyNotation: str
    camelot: str
    integratedLufs: float
    overallScore: float
    grade: str
    audioFile: str | None = None
    narrative: str = ""
    tags: list[str] = field(default_factory=list)
    # sha256 of the source audio bytes; dedupe key (None for legacy records).
    fileHash: str | None = None


# --------------------------------------------------------------------------- #
# Index read / write                                                          #
# --------------------------------------------------------------------------- #
def _load_raw() -> dict[str, dict]:
    p = _index_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_raw(raw: dict[str, dict]) -> None:
    tmp = _index_path().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    tmp.replace(_index_path())


def load_index() -> dict[str, HistoryEntry]:
    out: dict[str, HistoryEntry] = {}
    for rid, d in _load_raw().items():
        try:
            out[rid] = HistoryEntry(**d)
        except TypeError:
            continue
    return out


def list_results() -> list[HistoryEntry]:
    """Most-recent first."""
    return sorted(load_index().values(), key=lambda e: e.createdAt, reverse=True)


def _make_id(name: str) -> str:
    return hashlib.sha1(f"{name}-{time.time()}".encode()).hexdigest()[:10]


# --------------------------------------------------------------------------- #
# Summary extraction (defensive against missing fields)                       #
# --------------------------------------------------------------------------- #
def _get(d: dict, *path, default=None):
    cur: object = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _summarize(
    rid: str,
    report: dict,
    name: str,
    audio_file: str | None,
    *,
    file_hash: str | None = None,
    created_at: float | None = None,
) -> HistoryEntry:
    return HistoryEntry(
        id=rid,
        name=name,
        createdAt=created_at if created_at is not None else time.time(),
        durationSec=float(_get(report, "info", "durationSec", default=0.0) or 0.0),
        sampleRate=int(_get(report, "info", "sampleRate", default=0) or 0),
        channels=int(_get(report, "info", "channels", default=0) or 0),
        bpm=float(_get(report, "musical", "bpm", default=0.0) or 0.0),
        keyNotation=str(_get(report, "musical", "keyNotation", default="") or ""),
        camelot=str(_get(report, "musical", "camelot", default="") or ""),
        integratedLufs=float(_get(report, "loudness", "integratedLufs", default=0.0) or 0.0),
        overallScore=float(_get(report, "quality", "overallScore", default=0.0) or 0.0),
        grade=str(_get(report, "quality", "grade", default="") or ""),
        audioFile=audio_file,
        narrative=str(_get(report, "narrative", default="") or ""),
        fileHash=file_hash,
    )


def _hash_file(path: Path) -> str | None:
    """sha256 of a file's raw bytes, streamed in chunks. None on read error."""
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        _LOG.exception("Could not hash audio for dedupe: %s", path)
        return None


def _find_by_hash(raw: dict[str, dict], file_hash: str) -> str | None:
    """Return the id of an existing record with the same content hash, if any."""
    for rid, d in raw.items():
        if d.get("fileHash") == file_hash:
            return rid
    return None


# --------------------------------------------------------------------------- #
# Save / get / delete                                                         #
# --------------------------------------------------------------------------- #
def save_result(
    report: dict,
    *,
    name: str | None = None,
    source_path: str | Path | None = None,
    keep_audio: bool = True,
) -> HistoryEntry:
    """Persist a full report dict (+ optional audio) and index its summary.

    Content-hash dedupe: if a record with the same audio content hash already
    exists, it is replaced in place (same id, refreshed report + audio +
    timestamp) instead of creating a duplicate. So re-uploading the same file
    updates the one saved record rather than piling up copies.
    """
    display = name or str(_get(report, "info", "filename", default="Untitled"))

    # Hash the uploaded audio bytes (the dedupe key) before we touch anything.
    file_hash: str | None = None
    if source_path is not None:
        sp = Path(source_path)
        if sp.exists():
            file_hash = _hash_file(sp)

    raw = _load_raw()
    existing = raw.get(_find_by_hash(raw, file_hash)) if file_hash else None
    # Reuse the existing id on a content match so we overwrite in place.
    rid = str(existing["id"]) if existing else _make_id(display)
    # Preserve a user-chosen name across re-analysis of the same file.
    if existing and not name:
        display = str(existing.get("name") or display)

    audio_file: str | None = None
    if keep_audio and source_path is not None:
        src = Path(source_path)
        if src.exists() and src.suffix.lower() in _AUDIO_EXTS:
            audio_dir = history_dir() / "audio"
            # Drop any prior audio for this id (e.g. a different extension) so a
            # replaced record never leaves an orphaned file behind.
            for old in audio_dir.glob(f"{rid}.*"):
                old.unlink(missing_ok=True)
            dest = audio_dir / f"{rid}{src.suffix.lower()}"
            try:
                shutil.copy2(src, dest)
                audio_file = dest.name
            except OSError:
                _LOG.exception("Failed to copy audio into history: %s -> %s", src, dest)
                audio_file = None
    # On a replace where no fresh audio was written, keep the prior copy.
    if audio_file is None and existing:
        audio_file = existing.get("audioFile")

    _report_path(rid).write_text(json.dumps(report))

    entry = _summarize(rid, report, display, audio_file, file_hash=file_hash)
    raw[rid] = asdict(entry)
    _save_raw(raw)
    return entry


def autosave_result(
    report: dict,
    *,
    name: str | None = None,
    source_path: str | Path | None = None,
) -> HistoryEntry | None:
    """Persist a finished FAST-analysis report to history (best-effort, logged).

    Shared by both analysis entry points — the synchronous ``POST /api/analyze``
    handler and the async job path (:meth:`app.jobs.JobManager._run`) — so a
    track is saved identically regardless of which path produced it. A
    history-write failure must never break the analysis response/job result, but
    it is LOGGED rather than silently swallowed. Content-hash dedupe in
    :func:`save_result` keeps re-uploading the same bytes from piling up copies.

    Only the FAST report belongs here; deep-pass runs have their own content-hash
    cache and must not be saved as history entries.
    """
    try:
        return save_result(
            report,
            name=name or str(_get(report, "info", "filename", default="Untitled")),
            source_path=source_path,
        )
    except Exception:  # noqa: BLE001 - history is a convenience, not the critical path
        _LOG.exception("Auto-save to history failed for %s", source_path)
        return None


def get_report(rid: str) -> dict | None:
    """Return the full saved report dict, or None if missing.

    Cache invalidation: if the stored report's ``analysisVersion`` differs from
    the current analysis code (:data:`app.analysis.analyzer.ANALYSIS_VERSION`)
    and the original audio is still cached, the report is recomputed against the
    current code, re-cached (report + index summary), and the fresh report
    returned. A matching version is returned as-is without recomputing. If the
    audio is gone we fall back to returning the stale report rather than failing.
    """
    p = _report_path(rid)
    if not p.exists():
        return None
    try:
        report = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None

    refreshed = _refresh_if_stale(rid, report)
    return refreshed if refreshed is not None else report


def cached_analysis_version(rid: str) -> int | None:
    """Stored ``analysisVersion`` of a saved report, or ``None`` if unreadable.

    Read-only and side-effect-free — it NEVER recomputes (unlike
    :func:`get_report`). The background reprocessor uses it to decide fast-layer
    staleness without paying for a recompute. A report missing the field is
    reported as version 0 (which a current code base then treats as stale,
    matching :func:`_refresh_if_stale`); a missing/unreadable report yields
    ``None`` so the caller can skip it (there is nothing to recompute from).
    """
    p = _report_path(rid)
    if not p.exists():
        return None
    try:
        report = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(report, dict):
        return None
    return int(report.get("analysisVersion", 0) or 0)


def _reuse_ai_text(payload: dict, prior: dict | None) -> None:
    """Splice previously-saved LLM-authored text into a fresh deterministic
    recompute, so a passive recall never regenerates (pays for) AI prose.

    Carries over the ``narrative`` and any optional story ``journey`` block. When
    the prior report has no such text, the deterministic draft is kept as-is — we
    never call the LLM to fill it.
    """
    if not prior:
        return
    prior_narrative = prior.get("narrative")
    if isinstance(prior_narrative, str) and prior_narrative.strip():
        payload["narrative"] = prior_narrative
    prior_story = prior.get("story")
    if isinstance(prior_story, dict) and prior_story:
        payload["story"] = prior_story


def _refresh_if_stale(rid: str, report: dict) -> dict | None:
    """Recompute + re-cache a stale saved report; return the fresh dict or None.

    Returns ``None`` when the report is already current or cannot be recomputed
    (no cached audio / analysis failure), so the caller keeps the stored report.
    """
    from .analysis.analyzer import ANALYSIS_VERSION, analyze_file  # local: avoid cycles

    if isinstance(report, dict) and report.get("analysisVersion") == ANALYSIS_VERSION:
        return None

    audio = audio_path(rid)
    if audio is None:
        return None  # nothing to recompute from; serve the stale report as-is

    raw = _load_raw()
    existing = raw.get(rid, {})
    display = str(existing.get("name") or _get(report, "info", "filename", default=audio.stem))
    try:
        # Recalling a saved result is passive: recompute the deterministic
        # analysis with the LLM DISABLED (no paid call) and reuse the saved AI
        # narrative, so a recall never incurs a new paid LLM call.
        fresh = analyze_file(audio, display_name=display, use_llm=False)
    except Exception:  # noqa: BLE001 - recompute must never break recall
        _LOG.exception("Failed to recompute stale saved report %s", rid)
        return None

    payload = fresh.model_dump(mode="json")
    _reuse_ai_text(payload, report)

    try:
        _report_path(rid).write_text(json.dumps(payload))
        # Refresh the lightweight index summary in place (score/lufs/etc. may
        # change), preserving the record's identity, name, audio, and timestamp.
        if rid in raw:
            entry = _summarize(
                rid,
                payload,
                display,
                existing.get("audioFile"),
                file_hash=existing.get("fileHash"),
                created_at=existing.get("createdAt"),
            )
            raw[rid] = asdict(entry)
            _save_raw(raw)
    except OSError:
        _LOG.exception("Failed to re-cache recomputed saved report %s", rid)
    return payload


def rename_result(rid: str, name: str) -> bool:
    raw = _load_raw()
    if rid not in raw:
        return False
    raw[rid]["name"] = name
    _save_raw(raw)
    return True


def delete_result(rid: str) -> bool:
    raw = _load_raw()
    entry = raw.pop(rid, None)
    if entry is None:
        return False
    audio = entry.get("audioFile")
    if audio:
        try:
            (history_dir() / "audio" / audio).unlink(missing_ok=True)
        except OSError:
            pass
    try:
        _report_path(rid).unlink(missing_ok=True)
    except OSError:
        pass
    _save_raw(raw)
    return True


def audio_path(rid: str) -> Path | None:
    entry = load_index().get(rid)
    if entry is None or not entry.audioFile:
        return None
    p = history_dir() / "audio" / entry.audioFile
    return p if p.exists() else None
