"""Durable on-disk registry for async analysis jobs.

The fast-analysis :class:`app.jobs.JobManager` keeps live jobs in an in-process
dict. Under ``uvicorn --reload`` any backend edit restarts the process and wipes
that dict, so the frontend (which polls ``GET /api/jobs/{id}``) suddenly 404s a
job id the new process never heard of — which broke multi-file uploads
mid-batch.

This module is the durable SERVER-side fix: a tiny JSON-per-job registry so a
job's state survives a restart. It deliberately mirrors :mod:`app.history`:

- Plain JSON on disk, no database, one small file per job
  (``jobs_registry/<jobId>.json``).
- Atomic writes (tmp file + ``os.replace``) so a crash mid-write never leaves a
  half-written record.
- Decoupled from the Pydantic schema: it stores/returns plain ``dict`` records
  so the registry stays stable as the schema evolves and there is no import
  cycle with :mod:`app.jobs`.
- Best-effort, LOGGED-not-swallowed errors: a registry failure must never break
  the live analysis path, but it is logged rather than silently dropped.

It intentionally does NOT store the heavy ``AnalysisReport`` payload: a finished
job's result is already saved to the recallable history (keyed by content
hash), so a record only points at it via ``resultId`` and the manager rehydrates
the report from history on demand.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

_LOG = logging.getLogger(__name__)

# Jobs in these states are finished and safe to prune once they age out.
_TERMINAL = {"done", "error"}


def jobs_dir() -> Path:
    """Directory holding the per-job registry files (override via env var)."""
    env = os.environ.get("WAV_ANALYZER_JOBS")
    base = Path(env) if env else Path(__file__).resolve().parents[1] / "jobs_registry"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _record_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.json"


def save(record: dict) -> None:
    """Atomically persist one job record (best-effort, logged on failure).

    ``record`` must carry a ``jobId``; an ``updatedAt`` timestamp is stamped on
    every write so the TTL prune can age records out.
    """
    job_id = record.get("jobId")
    if not job_id:
        return
    record = {**record, "updatedAt": time.time()}
    try:
        path = _record_path(job_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, path)
    except OSError:
        _LOG.exception("Failed to persist job record %s", job_id)


def load_all() -> list[dict]:
    """Return every persisted job record (skipping any unreadable file)."""
    out: list[dict] = []
    for path in jobs_dir().glob("*.json"):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            _LOG.exception("Skipping unreadable job record %s", path)
            continue
        if isinstance(data, dict) and data.get("jobId"):
            out.append(data)
    return out


def delete(job_id: str) -> None:
    """Remove a job record from disk (best-effort)."""
    try:
        _record_path(job_id).unlink(missing_ok=True)
    except OSError:
        _LOG.exception("Failed to delete job record %s", job_id)


def prune_terminal(max_age_sec: float) -> int:
    """Delete terminal (done/error) records older than ``max_age_sec``.

    Keeps the on-disk registry from growing unbounded. In-flight (queued/
    processing) records are never pruned here — the manager rehydrates them to a
    terminal recoverable state on startup first. Returns the number pruned.
    """
    cutoff = time.time() - max_age_sec
    pruned = 0
    for rec in load_all():
        if rec.get("status") in _TERMINAL and float(rec.get("updatedAt", 0.0)) < cutoff:
            delete(str(rec["jobId"]))
            pruned += 1
    return pruned
