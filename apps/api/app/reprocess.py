"""Automatic background reprocessing of stored tracks on version bumps.

When ``ANALYSIS_VERSION`` (fast layer) or ``DEEP_ANALYSIS_VERSION`` (deep layer)
is published, every previously-stored track's cached result becomes stale. The
existing behaviour recomputes a stale result LAZILY when the user next opens the
track (see :func:`app.history.get_report` and
:func:`app.analysis.reference_library.full_report`), so the user waits per-track.

This module proactively refreshes ALL stored tracks in the background so opening
any track is instant. It is deliberately conservative and read-only against the
analysis engines — it only calls their EXISTING, LLM-FREE recompute paths:

- Staleness is decided PER LAYER and SEPARATELY: a record's cached
  ``analysisVersion`` vs the current :data:`ANALYSIS_VERSION` (fast) and its
  cached ``deepAnalysisVersion`` vs the current :data:`DEEP_ANALYSIS_VERSION`
  (deep). Only the stale layer(s) are recomputed; up-to-date layers are skipped.
- The deep layer is only refreshed for tracks that ALREADY have a (now-stale)
  deep cache — we never spin up brand-new Demucs/CLAP runs for tracks that were
  never deep-analyzed (that would peg the machine for no reason).
- Resumability + idempotency come for free from the version-gated caches: once a
  layer is recomputed it is re-cached at the current version, so a re-scan (e.g.
  after a restart) simply doesn't see it as stale anymore. Completed work is
  never repeated; a restart resumes only the remaining stale set.
- Throttling: a single background driver thread runs OFF the request path so the
  server accepts requests immediately. The cheap fast layer runs first with a
  small thread pool (concurrency 2); the heavy deep layer then grinds through
  SEQUENTIALLY (concurrency 1) on the shared single-worker deep executor, so a
  user-triggered deep job and a reprocess deep job for the same track can never
  run twice at once (they serialize, and the second sees a fresh cache).

The durable :mod:`app.job_store` is reused to record each reprocess item's
lifecycle (tagged ``kind == "reprocess"`` so :class:`app.jobs.JobManager` skips
them), giving cross-restart visibility that mirrors the fast-analysis jobs.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import history, job_store
from .analysis import reference_library as ref_lib
from .analysis.analyzer import ANALYSIS_VERSION
from .analysis.deep_analysis import (
    DEEP_ANALYSIS_VERSION,
    cached_deep_result,
    cached_deep_version,
    content_hash,
)

_LOG = logging.getLogger(__name__)

# Discriminator stamped on this module's records in the shared durable registry.
_KIND = "reprocess"

# How long to wait for a single deep job before giving up polling (a Demucs +
# CLAP pass is ~1-2 min/track; this is a generous ceiling so a wedged job never
# stalls the driver thread forever).
_DEEP_WAIT_TIMEOUT_SEC = 30 * 60
_DEEP_POLL_SEC = 1.0


@dataclass(frozen=True)
class WorkItem:
    """One stale (target, layer) unit of work to recompute."""

    target: str  # "history" | "reference"
    target_id: str
    layer: str  # "fast" | "deep"
    name: str = ""

    @property
    def key(self) -> str:
        return f"{self.target}:{self.target_id}:{self.layer}"


class Reprocessor:
    """Scans stored tracks for per-layer staleness and refreshes them in bg."""

    def __init__(self, *, fast_workers: int = 2) -> None:
        self._fast_workers = max(1, fast_workers)
        self._lock = threading.Lock()
        self._driver: threading.Thread | None = None
        self._running = False
        self._total = 0
        self._done = 0
        self._inflight: set[str] = set()
        self._last_error: str | None = None

    # ----------------------------------------------------------------------- #
    # Staleness scan (READ-ONLY, never recomputes)                            #
    # ----------------------------------------------------------------------- #
    def _history_hash(self, rid: str, file_hash: str | None) -> str | None:
        """Deep-cache key for a history track (its stored hash, or hash audio)."""
        if file_hash:
            return file_hash
        audio = history.audio_path(rid)
        return content_hash(audio) if audio is not None else None

    def scan(self) -> list[WorkItem]:
        """Enumerate stale (target, layer) work across history + references.

        Pure and side-effect-free: reads only cached versions, never recomputes.
        Re-running it is idempotent — once a layer is recomputed and re-cached at
        the current version it no longer appears here.
        """
        items: list[WorkItem] = []

        for entry in history.list_results():
            rid = entry.id
            fv = history.cached_analysis_version(rid)
            if fv is not None and fv != ANALYSIS_VERSION:
                items.append(WorkItem("history", rid, "fast", entry.name))
            fh = self._history_hash(rid, entry.fileHash)
            dv = cached_deep_version(fh)
            if dv is not None and dv != DEEP_ANALYSIS_VERSION:
                items.append(WorkItem("history", rid, "deep", entry.name))

        for ref in ref_lib.list_references():
            rid = ref.id
            fv = ref_lib.cached_analysis_version(rid)
            if fv is not None and fv != ANALYSIS_VERSION:
                items.append(WorkItem("reference", rid, "fast", ref.name))
            audio = ref_lib.audio_path(rid)
            fh = content_hash(audio) if audio is not None else None
            dv = cached_deep_version(fh)
            if dv is not None and dv != DEEP_ANALYSIS_VERSION:
                items.append(WorkItem("reference", rid, "deep", ref.name))

        return items

    # ----------------------------------------------------------------------- #
    # Public control surface                                                  #
    # ----------------------------------------------------------------------- #
    def start(self, *, dry_run: bool = False) -> dict:
        """Scan and (unless already running) kick off a background refresh pass.

        Non-blocking: spawns a daemon driver thread and returns immediately, so
        startup / the triggering request is never blocked. Idempotent: a call
        while a pass is already running just returns the current status (it does
        NOT launch a second, duplicating pass). ``dry_run`` reports what WOULD be
        enqueued without touching state or the durable store.
        """
        with self._lock:
            if self._running:
                return self._status_locked()

            items = self.scan()

            if dry_run:
                base = self._status_locked()
                base.update(
                    {
                        "total": len(items),
                        "done": 0,
                        "remaining": len(items),
                        "inFlight": 0,
                        "running": False,
                    }
                )
                return base

            self._persist_queue(items)
            self._total = len(items)
            self._done = 0
            self._inflight = set()
            self._last_error = None

            if not items:
                self._running = False
                return self._status_locked()

            self._running = True
            self._driver = threading.Thread(
                target=self._drive, args=(items,), name="reprocessor", daemon=True
            )
            self._driver.start()
            return self._status_locked()

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict:
        return {
            "total": self._total,
            "done": self._done,
            "remaining": max(self._total - self._done, 0),
            "inFlight": len(self._inflight),
            "running": self._running,
            "currentVersionAnalysis": ANALYSIS_VERSION,
            "currentVersionDeep": DEEP_ANALYSIS_VERSION,
            "lastError": self._last_error,
        }

    # ----------------------------------------------------------------------- #
    # Background driver: fast layer first (pool), then deep (sequential)       #
    # ----------------------------------------------------------------------- #
    def _drive(self, items: list[WorkItem]) -> None:
        try:
            fast = [i for i in items if i.layer == "fast"]
            deep = [i for i in items if i.layer == "deep"]
            # Cheap fast layer first, small concurrency: most tracks go fresh fast.
            if fast:
                with ThreadPoolExecutor(
                    max_workers=self._fast_workers, thread_name_prefix="reproc-fast"
                ) as ex:
                    # list() forces completion; _do_item swallows its own errors.
                    list(ex.map(self._do_item, fast))
            # Heavy deep layer last, strictly sequential (concurrency 1).
            for item in deep:
                self._do_item(item)
        finally:
            with self._lock:
                self._running = False

    def _do_item(self, item: WorkItem) -> None:
        with self._lock:
            self._inflight.add(item.key)
        self._persist(item, "processing")
        try:
            if item.layer == "fast":
                self._recompute_fast(item)
            else:
                self._recompute_deep(item)
            self._persist(item, "done")
        except Exception as exc:  # noqa: BLE001 - one bad track must not stop the pass
            _LOG.exception("Reprocess failed for %s", item.key)
            with self._lock:
                self._last_error = f"{item.key}: {exc}"
            self._persist(item, "error", error=str(exc))
        finally:
            with self._lock:
                self._inflight.discard(item.key)
                self._done += 1

    def _recompute_fast(self, item: WorkItem) -> None:
        """Refresh the fast layer via the EXISTING LLM-free recompute path.

        Both helpers recompute-if-stale + re-cache deterministically with the
        LLM disabled (preserving any cached narrative), so this incurs zero token
        cost and is the exact same path the lazy on-open recompute uses.
        """
        if item.target == "history":
            history.get_report(item.target_id)
        else:
            ref_lib.full_report(item.target_id)

    def _recompute_deep(self, item: WorkItem) -> None:
        """Refresh a stale deep cache via the shared single-worker deep executor.

        Routing through :meth:`app.jobs.JobManager.submit_deep` (concurrency 1)
        means a reprocess deep job and a user-triggered deep job for the same
        track serialize on the same worker rather than computing twice. ``force``
        is left off, so if the cache already turned fresh (e.g. the user just ran
        it) the job returns instantly.
        """
        # Imported lazily so the heavy ML stack is never pulled in at import time
        # (and so a deep-free corpus never loads torch on startup).
        from .jobs import job_manager

        audio = (
            history.audio_path(item.target_id)
            if item.target == "history"
            else ref_lib.audio_path(item.target_id)
        )
        if audio is None:
            _LOG.warning("No stored audio to reprocess deep layer for %s", item.key)
            return
        fh = content_hash(audio)
        if fh and cached_deep_result(fh) is not None:
            # Already fresh (raced with an on-open deep run) — dedupe, skip.
            return
        state = job_manager.submit_deep(
            audio,
            display_name=item.name,
            use_llm=False,
            file_hash=fh,
            force=False,
            cleanup=False,  # server-stored audio must survive the run
        )
        self._wait_deep(job_manager, state.jobId)

    def _wait_deep(self, job_manager, job_id: str) -> None:
        """Block the (background) driver until a deep job reaches a terminal state."""
        deadline = time.time() + _DEEP_WAIT_TIMEOUT_SEC
        while time.time() < deadline:
            state = job_manager.get_deep(job_id)
            if state is None or state.status in ("done", "error"):
                return
            time.sleep(_DEEP_POLL_SEC)
        _LOG.warning("Deep reprocess job %s did not finish within the timeout", job_id)

    # ----------------------------------------------------------------------- #
    # Durable registry integration (kind == "reprocess")                      #
    # ----------------------------------------------------------------------- #
    def _persist(self, item: WorkItem, status: str, *, error: str | None = None) -> None:
        try:
            job_store.save(
                {
                    "jobId": f"reprocess:{item.key}",
                    "kind": _KIND,
                    "status": status,
                    "target": item.target,
                    "targetId": item.target_id,
                    "layer": item.layer,
                    "name": item.name,
                    "error": error,
                }
            )
        except Exception:  # noqa: BLE001 - durability is best-effort, never fatal
            _LOG.exception("Failed to persist reprocess record %s", item.key)

    def _persist_queue(self, items: list[WorkItem]) -> None:
        # The fresh scan (backed by the version-gated caches) is the source of
        # truth, so clear any prior reprocess records before enqueuing the
        # current stale set. This keeps the registry from accumulating phantom
        # items across restarts and keeps a re-scan idempotent.
        self.clear_records()
        for item in items:
            self._persist(item, "queued")

    @staticmethod
    def clear_records() -> int:
        """Delete this module's records from the shared durable registry."""
        cleared = 0
        for rec in job_store.load_all():
            if rec.get("kind") == _KIND:
                job_store.delete(str(rec.get("jobId")))
                cleared += 1
        return cleared


# Module-global singleton, mirroring ``app.jobs.job_manager``.
reprocessor = Reprocessor()
