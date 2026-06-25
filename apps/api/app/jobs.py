"""In-memory async job manager for long-running analyses.

Suitable for a single-process dev/prod server. For horizontal scaling this would
be swapped for a real queue (e.g. Redis/RQ/Celery), but the API contract stays
the same.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import history, job_store
from .analysis.analyzer import analyze_file
from .analysis.deep_analysis import content_hash
from .schema import DeepJobState, JobState

# Prune terminal job records older than this on startup so the on-disk registry
# never grows unbounded across many restarts.
_JOB_TTL_SEC = 24 * 60 * 60

# Message used when a job that was still running is found in the durable
# registry after a process restart. Surfacing it as a terminal "error" (rather
# than a phantom forever-"running" job) keeps the client's existing
# job-failed/transient handling working: it simply starts a fresh job.
_INTERRUPTED_MSG = (
    "The analysis engine restarted before this job finished — resubmit the track."
)
_EXPIRED_MSG = (
    "This job's result is no longer available — resubmit the track."
)


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._jobs: dict[str, JobState] = {}
        # Persistable extras that don't live on JobState (filename, content hash,
        # the history id the result is recallable from, and timestamps).
        self._meta: dict[str, dict] = {}
        self._deep_jobs: dict[str, DeepJobState] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        # The deep pass is heavy (Demucs + CLAP, minutes) and memory-hungry, so
        # it runs on its own single-worker pool: deep jobs queue behind each
        # other instead of contending with (and starving) the fast analyses.
        self._deep_executor = ThreadPoolExecutor(max_workers=1)
        # Restore any jobs that survived a previous process so the frontend can
        # still poll an id submitted before a `--reload` restart.
        self._rehydrate()

    # ----------------------------------------------------------------------- #
    # Durable registry: persistence + restart rehydration                     #
    # ----------------------------------------------------------------------- #
    def _persist_locked(self, job_id: str) -> None:
        """Write the current state of ``job_id`` to the durable registry.

        Caller MUST hold ``self._lock``. The heavy result payload is NOT stored —
        only a ``resultId`` pointing at the recallable history entry.
        """
        state = self._jobs.get(job_id)
        if state is None:
            return
        meta = self._meta.get(job_id, {})
        job_store.save(
            {
                "jobId": job_id,
                "status": state.status,
                "progress": state.progress,
                "stage": state.stage,
                "error": state.error,
                "filename": meta.get("filename"),
                "fileHash": meta.get("fileHash"),
                "resultId": meta.get("resultId"),
                "createdAt": meta.get("createdAt"),
            }
        )

    def _rehydrate(self) -> None:
        """Restore persisted jobs from disk after a process restart.

        A job persisted as still-running (queued/processing) when the old
        process died is restored as a terminal recoverable "error" — never a
        phantom forever-"running" — and its corrected state is written back.
        Finished ("done") jobs are restored with their result loaded lazily from
        history on the next poll (see :meth:`get`).
        """
        job_store.prune_terminal(_JOB_TTL_SEC)
        for rec in job_store.load_all():
            # The background reprocessor shares this durable registry but tags
            # its records with ``kind == "reprocess"``; they are owned by
            # ``app.reprocess`` and must not be rehydrated as fast-analysis jobs.
            if rec.get("kind") == "reprocess":
                continue
            job_id = str(rec.get("jobId"))
            status = rec.get("status")
            stage = rec.get("stage") or ""
            error = rec.get("error")
            progress = float(rec.get("progress") or 0.0)
            interrupted = status in ("queued", "processing")
            if interrupted:
                status, stage, error, progress = "error", "interrupted", _INTERRUPTED_MSG, 0.0
            self._meta[job_id] = {
                "filename": rec.get("filename"),
                "fileHash": rec.get("fileHash"),
                "resultId": rec.get("resultId"),
                "createdAt": rec.get("createdAt"),
            }
            self._jobs[job_id] = JobState(
                jobId=job_id,
                status=status,
                progress=progress,
                stage=stage,
                error=error,
            )
            if interrupted:
                # Persist the corrected terminal state so a second restart keeps it.
                with self._lock:
                    self._persist_locked(job_id)

    def _load_result(self, result_id: str | None):
        """Recall a finished job's report from history, or None if unavailable."""
        if not result_id:
            return None
        from .schema import AnalysisReport  # local: avoid a heavy import at module load

        payload = history.get_report(result_id)
        if payload is None:
            return None
        try:
            return AnalysisReport.model_validate(payload)
        except Exception:  # noqa: BLE001 - a stale/incompatible cache must not wedge polling
            return None

    def submit(
        self, path: Path, *, display_name: str | None = None, cleanup: bool = True
    ) -> JobState:
        job_id = uuid.uuid4().hex
        state = JobState(jobId=job_id, status="queued", progress=0.0, stage="queued")
        with self._lock:
            self._jobs[job_id] = state
            self._meta[job_id] = {
                "filename": display_name,
                "fileHash": None,
                "resultId": None,
                "createdAt": time.time(),
            }
            self._persist_locked(job_id)
        self._executor.submit(self._run, job_id, path, display_name, cleanup)
        return state

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            # A rehydrated "done" job carries no in-memory result; recall it from
            # history on demand so a completed job stays retrievable across a
            # restart. If the result is gone (e.g. history was pruned), downgrade
            # to a recoverable terminal state so the client resubmits cleanly.
            if state.status == "done" and state.result is None:
                result = self._load_result(self._meta.get(job_id, {}).get("resultId"))
                if result is not None:
                    state = state.model_copy(update={"result": result})
                else:
                    state = state.model_copy(
                        update={"status": "error", "stage": "expired", "error": _EXPIRED_MSG}
                    )
                self._jobs[job_id] = state
                self._persist_locked(job_id)
            return state

    def _set_meta(self, job_id: str, **fields) -> None:
        with self._lock:
            meta = self._meta.get(job_id)
            if meta is not None:
                meta.update(fields)

    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            self._jobs[job_id] = state.model_copy(update=fields)
            self._persist_locked(job_id)

    def _run(
        self, job_id: str, path: Path, display_name: str | None, cleanup: bool
    ) -> None:
        self._update(job_id, status="processing", stage="starting")

        def on_progress(fraction: float, stage: str) -> None:
            self._update(job_id, progress=round(fraction, 3), stage=stage)

        try:
            report = analyze_file(path, display_name=display_name, progress=on_progress)
            # Expose the source-audio content hash (the same key history/deep use)
            # so the UI can probe the deep cache for this freshly-analyzed track.
            report.fileHash = content_hash(path)
            # Persist the FAST result to the recallable history, mirroring the
            # synchronous ``/api/analyze`` path. This MUST run before the temp
            # upload is unlinked in ``finally`` below, because
            # ``history.save_result`` copies the audio from ``path``. Best-effort
            # and logged (never silently swallowed); content-hash dedupe prevents
            # double-saving the same bytes. NOTE: this is the FAST path only —
            # ``_run_deep`` deliberately does NOT save here (deep has its own
            # content-hash cache), so deep-job runs never become history entries.
            entry = history.autosave_result(
                report.model_dump(mode="json"),
                name=display_name,
                source_path=path,
            )
            # Point the durable record at the recallable history entry (and stamp
            # the content hash) rather than persisting the heavy report payload,
            # so a restart can rehydrate the result from history on the next poll.
            self._set_meta(
                job_id,
                fileHash=report.fileHash,
                resultId=entry.id if entry else None,
            )
            self._update(
                job_id, status="done", progress=1.0, stage="done", result=report
            )
        except Exception as exc:  # noqa: BLE001 - surface any failure to the client
            self._update(
                job_id,
                status="error",
                stage="error",
                error=f"{exc}\n{traceback.format_exc()}",
            )
        finally:
            if cleanup:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    # ----------------------------------------------------------------------- #
    # Deep ML analysis (opt-in, heavy background pass)                        #
    # ----------------------------------------------------------------------- #
    def submit_deep(
        self,
        path: Path,
        *,
        display_name: str | None = None,
        use_llm: bool = False,
        file_hash: str | None = None,
        force: bool = False,
        cleanup: bool = True,
    ) -> DeepJobState:
        """Queue a deep-analysis job (stems + story + cohesion + embeddings).

        ``force`` recomputes even when a current cached result exists (overwriting
        the cache). ``cleanup`` deletes ``path`` when the job finishes; pass
        ``False`` for server-stored audio (history / reference library) that must
        survive the run.
        """
        job_id = uuid.uuid4().hex
        state = DeepJobState(
            jobId=job_id, status="queued", progress=0.0, stage="queued", fileHash=file_hash
        )
        with self._lock:
            self._deep_jobs[job_id] = state
        self._deep_executor.submit(
            self._run_deep, job_id, path, display_name, use_llm, file_hash, force, cleanup
        )
        return state

    def get_deep(self, job_id: str) -> DeepJobState | None:
        with self._lock:
            return self._deep_jobs.get(job_id)

    def _update_deep(self, job_id: str, **fields) -> None:
        with self._lock:
            state = self._deep_jobs.get(job_id)
            if state is None:
                return
            self._deep_jobs[job_id] = state.model_copy(update=fields)

    def _run_deep(
        self,
        job_id: str,
        path: Path,
        display_name: str | None,
        use_llm: bool,
        file_hash: str | None,
        force: bool,
        cleanup: bool,
    ) -> None:
        # Imported lazily so the heavy ML stack is only touched when a deep job
        # actually runs (and never on the fast path / at import time).
        from .analysis.deep_analysis import run_deep_analysis

        self._update_deep(job_id, status="processing", stage="starting")

        def on_progress(fraction: float, stage: str) -> None:
            self._update_deep(job_id, progress=round(fraction, 3), stage=stage)

        try:
            report = run_deep_analysis(
                path,
                display_name=display_name,
                use_llm=use_llm,
                progress=on_progress,
                file_hash=file_hash,
                force=force,
            )
            self._update_deep(
                job_id,
                status="done",
                progress=1.0,
                stage="done",
                result=report,
                fileHash=report.fileHash,
            )
        except Exception as exc:  # noqa: BLE001 - surface any failure to the client
            self._update_deep(
                job_id,
                status="error",
                stage="error",
                error=f"{exc}\n{traceback.format_exc()}",
            )
        finally:
            if cleanup:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


job_manager = JobManager()
