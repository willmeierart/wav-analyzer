"""Durability of the async job store across a (simulated) process restart.

Reproduces the bug the durable registry fixes: under ``uvicorn --reload`` a
backend edit restarts the process and wipes the in-memory job dict, so a job id
the frontend is polling vanishes. These tests stand up a JobManager, then build
a SECOND one against the same on-disk registry to simulate the restart.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import soundfile as sf

from app import job_store
from app.jobs import JobManager
from app.schema import AnalysisReport
from tests.make_fixture import SR, build_track


@pytest.fixture()
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the job registry + history at per-test temp dirs."""
    monkeypatch.setenv("WAV_ANALYZER_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setenv("WAV_ANALYZER_HISTORY", str(tmp_path / "history"))
    return tmp_path


@pytest.fixture()
def short_wav(tmp_path: Path) -> Path:
    path = tmp_path / "track.wav"
    sf.write(str(path), build_track(12.0), SR, subtype="PCM_24")
    return path


def _wait_done(mgr: JobManager, job_id: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = mgr.get(job_id)
        assert state is not None
        if state.status in ("done", "error"):
            return
        time.sleep(0.2)
    raise AssertionError("job did not finish in time")


def test_completed_job_survives_restart(isolated_dirs: Path, short_wav: Path) -> None:
    """A finished job's result is still retrievable from a fresh manager."""
    mgr = JobManager()
    # Keep the source audio (cleanup=False) the way server-stored audio would be;
    # the result is what we care about and it is saved to history regardless.
    state = mgr.submit(short_wav, display_name="track.wav", cleanup=False)
    _wait_done(mgr, state.jobId)
    assert mgr.get(state.jobId).status == "done"

    # Simulate the uvicorn --reload restart: a brand-new manager reads the same
    # on-disk registry. The completed job must still resolve, with its result
    # rehydrated from history (not duplicated in the registry).
    restarted = JobManager()
    recovered = restarted.get(state.jobId)
    assert recovered is not None
    assert recovered.status == "done"
    assert isinstance(recovered.result, AnalysisReport)
    assert recovered.result.quality.overallScore >= 0


def test_inflight_job_rehydrates_to_recoverable_error(isolated_dirs: Path) -> None:
    """A job persisted as still-running becomes a terminal recoverable error."""
    job_store.save(
        {"jobId": "stuck", "status": "processing", "progress": 0.4, "stage": "starting"}
    )
    restarted = JobManager()
    recovered = restarted.get("stuck")
    assert recovered is not None
    # Never a phantom forever-"running": a terminal status the client can act on.
    assert recovered.status == "error"
    assert recovered.error  # carries a clear, resubmit-friendly message


def test_done_job_with_missing_result_recovers(isolated_dirs: Path) -> None:
    """A done record whose history result is gone downgrades to recoverable."""
    job_store.save(
        {"jobId": "gone", "status": "done", "progress": 1.0, "resultId": "nope"}
    )
    restarted = JobManager()
    recovered = restarted.get("gone")
    assert recovered is not None
    assert recovered.status == "error"
    assert recovered.result is None


def test_unknown_job_id_is_none(isolated_dirs: Path) -> None:
    """A truly-unknown id stays None so the endpoint keeps returning 404."""
    mgr = JobManager()
    assert mgr.get("does-not-exist") is None


def test_prune_drops_old_terminal_records(isolated_dirs: Path) -> None:
    job_store.save({"jobId": "old", "status": "done", "progress": 1.0})
    # Backdate it well past the TTL.
    path = job_store.jobs_dir() / "old.json"
    import json

    rec = json.loads(path.read_text())
    rec["updatedAt"] = time.time() - 10_000
    path.write_text(json.dumps(rec))

    assert job_store.prune_terminal(3600) == 1
    assert not path.exists()
