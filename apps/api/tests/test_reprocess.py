"""Background reprocessor: per-layer staleness, idempotency, non-blocking enqueue.

These tests are fully hermetic and FAST: they never run a real analysis or a
real deep (Demucs/CLAP) pass. They stand up tiny on-disk records with chosen
cached versions and assert the scanner detects exactly the stale layer(s), and
that the driver enqueues work through the existing LLM-free recompute paths
(mocked) without blocking, and is idempotent on a re-scan.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import soundfile as sf

from app import history
from app.analysis import reference_library as ref_lib
from app.analysis.analyzer import ANALYSIS_VERSION
from app.analysis.deep_analysis import DEEP_ANALYSIS_VERSION, _cache_path
from app.reprocess import Reprocessor

SR = 8000


@pytest.fixture()
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point history / reference / deep-cache / jobs dirs at per-test temp dirs."""
    monkeypatch.setenv("WAV_ANALYZER_HISTORY", str(tmp_path / "history"))
    monkeypatch.setenv("WAV_ANALYZER_REF_LIB", str(tmp_path / "ref_lib"))
    monkeypatch.setenv("WAV_ANALYZER_DEEP_CACHE", str(tmp_path / "deep_cache"))
    monkeypatch.setenv("WAV_ANALYZER_JOBS", str(tmp_path / "jobs"))
    return tmp_path


def _tiny_wav(path: Path) -> Path:
    import numpy as np

    # Distinct bytes per file (seeded by the filename) so the content-hash
    # dedupe in history.save_result keeps each fixture as its own record.
    rng = np.random.default_rng(abs(hash(path.stem)) % (2**32))
    sf.write(str(path), rng.standard_normal((SR, 2)).astype("float32") * 0.1, SR, subtype="PCM_16")
    return path


def _report(version: int) -> dict:
    """Minimal report dict carrying a chosen ``analysisVersion``."""
    return {
        "analysisVersion": version,
        "info": {"filename": "t.wav", "durationSec": 1.0, "sampleRate": SR, "channels": 2},
        "musical": {"bpm": 120.0, "keyNotation": "C", "camelot": "8B"},
        "loudness": {"integratedLufs": -10.0},
        "quality": {"overallScore": 80.0, "grade": "A"},
        "narrative": "cached narrative",
    }


def _make_history(tmp_path: Path, name: str, version: int) -> history.HistoryEntry:
    """Save a history record whose stored report has ``analysisVersion=version``."""
    wav = _tiny_wav(tmp_path / f"{name}.wav")
    return history.save_result(_report(version), name=name, source_path=wav)


def _write_deep_cache(file_hash: str, version: int) -> None:
    p = _cache_path(file_hash)
    p.write_text(json.dumps({"deepAnalysisVersion": version, "fileHash": file_hash}))


def _make_reference(name: str, version: int) -> str:
    """Write a reference index entry + cached report directly (no analysis run)."""
    rid = f"ref-{name}"
    entry = ref_lib.ReferenceEntry(
        id=rid,
        name=name,
        durationSec=1.0,
        sampleRate=SR,
        channels=2,
        bpm=120.0,
        keyNotation="C",
        camelot="8B",
        integratedLufs=-10.0,
        loudnessRangeLu=5.0,
        crestFactorDb=12.0,
        psrDb=10.0,
        dynamicRangeDr=8.0,
        truePeakDbtp=-1.0,
        spectralCentroidHz=2000.0,
        tiltDbPerOct=-3.0,
        bandShares={},
        spectrumFreqs=[],
        spectrumDb=[],
    )
    raw = ref_lib._load_raw()
    raw[rid] = asdict(entry)
    ref_lib._save_raw(raw)
    ref_lib._report_path(rid).write_text(json.dumps(_report(version)))
    return rid


# --------------------------------------------------------------------------- #
# Staleness scan: per-layer, separate, skips fresh                            #
# --------------------------------------------------------------------------- #
def test_scan_detects_only_stale_layers(isolated_dirs: Path) -> None:
    tmp = isolated_dirs

    fresh = _make_history(tmp, "fresh", ANALYSIS_VERSION)  # fast fresh, no deep cache
    fast_stale = _make_history(tmp, "fast_stale", ANALYSIS_VERSION - 1)  # fast only
    deep_stale = _make_history(tmp, "deep_stale", ANALYSIS_VERSION)  # fast fresh...
    # ...but with an out-of-date deep cache → deep layer is stale.
    _write_deep_cache(deep_stale.fileHash, DEEP_ANALYSIS_VERSION - 1)
    ref_fast_stale = _make_reference("rstale", ANALYSIS_VERSION - 1)
    _make_reference("rfresh", ANALYSIS_VERSION)

    items = {(w.target, w.target_id, w.layer) for w in Reprocessor().scan()}

    assert items == {
        ("history", fast_stale.id, "fast"),
        ("history", deep_stale.id, "deep"),
        ("reference", ref_fast_stale, "fast"),
    }
    # The fully-fresh records contribute NOTHING (neither layer).
    assert ("history", fresh.id, "fast") not in items
    assert ("history", fresh.id, "deep") not in items
    # A fresh-fast / stale-deep record enqueues ONLY deep (not a redundant fast).
    assert ("history", deep_stale.id, "fast") not in items


def test_scan_ignores_tracks_without_a_deep_cache(isolated_dirs: Path) -> None:
    """A track that was never deep-analyzed is NOT treated as deep-stale.

    The deep pass is opt-in/heavy, so we only refresh existing-but-stale deep
    caches — we never spin up brand-new Demucs/CLAP runs for the whole corpus.
    """
    tmp = isolated_dirs
    _make_history(tmp, "neverdeep", ANALYSIS_VERSION)  # fresh fast, no deep cache
    assert Reprocessor().scan() == []


# --------------------------------------------------------------------------- #
# Driver: enqueues via the LLM-free recompute path, non-blocking, idempotent  #
# --------------------------------------------------------------------------- #
def _drain(rp: Reprocessor, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not rp.status()["running"]:
            return
        time.sleep(0.02)
    raise AssertionError("reprocessor pass did not finish in time")


def test_start_recomputes_only_stale_and_is_idempotent(
    isolated_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = isolated_dirs
    fast_stale = _make_history(tmp, "fast_stale", ANALYSIS_VERSION - 1)
    _make_history(tmp, "fresh", ANALYSIS_VERSION)
    deep_stale = _make_history(tmp, "deep_stale", ANALYSIS_VERSION)
    _write_deep_cache(deep_stale.fileHash, DEEP_ANALYSIS_VERSION - 1)
    ref_stale = _make_reference("rstale", ANALYSIS_VERSION - 1)

    fast_calls: list[str] = []
    ref_calls: list[str] = []
    deep_calls: list[str] = []

    def fake_get_report(rid: str):
        fast_calls.append(rid)
        # Simulate the LLM-free recompute re-caching at the current version so a
        # re-scan no longer sees it as stale (the real path does exactly this).
        history._report_path(rid).write_text(json.dumps(_report(ANALYSIS_VERSION)))
        return _report(ANALYSIS_VERSION)

    def fake_full_report(rid: str):
        ref_calls.append(rid)
        ref_lib._report_path(rid).write_text(json.dumps(_report(ANALYSIS_VERSION)))
        return _report(ANALYSIS_VERSION)

    monkeypatch.setattr(history, "get_report", fake_get_report)
    monkeypatch.setattr(ref_lib, "full_report", fake_full_report)

    # Stub the heavy deep job: record + write a fresh deep cache, report "done".
    from app.jobs import job_manager
    from app.schema import DeepJobState

    def fake_submit_deep(audio, *, display_name=None, use_llm=False, file_hash=None,
                         force=False, cleanup=True):
        deep_calls.append(file_hash)
        _write_deep_cache(file_hash, DEEP_ANALYSIS_VERSION)
        return DeepJobState(jobId="d1", status="done", fileHash=file_hash)

    monkeypatch.setattr(job_manager, "submit_deep", fake_submit_deep)
    monkeypatch.setattr(
        job_manager, "get_deep", lambda _id: DeepJobState(jobId="d1", status="done")
    )

    rp = Reprocessor()
    status = rp.start()  # returns immediately (work runs on a daemon thread)
    assert status["total"] == 3
    assert status["currentVersionAnalysis"] == ANALYSIS_VERSION
    assert status["currentVersionDeep"] == DEEP_ANALYSIS_VERSION

    _drain(rp)

    # Exactly the stale layers were recomputed — the fresh record was untouched.
    assert fast_calls == [fast_stale.id]
    assert ref_calls == [ref_stale]
    assert deep_calls == [deep_stale.fileHash]
    final = rp.status()
    assert final["done"] == 3
    assert final["remaining"] == 0
    assert final["inFlight"] == 0
    assert final["lastError"] is None

    # Idempotent: a second scan/pass finds nothing now that caches are current.
    assert rp.scan() == []
    again = rp.start()
    assert again["total"] == 0
    assert fast_calls == [fast_stale.id]  # no duplicate recompute


def test_start_while_running_does_not_launch_a_duplicate_pass(
    isolated_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = isolated_dirs
    fast_stale = _make_history(tmp, "fast_stale", ANALYSIS_VERSION - 1)

    gate = threading.Event()
    calls: list[str] = []

    def blocking_get_report(rid: str):
        calls.append(rid)
        gate.wait(5.0)  # hold the pass open so we can probe "already running"
        history._report_path(rid).write_text(json.dumps(_report(ANALYSIS_VERSION)))
        return _report(ANALYSIS_VERSION)

    monkeypatch.setattr(history, "get_report", blocking_get_report)

    rp = Reprocessor()
    first = rp.start()
    assert first["running"] is True
    # Spin until the worker has actually picked up the (blocked) item.
    for _ in range(200):
        if calls:
            break
        time.sleep(0.01)
    assert calls == [fast_stale.id]  # the single stale item is in flight

    # A second start() while running must NOT enqueue/launch a duplicate pass.
    second = rp.start()
    assert second["running"] is True
    gate.set()
    _drain(rp)
    assert len(calls) == 1  # the in-flight item was never double-processed


def test_dry_run_reports_plan_without_recomputing(
    isolated_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = isolated_dirs
    _make_history(tmp, "fast_stale", ANALYSIS_VERSION - 1)

    called: list[str] = []
    monkeypatch.setattr(history, "get_report", lambda rid: called.append(rid))

    rp = Reprocessor()
    status = rp.start(dry_run=True)
    assert status["total"] == 1
    assert status["remaining"] == 1
    assert status["running"] is False
    assert called == []  # dry run never recomputes
