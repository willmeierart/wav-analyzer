"""Freetext notes + cached LLM parse: persistence, version-survival, fallback.

These tests are fully hermetic and require NO live OpenAI key — the suite-wide
conftest sets ``WAV_ANALYZER_LLM_ENABLED=false``, so the note parser always
takes its deterministic EMPTY-tags fallback path. They assert:

* an own-track note + its parsed tags SURVIVE a real reprocess (the scenario the
  requirement cares about: a version bump recomputes reports but must not wipe
  notes), because notes live in ``labels.json`` keyed by ``fileHash``;
* the ``PUT /api/labels`` endpoint parses on save, round-trips the raw text, and
  falls back to empty tags with provenance when the LLM is off;
* the note is parsed AT MOST ONCE per genuine edit (unchanged text reuses the
  cached parse — the cost guarantee);
* reference notes round-trip via their endpoints, survive a report-cache
  recompute (they live in their own ``notes.json``), and 404 for unknown refs.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app import history
from app.analysis import labels as mix_labels
from app.analysis import note_parse
from app.analysis import reference_library as ref_lib
from app.analysis import reference_notes as ref_notes
from app.analysis.analyzer import ANALYSIS_VERSION
from app.main import app
from app.reprocess import Reprocessor

SR = 8000


@pytest.fixture()
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every persistence store at per-test temp dirs (incl. note stores)."""
    monkeypatch.setenv("WAV_ANALYZER_HISTORY", str(tmp_path / "history"))
    monkeypatch.setenv("WAV_ANALYZER_REF_LIB", str(tmp_path / "ref_lib"))
    monkeypatch.setenv("WAV_ANALYZER_DEEP_CACHE", str(tmp_path / "deep_cache"))
    monkeypatch.setenv("WAV_ANALYZER_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setenv("WAV_ANALYZER_LABELS", str(tmp_path / "labels.json"))
    return tmp_path


def _tiny_wav(path: Path) -> Path:
    import numpy as np

    rng = np.random.default_rng(abs(hash(path.stem)) % (2**32))
    sf.write(str(path), rng.standard_normal((SR, 2)).astype("float32") * 0.1, SR, subtype="PCM_16")
    return path


def _report(version: int) -> dict:
    return {
        "analysisVersion": version,
        "info": {"filename": "t.wav", "durationSec": 1.0, "sampleRate": SR, "channels": 2},
        "musical": {"bpm": 120.0, "keyNotation": "C", "camelot": "8B"},
        "loudness": {"integratedLufs": -10.0},
        "quality": {"overallScore": 80.0, "grade": "A"},
        "narrative": "cached narrative",
    }


def _make_history(tmp_path: Path, name: str, version: int) -> history.HistoryEntry:
    wav = _tiny_wav(tmp_path / f"{name}.wav")
    return history.save_result(_report(version), name=name, source_path=wav)


def _make_reference(name: str, version: int) -> str:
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


def _drain(rp: Reprocessor, timeout: float = 10.0) -> None:
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        if not rp.status()["running"]:
            return
        time.sleep(0.02)
    raise AssertionError("reprocessor pass did not finish in time")


# --------------------------------------------------------------------------- #
# Own-track note + tags survive a real reprocess (version-bump scenario)      #
# --------------------------------------------------------------------------- #
def test_own_note_and_tags_survive_reprocess(
    isolated_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = isolated_dirs
    # A fast-STALE history record so the reprocessor will recompute its report.
    stale = _make_history(tmp, "stale", ANALYSIS_VERSION - 1)

    # Attach a note + (pretend already-parsed) tags keyed by the track's hash.
    mix_labels.set_label(
        stale.fileHash,
        {
            "feel": 3,
            "note": "low mids feel boxy and the hats are harsh",
            "noteParse": {
                "tags": ["mud", "harsh"],
                "other": ["needs more swing"],
                "sourceHash": "deadbeef",
                "model": "gpt-4o-mini",
                "parsedAt": 1.0,
            },
        },
    )

    # Stub the LLM-free recompute so it re-caches the report at the CURRENT
    # version (exactly what the real reprocess path does) — without analysis.
    def fake_get_report(rid: str):
        history._report_path(rid).write_text(json.dumps(_report(ANALYSIS_VERSION)))
        return _report(ANALYSIS_VERSION)

    monkeypatch.setattr(history, "get_report", fake_get_report)

    rp = Reprocessor()
    rp.start()
    _drain(rp)

    # The report cache was refreshed to the current version...
    refreshed = json.loads(history._report_path(stale.id).read_text())
    assert refreshed["analysisVersion"] == ANALYSIS_VERSION
    # ...but the note + parsed tags are completely untouched.
    stored = mix_labels.get_label(stale.fileHash)
    assert stored is not None
    assert stored["note"] == "low mids feel boxy and the hats are harsh"
    assert stored["noteParse"]["tags"] == ["mud", "harsh"]
    assert stored["noteParse"]["other"] == ["needs more swing"]


# --------------------------------------------------------------------------- #
# PUT /api/labels parses on save, round-trips text, empty-tags fallback        #
# --------------------------------------------------------------------------- #
def test_put_label_parses_note_with_llm_disabled(isolated_dirs: Path) -> None:
    client = TestClient(app)
    fh = "a" * 64
    resp = client.put(
        f"/api/labels/{fh}",
        json={"feel": 2, "note": "kick has no punch, mix is muddy"},
    )
    assert resp.status_code == 200
    body = resp.json()
    # Raw text round-trips verbatim.
    assert body["note"] == "kick has no punch, mix is muddy"
    # LLM disabled -> deterministic empty-tags fallback, but provenance is set so
    # the same text is never needlessly re-parsed.
    assert body["noteParse"] is not None
    assert body["noteParse"]["tags"] == []
    assert body["noteParse"]["model"] == ""
    assert body["noteParse"]["sourceHash"] == note_parse.note_hash(body["note"])

    # GET returns the same persisted shape.
    got = client.get(f"/api/labels/{fh}").json()
    assert got["note"] == body["note"]
    assert got["noteParse"]["sourceHash"] == body["noteParse"]["sourceHash"]

    # Clearing the note drops the parse (and, with no rating, the whole entry).
    cleared = client.put(f"/api/labels/{fh}", json={"feel": None, "note": ""}).json()
    assert cleared["note"] == ""
    assert cleared["noteParse"] is None


def test_put_label_parses_note_at_most_once_per_edit(
    isolated_dirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged note text reuses the cached parse — no redundant LLM call."""
    calls: list[str] = []
    real_parse = note_parse.parse_note

    def counting_parse(text: str, **kw):
        calls.append(text)
        return real_parse(text, **kw)

    monkeypatch.setattr(note_parse, "parse_note", counting_parse)

    client = TestClient(app)
    fh = "b" * 64
    # First save with a note -> parses once.
    client.put(f"/api/labels/{fh}", json={"feel": 4, "note": "too narrow"})
    # Re-save the SAME note (e.g. user toggles the rating) -> no re-parse.
    client.put(f"/api/labels/{fh}", json={"feel": 5, "note": "too narrow"})
    assert calls == ["too narrow"]
    # Editing the note text -> parses again.
    client.put(f"/api/labels/{fh}", json={"feel": 5, "note": "too narrow and dull"})
    assert calls == ["too narrow", "too narrow and dull"]


# --------------------------------------------------------------------------- #
# Reference notes: round-trip, survive report recompute, 404 on unknown        #
# --------------------------------------------------------------------------- #
def test_reference_note_roundtrip_and_survives_report_recompute(
    isolated_dirs: Path,
) -> None:
    rid = _make_reference("goldmix", ANALYSIS_VERSION - 1)
    client = TestClient(app)

    # Set a note -> parses (empty tags with LLM off) and persists.
    resp = client.put(
        f"/api/references/{rid}/note",
        json={"note": "huge but tight low end, drums hit hard", "noteParse": None, "updatedAt": 0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["note"] == "huge but tight low end, drums hit hard"
    assert body["noteParse"]["tags"] == []
    assert body["noteParse"]["sourceHash"] == note_parse.note_hash(body["note"])

    # Simulate a reference report recompute (what a version bump triggers):
    # overwrite the cached report. The note lives in its OWN store, so it stays.
    ref_lib._report_path(rid).write_text(json.dumps(_report(ANALYSIS_VERSION)))

    got = client.get(f"/api/references/{rid}/note").json()
    assert got["note"] == "huge but tight low end, drums hit hard"
    # And the underlying note store is independent of the report cache.
    assert ref_notes.get_note(rid)["note"] == got["note"]


def test_reference_note_404_for_unknown_reference(isolated_dirs: Path) -> None:
    client = TestClient(app)
    assert client.get("/api/references/nope/note").status_code == 404
    assert (
        client.put(
            "/api/references/nope/note",
            json={"note": "x", "noteParse": None, "updatedAt": 0},
        ).status_code
        == 404
    )


def test_reference_note_get_default_empty(isolated_dirs: Path) -> None:
    rid = _make_reference("plainmix", ANALYSIS_VERSION)
    client = TestClient(app)
    body = client.get(f"/api/references/{rid}/note").json()
    assert body == {"note": "", "noteParse": None, "updatedAt": 0.0}


# --------------------------------------------------------------------------- #
# parse_note unit: deterministic empty fallback + provenance                   #
# --------------------------------------------------------------------------- #
def test_parse_note_empty_fallback_has_provenance() -> None:
    parsed = note_parse.parse_note("muddy and harsh", kind="own")
    assert parsed.tags == []
    assert parsed.other == []
    assert parsed.model == ""
    assert parsed.sourceHash == note_parse.note_hash("muddy and harsh")
    assert parsed.parsedAt > 0


def test_parse_note_blank_note_has_no_hash() -> None:
    for kind in ("own", "reference"):
        parsed = note_parse.parse_note("   ", kind=kind)
        assert parsed.tags == []
        assert parsed.sourceHash == ""
