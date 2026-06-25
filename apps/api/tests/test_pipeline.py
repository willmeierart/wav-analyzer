"""End-to-end smoke test for the full analysis pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.analysis.analyzer import analyze_file
from app.analysis.compare import compare_reports
from app.schema import AnalysisReport, ComparisonReport
from tests.make_fixture import build_track

SR = 44100


@pytest.fixture(scope="module")
def fixture_wav(tmp_path_factory) -> Path:
    import soundfile as sf

    path = tmp_path_factory.mktemp("audio") / "synthetic.wav"
    sf.write(str(path), build_track(45.0), SR, subtype="PCM_24")
    return path


def test_full_report(fixture_wav: Path) -> None:
    report = analyze_file(fixture_wav)
    assert isinstance(report, AnalysisReport)

    # Waveform peaks present and normalized.
    wf = report.waveform
    assert wf.columns == len(wf.peak) == len(wf.low) == len(wf.mid) == len(wf.high)
    assert max(wf.peak) <= 1.0001

    # Loudness sane.
    assert -70 < report.loudness.integratedLufs < 0
    assert report.loudness.truePeakDbtp <= 6

    # Spectral.
    assert report.spectral.bands
    assert len(report.spectral.spectrum.freqs) == len(report.spectral.spectrum.db)
    assert len(report.spectral.targetCurve.db) == len(report.spectral.spectrum.db)

    # Stereo (stereo fixture).
    assert report.stereo.isMono is False
    assert -1.0 <= report.stereo.correlation <= 1.0

    # Musical.
    assert report.musical.bpm > 0
    assert report.musical.camelot

    # Structure.
    assert report.structure.sections
    assert report.structure.form

    # Quality.
    assert 0 <= report.quality.overallScore <= 100
    assert report.quality.subscores

    # Every assessment is well-formed and honest.
    for rep in (
        report.loudness,
        report.spectral,
        report.stereo,
        report.musical,
        report.structure,
        report.quality,
    ):
        for a in rep.assessments:
            assert a.kind in ("measured", "inferred")
            assert 0.0 <= a.confidence <= 1.0
            assert a.verdict in ("good", "warn", "bad", "info")


def test_compare_identity(fixture_wav: Path) -> None:
    """A report compared with itself should be a perfect, fully-matched diff."""
    report = analyze_file(fixture_wav)
    comparison = compare_reports(report, report)

    assert isinstance(comparison, ComparisonReport)
    assert comparison.matchScore == 100.0
    assert comparison.matchGrade == "A"
    assert comparison.highlights == []
    assert comparison.narrative  # deterministic fallback always present

    sections = {s.id for s in comparison.sections}
    assert sections == {"loudness", "spectrum", "stereo", "musical"}

    for section in comparison.sections:
        assert section.rows
        for row in section.rows:
            assert row.kind in ("measured", "inferred")
            assert row.severity in ("good", "warn", "bad", "info")
            # Identical inputs => everything matches / is non-penalised.
            assert row.severity in ("good", "info")
            if row.delta is not None:
                assert abs(row.delta) < 1e-6
