"""Tests for the v9 temporal-analysis pass.

Covers the additive over-time signals (per-section spectral fingerprint,
transition step, per-band stereo curves) and the deterministic CLAP embedding.
The CLAP test is skipped gracefully when the model / torch stack is unavailable
so it never blocks the core suite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.analysis.analyzer import analyze_file
from tests.make_fixture import build_track

SR = 44100


@pytest.fixture(scope="module")
def fixture_wav(tmp_path_factory) -> Path:
    import soundfile as sf

    path = tmp_path_factory.mktemp("audio") / "synthetic.wav"
    sf.write(str(path), build_track(60.0), SR, subtype="PCM_24")
    return path


def test_per_section_spectral_fingerprint(fixture_wav: Path) -> None:
    """Every section carries a populated band-share / mud fingerprint."""
    report = analyze_file(fixture_wav)
    sections = report.structure.sections
    assert sections

    saw_bands = False
    for s in sections:
        f = s.features
        # bandShares is a normalized distribution over the spectral bands.
        if f.bandShares:
            saw_bands = True
            total = sum(f.bandShares.values())
            assert 0.5 < total <= 1.5  # roughly a share distribution
            for v in f.bandShares.values():
                assert 0.0 <= v <= 1.0
        assert f.mudRatio >= 0.0
        assert f.centroidHz >= 0.0
    assert saw_bands, "expected at least one section with band shares"


def test_transition_step_db_present(fixture_wav: Path) -> None:
    """Detected transitions surface a (finite, non-negative) energy step."""
    report = analyze_file(fixture_wav)
    for tr in report.structure.transitions or []:
        assert np.isfinite(tr.stepDb)
        assert tr.stepDb >= 0.0


def test_stereo_band_curves(fixture_wav: Path) -> None:
    """Per-band stereo correlation/width curves are emitted for the 3 bands."""
    report = analyze_file(fixture_wav)
    curves = report.stereo.bandCorrelationCurves
    assert {c.band for c in curves} == {"low", "mid", "high"}
    for c in curves:
        assert len(c.correlation.times) == len(c.correlation.values)
        assert len(c.width.times) == len(c.width.values)
        for v in c.correlation.values:
            assert -1.0001 <= v <= 1.0001
    # lowCorrDipTimes is a (possibly empty) list of timestamps.
    assert isinstance(report.stereo.lowCorrDipTimes, list)


def test_clap_embedding_is_deterministic() -> None:
    """The same audio yields a byte-identical embedding across runs.

    This is the fix for the documented "CLAP clarity caveat": fixed, dense,
    non-overlapping windows replace the model's random feature-fusion sampling.
    Skipped when the model / torch stack isn't installed.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from app.analysis.embeddings import embed_audio
    from app.analysis.loader import LoadedAudio

    # A >20 s clip forces multiple windows (the path that used to be random).
    rng = np.random.default_rng(7)
    mono = (0.2 * rng.standard_normal(int(25 * 48000))).astype("float32")
    audio = LoadedAudio(
        samples=mono[None, :],
        sample_rate=48000,
        channels=1,
        frames=mono.size,
        bit_depth=24,
        codec="test",
        filename="det.wav",
    )

    try:
        a = embed_audio(audio)
        b = embed_audio(audio)
    except Exception as exc:  # noqa: BLE001 — model download/load may be unavailable offline
        pytest.skip(f"CLAP model unavailable: {exc}")

    assert a.shape == b.shape
    assert np.allclose(a, b, atol=0.0, rtol=0.0), "CLAP embedding is non-deterministic"
