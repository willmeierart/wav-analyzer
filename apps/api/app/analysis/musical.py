"""Musical metadata: tempo, beat grid, key (+ Camelot / Open Key), tempo stability.

Key detection uses chroma + Krumhansl-Schmuckler templates (which benchmark well
against heavier libraries while staying permissively licensed). Tempo/beat use
librosa. Everything is wrapped defensively so a failure degrades to safe values
rather than crashing the whole report.
"""

from __future__ import annotations

import librosa
import numpy as np

from ..schema import Assessment, MusicalReport
from .loader import LoadedAudio
from .rhythm import BeatGrid, analyze_beats

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles (Krumhansl & Kessler, 1982).
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Camelot wheel number by tonic pitch class (0=C .. 11=B).
# Major keys live on the "B" side, minor keys on the "A" side.
CAMELOT_MAJOR = {0: 8, 1: 3, 2: 10, 3: 5, 4: 12, 5: 7, 6: 2, 7: 9, 8: 4, 9: 11, 10: 6, 11: 1}
CAMELOT_MINOR = {0: 5, 1: 12, 2: 7, 3: 2, 4: 9, 5: 4, 6: 11, 7: 6, 8: 1, 9: 8, 10: 3, 11: 10}


def analyze_musical(audio: LoadedAudio, grid: BeatGrid | None = None) -> MusicalReport:
    sr = audio.sample_rate
    mono = audio.mono.astype(np.float32)

    # Beat/downbeat/bar grid: reuse the shared grid computed once by the
    # orchestrator when given, otherwise compute it here so this module stays
    # standalone-safe (e.g. when called directly in tests).
    if grid is None:
        grid = analyze_beats(mono, sr)

    bpm = grid.bpm
    beats = grid.beats
    beat_conf = grid.beat_confidence
    stability = grid.tempo_stability
    downbeats = grid.downbeats

    pc, scale, key_conf = _detect_key(mono, sr)

    key_name = f"{NOTE_NAMES[pc]} {scale}"
    camelot_num = (CAMELOT_MAJOR if scale == "major" else CAMELOT_MINOR)[pc]
    camelot = f"{camelot_num}{'B' if scale == 'major' else 'A'}"
    # Open Key notation (Mixed In Key): Open Key n maps to Camelot n+8 (mod 12).
    open_num = ((camelot_num - 8) % 12) + 1
    open_key = f"{open_num}{'d' if scale == 'major' else 'm'}"

    assessments = _assess(bpm, beat_conf, key_name, camelot, key_conf, stability, grid)

    return MusicalReport(
        bpm=round(bpm, 2),
        bpmConfidence=round(beat_conf, 3),
        beats=[round(float(b), 4) for b in beats],
        downbeats=[round(float(b), 4) for b in downbeats],
        key=NOTE_NAMES[pc],
        scale=scale,
        keyNotation=key_name,
        keyConfidence=round(key_conf, 3),
        camelot=camelot,
        openKey=open_key,
        timeSignature=grid.time_signature,
        tempoStability=round(stability, 3),
        bars=grid.bar_count,
        downbeatConfidence=round(grid.downbeat_confidence, 3),
        timeSignatureConfidence=round(grid.time_signature_confidence, 3),
        assessments=assessments,
    )


def _detect_key(mono: np.ndarray, sr: int) -> tuple[int, str, float]:
    try:
        chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
        profile = chroma.mean(axis=1)
    except Exception:
        return 0, "minor", 0.3

    if not np.any(profile):
        return 0, "minor", 0.3

    scores: list[tuple[float, int, str]] = []
    for tonic in range(12):
        maj = _pearson(profile, np.roll(KS_MAJOR, tonic))
        mino = _pearson(profile, np.roll(KS_MINOR, tonic))
        scores.append((maj, tonic, "major"))
        scores.append((mino, tonic, "minor"))
    scores.sort(reverse=True)
    best_corr, pc, scale = scores[0]
    second_corr = scores[1][0]
    # Confidence from both absolute fit and margin over the runner-up.
    margin = max(0.0, best_corr - second_corr)
    confidence = float(np.clip(0.5 * max(best_corr, 0.0) + 2.0 * margin, 0.1, 0.99))
    return pc, scale, confidence


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a**2) * np.sum(b**2))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _assess(
    bpm: float,
    bpm_conf: float,
    key_name: str,
    camelot: str,
    key_conf: float,
    stability: float,
    grid: BeatGrid,
) -> list[Assessment]:
    out: list[Assessment] = []
    out.append(
        Assessment(
            id="bpm",
            label="Tempo",
            value=f"{bpm:.1f} BPM",
            numeric=bpm,
            unit="BPM",
            reference="Melodic/electro/IDM typically ~120-140 BPM",
            kind="measured",
            confidence=round(bpm_conf, 2),
            verdict="good" if bpm > 0 else "warn",
            detail="Estimated from beat tracking. Halved/doubled tempos are possible.",
        )
    )
    out.append(
        Assessment(
            id="key",
            label="Key",
            value=key_name,
            numeric=None,
            unit=None,
            reference=f"Camelot {camelot} (for harmonic mixing)",
            kind="inferred",
            confidence=round(key_conf, 2),
            verdict="good" if key_conf > 0.6 else "warn",
            detail=(
                f"Krumhansl-Schmuckler key estimate. Camelot {camelot} - mix with "
                "adjacent wheel codes for harmonic transitions."
            ),
        )
    )
    out.append(
        Assessment(
            id="tempo_stability",
            label="Beat-grid stability",
            value=f"{stability * 100:.0f}%",
            numeric=stability,
            unit="%",
            reference="High = tightly programmed/quantized",
            kind="measured",
            confidence=0.85,
            verdict="good" if stability > 0.8 else "warn",
            detail=(
                "Very steady grid - consistent with programmed electronic music."
                if stability > 0.8
                else "Tempo varies; grid may drift or the track may be live/swung."
            ),
        )
    )
    out.append(
        Assessment(
            id="bar_grid",
            label="Bar grid",
            value=f"{grid.time_signature}/4, {grid.bar_count} bars",
            numeric=float(grid.bar_count),
            unit="bars",
            reference="Dance music is almost always 4/4",
            kind="inferred",
            confidence=round(min(grid.downbeat_confidence, grid.time_signature_confidence), 2),
            verdict="good" if grid.bar_count > 0 else "info",
            detail=(
                f"Estimated {grid.time_signature}/4 with {grid.bar_count} bars; downbeats placed "
                "by beat-synchronous onset + harmonic-change folding (downbeat confidence "
                f"{grid.downbeat_confidence:.0%})."
            ),
        )
    )
    return out
