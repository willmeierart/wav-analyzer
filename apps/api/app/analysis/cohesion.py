"""Cohesion / "glue" analysis (INFERRED, DESCRIPTIVE — never a quality verdict).

Validation against an impeccable-but-deliberately-varied reference (James Shinra
- Pinwheel) exposed the original design's flaw: measuring *global* spread of
tonal balance / level conflated **arrangement variation** with **lack of glue**,
so it rated a beautiful, dynamic master as the *least* cohesive. That is wrong
and untrustworthy.

This rewrite fixes it on two fronts:

1. It measures *local* frame-to-frame movement (median absolute change between
   adjacent frames), not global spread. A track that moves slowly from a sparse
   intro to a dense drop has huge global spread but can be perfectly smooth
   locally — so big arrangement moves no longer count against it.
2. It is presented as **descriptive**, not as a score that feeds quality. High
   consistency is reported neutrally (it can be intentional either way), with an
   explicit caveat. Inter-band coupling is kept as the one genuine "glue" signal
   (shared bus compression), but even that is described, not rewarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dsp import EPS, butter_band, db
from .loader import LoadedAudio

_WIN_SEC = 0.5  # frame size for envelopes / per-frame features

# Inter-band coupling is read as a PLATEAU, not "more glued = better". Low/mid/
# high envelopes that move somewhat together read as one coherent record (the
# fingerprint of shared bus compression); but envelopes fused toward r=1.0 are an
# over-glued "wall of sound", and near-independent envelopes (r~0) read as
# disjoint. The sweet spot brackets where real, well-regarded masters sit, so a
# flat, heavily bus-glued mix (coupling ~0.8-0.9) is no longer rated the MOST
# cohesive while a dynamic, impeccable master (coupling ~0.6) is rated the least.
# Validated on four tracks: an impeccable reference at coupling 0.595 lands in
# the sweet spot (full marks) while an over-glued, clipped mix at 0.885 is
# penalized, so the reference is no longer out-ranked by the flawed mixes.
_COUPLING_FAIL_LO = -0.1  # bands essentially un-/anti-correlated
_COUPLING_OK_LO = 0.40  # sweet-spot lower edge
_COUPLING_OK_HI = 0.65  # sweet-spot upper edge (above here = over-glued)
_COUPLING_FAIL_HI = 1.0  # bands fused into an undifferentiated wall of sound
# Component weights (sum to 1.0). Coupling is the most AMBIGUOUS signal (it
# describes consistency, never quality), so its weight is cut from the old 0.50
# and the local frame-to-frame smoothness terms carry more. Width-steadiness is
# raised most because raising tonal-smoothness too far would penalize a dynamic
# master for legitimately moving more than a static wall-of-sound mix.
_W_COUPLING = 0.45
_W_TONAL = 0.30
_W_WIDTH = 0.25

_CAVEAT = (
    "Inferred and DESCRIPTIVE — this is a consistency / inter-band-coupling "
    "fingerprint, NOT a quality verdict and NOT a grade. It says how steady and "
    "'glued' the track is front-to-back, not whether it is good: a varied, "
    "dynamic master reads less 'consistent' on purpose, and a flat wall-of-sound "
    "mix can read very 'consistent' while still being a worse mix. It is never "
    "fed into the quality score or ranking. Trust your ears over this number."
)


@dataclass(frozen=True)
class CohesionComponent:
    id: str
    label: str
    score: float  # 0..100 (inferred, descriptive)
    detail: str


@dataclass(frozen=True)
class CohesionResult:
    score: float  # 0..100 overall (inferred, descriptive consistency index)
    confidence: float
    caveat: str
    bandCoupling: float  # mean pairwise correlation of band envelopes (-1..1)
    tonalJitterOct: float  # local frame-to-frame centroid movement (octaves)
    levelJitterDb: float  # local frame-to-frame level movement (dB)
    widthJitter: float  # local frame-to-frame width movement
    components: list[CohesionComponent]
    descriptor: str


def _frame_rms(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    if x.size < win:
        return np.array([np.sqrt(np.mean(x**2) + EPS)])
    n = 1 + (x.size - win) // hop
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        seg = x[i * hop : i * hop + win]
        out[i] = np.sqrt(np.mean(seg**2) + EPS)
    return out


def _band_envelopes(mono: np.ndarray, sr: int, win: int, hop: int) -> dict[str, np.ndarray]:
    bands = {"low": (None, 250.0), "mid": (250.0, 4000.0), "high": (4000.0, None)}
    envs: dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        try:
            filtered = butter_band(mono, sr, lo, hi)
        except Exception:
            filtered = mono
        envs[name] = db(_frame_rms(filtered.astype(np.float64), win, hop))
    return envs


def _mean_pairwise_corr(envs: dict[str, np.ndarray]) -> float:
    keys = list(envs)
    n = min(len(envs[k]) for k in keys)
    if n < 4:
        return 0.0
    mat = np.vstack([envs[k][:n] for k in keys])
    corrs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = mat[i] - np.mean(mat[i])
            b = mat[j] - np.mean(mat[j])
            denom = np.sqrt(np.sum(a**2) * np.sum(b**2)) + EPS
            corrs.append(float(np.sum(a * b) / denom))
    return float(np.mean(corrs)) if corrs else 0.0


def _centroid_series_oct(mono: np.ndarray, sr: int, win: int, hop: int) -> np.ndarray:
    if mono.size < win:
        return np.array([])
    n = 1 + (mono.size - win) // hop
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    window = np.hanning(win)
    out = []
    for i in range(n):
        seg = mono[i * hop : i * hop + win]
        mag = np.abs(np.fft.rfft(seg * window))
        total = float(np.sum(mag)) + EPS
        c = float(np.sum(freqs * mag) / total)
        out.append(np.log2(max(c, 20.0)))
    return np.asarray(out, dtype=np.float64)


def _width_series(audio: LoadedAudio, win: int, hop: int) -> np.ndarray:
    if audio.channels < 2:
        return np.array([])
    left = audio.samples[0].astype(np.float64)
    right = audio.samples[1].astype(np.float64)
    n = min(left.size, right.size)
    if n < win:
        return np.array([])
    count = 1 + (n - win) // hop
    out = []
    for i in range(count):
        s = slice(i * hop, i * hop + win)
        lo, ro = left[s], right[s]
        mid = (lo + ro) / 2.0
        side = (lo - ro) / 2.0
        out.append(float(np.sqrt(np.mean(side**2)) / (np.sqrt(np.mean(mid**2)) + EPS)))
    return np.asarray(out, dtype=np.float64)


def _local_jitter(series: np.ndarray) -> float:
    """Median absolute change between adjacent frames.

    Robust to slow arrangement-scale movement (a long ramp barely changes
    frame-to-frame), so it captures *local* smoothness rather than global spread.
    """
    s = series[np.isfinite(series)]
    if s.size < 3:
        return 0.0
    return float(np.median(np.abs(np.diff(s))))


def _ramp_down(value: float, good: float, fail: float) -> float:
    if value <= good:
        return 100.0
    if value >= fail:
        return 0.0
    return float(100.0 * (fail - value) / (fail - good))


def _plateau(value: float, fail_lo: float, ok_lo: float, ok_hi: float, fail_hi: float) -> float:
    """Trapezoid: 0 at/below ``fail_lo``, 100 across [``ok_lo``, ``ok_hi``], back
    to 0 at/above ``fail_hi``. Used for inter-band coupling, where both a fully
    independent and a fully fused (wall-of-sound) coupling are departures from a
    healthy, moderately-glued sweet spot."""
    if value < ok_lo:
        if value <= fail_lo:
            return 0.0
        return float(100.0 * (value - fail_lo) / (ok_lo - fail_lo))
    if value > ok_hi:
        if value >= fail_hi:
            return 0.0
        return float(100.0 * (fail_hi - value) / (fail_hi - ok_hi))
    return 100.0


def analyze_cohesion(audio: LoadedAudio, *, is_reference: bool = False) -> CohesionResult:
    # ``is_reference`` is threaded for parity with the rest of the deep pass.
    # Cohesion is DESCRIPTIVE by design — it reports consistency + inter-band
    # coupling with an explicit "not good vs bad" caveat and never suggests a fix
    # or grades the track — so a reference's cohesion read is already judgment-
    # free and the descriptor/caveat are emitted unchanged.
    sr = audio.sample_rate
    mono = audio.mono.astype(np.float64)
    win = max(1, int(_WIN_SEC * sr))
    hop = max(1, win // 2)

    envs = _band_envelopes(mono, sr, win, hop)
    coupling = _mean_pairwise_corr(envs)

    level_jitter = _local_jitter(db(_frame_rms(mono, win, hop)))
    tonal_jitter = _local_jitter(_centroid_series_oct(mono, sr, win, hop))
    width_jitter = _local_jitter(_width_series(audio, win, hop))

    # Component scores. Thresholds are local-jitter scaled (calibrated against
    # real masters): adjacent 0.5 s frames in a glued mix barely move. Coupling is
    # a PLATEAU (a moderate, "feels like one record" sweet spot) so neither fully
    # independent nor fully fused (wall-of-sound) coupling is rewarded.
    coupling_score = _plateau(
        coupling, _COUPLING_FAIL_LO, _COUPLING_OK_LO, _COUPLING_OK_HI, _COUPLING_FAIL_HI
    )
    tonal_score = _ramp_down(tonal_jitter, good=0.10, fail=0.55)
    width_score = _ramp_down(width_jitter, good=0.02, fail=0.18)

    components = [
        CohesionComponent(
            "band_coupling",
            "Inter-band coupling",
            round(coupling_score, 1),
            f"Low/mid/high envelopes move together at r={coupling:+.2f}. A moderate "
            "coupling reads as one coherent record; very low means the bands move "
            "independently, while near-1.0 is an over-glued 'wall of sound'. This "
            "is descriptive consistency, NOT a quality mark — neither extreme is "
            "inherently better.",
        ),
        CohesionComponent(
            "tonal_smoothness",
            "Tonal smoothness",
            round(tonal_score, 1),
            f"Frame-to-frame spectral-centroid movement is {tonal_jitter:.3f} "
            "octaves (local; big arrangement moves don't count against it).",
        ),
        CohesionComponent(
            "width_smoothness",
            "Width steadiness",
            round(width_score, 1),
            f"Frame-to-frame stereo-width movement is {width_jitter:.3f}.",
        ),
    ]

    # A descriptive consistency index (NOT quality): the plateau'd coupling plus
    # the local smoothness terms, with coupling de-emphasised vs the old design so
    # an over-glued wall-of-sound mix can't out-rank a dynamic, varied master.
    score = round(
        coupling_score * _W_COUPLING + tonal_score * _W_TONAL + width_score * _W_WIDTH, 1
    )

    if score >= 75:
        descriptor = (
            "reads very consistent front-to-back (steady, moderately glued) — a "
            "description of its character, not a quality verdict"
        )
    elif score >= 55:
        descriptor = "fairly consistent, with some independent movement between elements"
    else:
        descriptor = (
            "the elements move quite independently / the track shifts a lot across "
            "its run, or the bands are very tightly fused — either of which can be "
            "a deliberate choice, not a flaw"
        )

    return CohesionResult(
        score=score,
        confidence=0.5,
        caveat=_CAVEAT,
        bandCoupling=round(coupling, 3),
        tonalJitterOct=round(tonal_jitter, 4),
        levelJitterDb=round(level_jitter, 2),
        widthJitter=round(width_jitter, 4),
        components=components,
        descriptor=descriptor,
    )
