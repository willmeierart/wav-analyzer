"""Rhythm analysis: beat grid, downbeats / bar grid, time signature, and
transient / punch metrics.

Design notes (why this is librosa/DSP and not a heavy learned model)
-------------------------------------------------------------------
The strongest *learned* downbeat trackers (madmom's RNN+DBN bar tracker) were
evaluated and deliberately **rejected** for the fast path: madmom pins old
numpy/Cython, frequently fails to build on current Python (3.10+), pulls a
non-trivial dependency tree, and would trigger surprise model downloads -- all
of which violate the "fast, deterministic, no heavy deps" contract of
``/api/analyze``. Instead this module uses an evidence-based, fully
deterministic pipeline that performs well on programmed 4/4 dance music:

* **Beats**: librosa's dynamic-programming beat tracker over a spectral-flux
  onset envelope, with a genre-appropriate tempo prior.
* **Beat confidence**: a blend of pulse clarity (predominant-local-pulse, PLP)
  and inter-beat-interval consistency (robust MAD), so a tightly programmed
  grid scores high and a smeared / live grid scores low.
* **Downbeats / bar grid**: a beat-synchronous *novelty* signal (onset strength
  + chroma/harmonic change at each beat) is folded over candidate meters
  (4/4 vs 3/4) and phases; the phase whose beats carry the most musical change
  is beat 1 of the bar. The meter with the cleaner fold wins, with a strong 4/4
  prior for this genre.
* **Transients / punch**: onset-envelope crest factor, mean attack time, and
  transient density -- the standard ingredients of perceived drum "punch".

Everything degrades to safe values rather than raising, so a failure here never
takes down the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from .dsp import EPS

HOP = 512

# Genre-appropriate tempo prior (melodic / electro / IDM cluster ~120-140 BPM).
# Mild: only nudges librosa's DP tracker away from common half/double errors.
TEMPO_PRIOR_BPM = 128.0

# Candidate meters to test for the bar grid. 4/4 is overwhelmingly dominant in
# this genre, so it gets a prior bonus and 3/4 must clearly beat it to win.
METER_CANDIDATES = (4, 3)
METER_4_4_BIAS = 1.12  # 3/4 fold must beat 4/4 fold by >12% to override.


@dataclass
class BeatGrid:
    """Beat / downbeat / bar grid shared by the musical and structure passes."""

    bpm: float
    beats: np.ndarray  # beat times (seconds)
    downbeats: np.ndarray  # bar-start (beat-1) times (seconds)
    time_signature: int  # beats per bar (3 or 4)
    bar_count: int
    beat_confidence: float
    downbeat_confidence: float
    time_signature_confidence: float
    tempo_stability: float


@dataclass
class TransientStats:
    """Track- (or section-) level transient / punch summary."""

    punch: float  # 0..1 perceived drum punch
    crest_db: float  # onset-envelope crest factor (peak/mean), dB
    attack_ms: float  # mean onset attack (rise) time, ms
    density: float  # transients per second
    descriptor: str


@dataclass
class SectionTransientStats:
    index: int
    start_sec: float
    end_sec: float
    stats: TransientStats = field(default_factory=lambda: TransientStats(0.0, 0.0, 0.0, 0.0, ""))


# --------------------------------------------------------------------------- #
# Beat grid                                                                    #
# --------------------------------------------------------------------------- #
def analyze_beats(mono: np.ndarray, sr: int) -> BeatGrid:
    """Estimate tempo, beats, downbeats, meter and a bar grid with confidences."""
    empty = BeatGrid(0.0, np.array([]), np.array([]), 4, 0, 0.0, 0.0, 0.0, 0.0)
    if mono.size < sr:  # < 1 s of audio
        return empty

    try:
        onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=HOP, trim=False, start_bpm=TEMPO_PRIOR_BPM
        )
        tempo = float(np.atleast_1d(tempo)[0])
        beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    except Exception:
        return empty

    if beats.size < 2:
        return BeatGrid(float(tempo), beats, beats[:1], 4, 0, 0.3, 0.0, 0.0, 0.0)

    oenv_times = librosa.times_like(onset_env, sr=sr, hop_length=HOP)
    beat_strength = np.interp(beats, oenv_times, onset_env)

    beat_conf, stability = _beat_confidence(mono, sr, beats, onset_env, beat_strength)

    meter, phase, db_conf, ts_conf = _estimate_meter_phase(
        mono, sr, beats, beat_frames, beat_strength
    )

    downbeats = beats[phase::meter]
    return BeatGrid(
        bpm=float(tempo),
        beats=beats,
        downbeats=downbeats,
        time_signature=int(meter),
        bar_count=int(downbeats.size),
        beat_confidence=float(beat_conf),
        downbeat_confidence=float(db_conf),
        time_signature_confidence=float(ts_conf),
        tempo_stability=float(stability),
    )


def _beat_confidence(
    mono: np.ndarray,
    sr: int,
    beats: np.ndarray,
    onset_env: np.ndarray,
    beat_strength: np.ndarray,
) -> tuple[float, float]:
    """Beat confidence + tempo stability.

    Confidence blends *pulse clarity* (how strongly the beats land on onset
    peaks, via PLP) with *interval consistency* (robust MAD of the inter-beat
    intervals). Stability is the interval-consistency term on its own, so a
    tightly programmed grid reads as both confident and stable.
    """
    intervals = np.diff(beats)
    mean_iv = float(np.mean(intervals)) if intervals.size else 0.0
    if mean_iv <= 0:
        return 0.3, 0.0
    # Robust dispersion: median absolute deviation scaled to a CV-like number.
    med_iv = float(np.median(intervals))
    mad = float(np.median(np.abs(intervals - med_iv)))
    rcv = (1.4826 * mad) / (med_iv + EPS)  # ~ robust coefficient of variation
    consistency = float(np.clip(1.0 - rcv * 6.0, 0.0, 1.0))

    # Pulse clarity: PLP value at the beats vs its own peak.
    clarity = 0.5
    try:
        plp = librosa.beat.plp(onset_envelope=onset_env, sr=sr, hop_length=HOP)
        oenv_times = librosa.times_like(plp, sr=sr, hop_length=HOP)
        beat_plp = np.interp(beats, oenv_times, plp)
        peak = float(np.max(plp)) + EPS
        clarity = float(np.clip(np.mean(beat_plp) / peak, 0.0, 1.0))
    except Exception:
        # Fall back to how well beats sit on onset peaks.
        denom = float(np.mean(onset_env)) + EPS
        clarity = float(np.clip(np.mean(beat_strength) / denom / 2.0, 0.0, 1.0))

    confidence = float(np.clip(0.45 * clarity + 0.55 * consistency, 0.2, 0.99))
    stability = float(np.clip(consistency, 0.0, 1.0))
    return confidence, stability


def _estimate_meter_phase(
    mono: np.ndarray,
    sr: int,
    beats: np.ndarray,
    beat_frames: np.ndarray,
    beat_strength: np.ndarray,
) -> tuple[int, int, float, float]:
    """Pick beats-per-bar (meter) and the downbeat phase by folding a per-beat
    novelty signal over candidate meters.

    The novelty at each beat combines onset strength (accent) with harmonic
    change (beat-synchronous chroma flux): bar 1 tends to carry chord/bass
    changes and the strongest accent. The phase with the largest mean novelty is
    the downbeat; the meter whose best fold is cleanest wins (with a 4/4 prior).

    Returns ``(meter, phase, downbeat_confidence, time_signature_confidence)``.
    """
    n = beats.size
    novelty = _minmax(beat_strength.astype(np.float64))

    # Beat-synchronous chroma flux (harmonic change at each beat). chroma_stft
    # is much cheaper than CQT and ample for this coarse, per-beat folding.
    try:
        chroma = librosa.feature.chroma_stft(y=mono, sr=sr, hop_length=HOP)
        sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
        # sync has one column per beat interval; align length to beats.
        flux = np.zeros(n, dtype=np.float64)
        d = np.sqrt(np.sum(np.diff(sync, axis=1) ** 2, axis=0))
        m = min(flux.size - 1, d.size)
        flux[1 : 1 + m] = d[:m]
        novelty = 0.6 * novelty + 0.4 * _minmax(flux)
    except Exception:
        pass

    best = (4, 0, -np.inf)
    meter_best: dict[int, float] = {}
    phase_scores: dict[int, list[float]] = {}
    for meter in METER_CANDIDATES:
        if n < meter * 2:  # too few beats to judge this meter
            continue
        scores = [float(np.mean(novelty[phase::meter])) for phase in range(meter)]
        phase_scores[meter] = scores
        top = int(np.argmax(scores))
        bias = METER_4_4_BIAS if meter == 4 else 1.0
        meter_best[meter] = max(scores) * bias
        if meter_best[meter] > best[2]:
            best = (meter, top, max(scores) * bias)

    meter, phase, _ = best
    if meter not in phase_scores:
        return 4, 0, 0.3, 0.3

    # Downbeat confidence: how much the winning phase stands above the others.
    scores = np.array(phase_scores[meter], dtype=np.float64)
    mean_s = float(np.mean(scores)) + EPS
    db_conf = float(np.clip((float(np.max(scores)) - mean_s) / mean_s * 3.0, 0.2, 0.95))

    # Time-signature confidence: margin of the winning meter's fold over the
    # runner-up meter (or solid default when only one meter was testable).
    if len(meter_best) >= 2:
        vals = sorted(meter_best.values(), reverse=True)
        ts_conf = float(np.clip(0.5 + (vals[0] - vals[1]) / (vals[0] + EPS) * 2.0, 0.3, 0.95))
    else:
        ts_conf = 0.6

    return int(meter), int(phase), db_conf, ts_conf


# --------------------------------------------------------------------------- #
# Transients / punch                                                           #
# --------------------------------------------------------------------------- #
def analyze_transients(
    mono: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]] | None = None,
) -> tuple[TransientStats, list[SectionTransientStats]]:
    """Track-level transient/punch stats, plus optional per-section stats.

    ``segments`` is a list of ``(start_sec, end_sec)`` spans (e.g. the structure
    sections); when given, per-section punch is returned alongside the overall.
    """
    safe = TransientStats(0.0, 0.0, 0.0, 0.0, "insufficient signal")
    if mono.size < sr // 2:
        return safe, []

    try:
        onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
        oenv_times = librosa.times_like(onset_env, sr=sr, hop_length=HOP)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=HOP
        )
    except Exception:
        return safe, []

    duration = float(mono.size) / float(sr)
    track = _transient_stats(onset_env, onset_frames, duration, sr)

    per_section: list[SectionTransientStats] = []
    if segments:
        for i, (t0, t1) in enumerate(segments):
            mask = (oenv_times >= t0) & (oenv_times < t1)
            env_slice = onset_env[mask]
            seg_frames = onset_frames[
                (onset_frames >= int(t0 * sr / HOP)) & (onset_frames < int(t1 * sr / HOP))
            ]
            # Re-index onset frames relative to the slice start for attack timing.
            offset = int(np.argmax(mask)) if bool(mask.any()) else 0
            local_frames = seg_frames - offset
            stats = _transient_stats(env_slice, local_frames, max(t1 - t0, EPS), sr)
            per_section.append(SectionTransientStats(i, float(t0), float(t1), stats))

    return track, per_section


def _transient_stats(
    onset_env: np.ndarray, onset_frames: np.ndarray, duration: float, sr: int
) -> TransientStats:
    if onset_env.size < 2:
        return TransientStats(0.0, 0.0, 0.0, 0.0, "insufficient signal")

    mean_env = float(np.mean(onset_env)) + EPS
    peak_env = float(np.percentile(onset_env, 99))
    crest_db = float(20.0 * np.log10(max(peak_env, EPS) / mean_env))

    attack_ms = _mean_attack_ms(onset_env, onset_frames, sr)
    density = float(onset_frames.size) / max(duration, EPS)

    # Normalise the two punch ingredients to [0, 1].
    # Crest: ~12 dB (soft) -> 0, ~26 dB (snappy) -> 1.
    crest_norm = float(np.clip((crest_db - 12.0) / 14.0, 0.0, 1.0))
    # Attack: 60 ms (slow) -> 0, 8 ms (sharp) -> 1.
    attack_norm = float(np.clip((60.0 - attack_ms) / 52.0, 0.0, 1.0))
    punch = float(np.clip(0.55 * crest_norm + 0.45 * attack_norm, 0.0, 1.0))

    return TransientStats(
        punch=punch,
        crest_db=crest_db,
        attack_ms=attack_ms,
        density=density,
        descriptor=_punch_descriptor(punch, attack_ms),
    )


def _mean_attack_ms(onset_env: np.ndarray, onset_frames: np.ndarray, sr: int) -> float:
    """Mean attack time: rise from the local pre-onset trough to the onset peak.

    Measured on the onset envelope (frame rate sr/HOP), so it captures how
    abruptly energy arrives -- shorter = snappier / punchier transients.
    """
    frames = onset_frames[(onset_frames >= 0) & (onset_frames < onset_env.size)]
    if frames.size == 0:
        return 30.0  # neutral default
    frame_ms = 1000.0 * HOP / float(sr)
    look = max(1, int(round(40.0 / frame_ms)))  # search back up to ~40 ms
    rises: list[float] = []
    for f in frames:
        lo = max(0, int(f) - look)
        window = onset_env[lo : int(f) + 1]
        if window.size < 2:
            continue
        trough = int(np.argmin(window))
        rises.append((window.size - 1 - trough) * frame_ms)
    if not rises:
        return 30.0
    return float(np.clip(np.mean(rises), 1.0, 200.0))


def _punch_descriptor(punch: float, attack_ms: float) -> str:
    if punch >= 0.7:
        return "tight, punchy transients"
    if punch >= 0.45:
        return "moderate punch"
    if attack_ms > 45.0:
        return "soft, rounded transients"
    return "gentle transients"


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo < EPS:
        return np.full_like(x, 0.5, dtype=np.float64)
    return (x.astype(np.float64) - lo) / (hi - lo)
