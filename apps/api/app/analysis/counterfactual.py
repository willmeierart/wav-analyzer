"""Measured, hallucination-safe "What would fix this?" counterfactuals.

This is the INVERSE of the offline single-flaw ablation worker
(:mod:`_ablation_generator`): instead of rendering a known-good master with one
axis *ruined*, it takes the user's OWN critiqued track, applies ONE targeted
corrective DSP move to the audio for each of its top flagged issues, re-runs only
the relevant FAST analysis, and reports the MEASURED change in the affected
metric and quality sub-score (e.g. "-3 dB bell @ 300 Hz -> low-mid mud
2.1x->1.4x, tonal 71->86").

Design rules (all enforced here):

* **Measured, never promised.** Every ``before``/``after`` number is produced by
  actually applying the move and re-running the analyzer; the framing is "the
  estimated effect of THIS specific move", not a guarantee.
* **Inverse of the ablation DSP.** The corrective moves mirror the offline
  worker's deterministic biquad/HPF/stereo helpers — where the ablation BOOSTS a
  bell we CUT it, where it injects sub-rumble we high-pass it, where it collapses
  or flips the low end we re-mono it, where it narrows we widen. Consistency with
  how the flaws were modeled keeps the corrections honest.
* **Auxiliary only.** This NEVER changes the base grade and NEVER mutates the
  scoring in :mod:`app.analysis.quality` — it only CALLS the existing fast
  analyzers + sub-score builders. References (gold standards) never get
  counterfactuals (the caller suppresses them, mirroring how recommendations are
  suppressed for references).
* **Cheap.** Only the FAST path is used (no deep/stems/Demucs), the audio is
  truncated to a modest window, and each move re-runs ONLY the one analyzer it
  affects, so the whole pass is a handful of FFT/biquad passes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

from ..schema import CounterfactualReport, CounterfactualSuggestion
from .loader import LoadedAudio, load_audio
from .quality import (
    BASS_CORR_GOOD,
    HARSH_GOOD_RATIO,
    MUD_GOOD_RATIO,
    RUMBLE_GOOD_DB,
    WIDTH_GOOD_LO,
    _score_low_end,
    _score_stereo,
    _score_tonal,
)
from .spectral import analyze_spectral
from .stereo import analyze_stereo

_LOG = logging.getLogger(__name__)

# Bump when the moves / defaults change so on-disk caches recompute.
COUNTERFACTUAL_VERSION = 1

# Keep compute modest: analyze at most this many seconds (the body of a track
# carries its tonal/stereo signature; before+after share the same window so the
# delta is apples-to-apples regardless of truncation).
MAX_SECONDS = 90.0

# At most this many suggestions, worst sub-score first.
MAX_SUGGESTIONS = 4

# --- Corrective-move default amounts (the INVERSE of the ablation worker) ----
# A single sensible default per move — enough to clearly register the measured
# effect without being an aggressive "fix everything" move.
MUD_CUT_DB = -3.0  # peaking bell CUT @ 300 Hz (inverse of render_mud's boost)
MUD_FREQ_HZ = 300.0
MUD_Q = 1.0
HARSH_CUT_DB = -3.0  # peaking bell CUT @ 3 kHz (inverse of render_harsh's boost)
HARSH_FREQ_HZ = 3000.0
HARSH_Q = 1.0
RUMBLE_HPF_HZ = 30.0  # high-pass the inaudible sub (inverse of render_rumble)
RUMBLE_HPF_ORDER = 4
BASS_MONO_HZ = 120.0  # collapse the low band to mono (inverse of bass_phase/narrow low)
WIDEN_SCALE = 1.4  # boost mid/side width (inverse of render_narrow's side scale)


# --------------------------------------------------------------------------- #
# DSP helpers — operate on (channels, frames) buffers (LoadedAudio.samples).   #
# Mirror the RBJ-cookbook biquad + butter pattern used by _ablation_generator. #
# --------------------------------------------------------------------------- #
def _peaking(fs: float, f0: float, gain_db: float, q: float):
    """RBJ peaking-EQ biquad (same formulae as the offline ablation worker)."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    b = np.array([1 + alpha * a, -2 * cw, 1 - alpha * a])
    av = np.array([1 + alpha / a, -2 * cw, 1 - alpha / a])
    return b / av[0], av / av[0]


def _apply_biquad(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        out[ch] = signal.lfilter(b, a, x[ch])
    return out


def _correct_mud(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = _peaking(fs, MUD_FREQ_HZ, MUD_CUT_DB, MUD_Q)
    return _apply_biquad(x, b, a)


def _correct_harsh(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = _peaking(fs, HARSH_FREQ_HZ, HARSH_CUT_DB, HARSH_Q)
    return _apply_biquad(x, b, a)


def _correct_rumble(x: np.ndarray, fs: float) -> np.ndarray:
    sos = signal.butter(RUMBLE_HPF_ORDER, RUMBLE_HPF_HZ / (fs / 2.0), btype="high", output="sos")
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        out[ch] = signal.sosfilt(sos, x[ch])
    return out


def _correct_bass_mono(x: np.ndarray, fs: float) -> np.ndarray:
    """Collapse everything below ~120 Hz to mono (fixes out-of-phase/over-wide bass)."""
    if x.shape[0] < 2:
        return x.copy()
    sos = signal.butter(4, BASS_MONO_HZ / (fs / 2.0), btype="low", output="sos")
    left, right = x[0], x[1]
    low_l = signal.sosfilt(sos, left)
    low_r = signal.sosfilt(sos, right)
    mono_low = 0.5 * (low_l + low_r)
    out = x.copy()
    out[0] = (left - low_l) + mono_low
    out[1] = (right - low_r) + mono_low
    return out


def _correct_widen(x: np.ndarray, fs: float) -> np.ndarray:
    if x.shape[0] < 2:
        return x.copy()
    left, right = x[0], x[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right) * WIDEN_SCALE
    out = x.copy()
    out[0] = mid + side
    out[1] = mid - side
    return out


# --------------------------------------------------------------------------- #
# Measurement helpers                                                          #
# --------------------------------------------------------------------------- #
def _mud_harsh_ratios(spectral) -> tuple[float, float]:
    """Mirror quality.py's mud/harsh ratio derivation from a SpectralReport."""
    by_id = {b.id: b.share for b in spectral.bands}
    mid = by_id.get("mid", 0.0)
    low_mid = by_id.get("low_mid", 0.0)
    high_mid = by_id.get("high_mid", 0.0)
    mud = low_mid / mid if mid > 1e-9 else 0.0
    harsh = high_mid / mid if mid > 1e-9 else 0.0
    return mud, harsh


def _with_samples(audio: LoadedAudio, samples: np.ndarray) -> LoadedAudio:
    return replace(audio, samples=np.ascontiguousarray(samples.astype(np.float32)))


def _truncate(audio: LoadedAudio, max_seconds: float) -> LoadedAudio:
    n = int(min(audio.frames, max(1.0, max_seconds * audio.sample_rate)))
    if n >= audio.frames:
        return audio
    return replace(
        audio, samples=np.ascontiguousarray(audio.samples[:, :n]), frames=n
    )


_NOTE = (
    "Each suggestion is the MEASURED effect of one specific corrective move: the "
    "move is applied to your audio and the relevant analysis is re-run. These are "
    "estimates of what that single technique would do — measured, not promised — "
    "so treat them as techniques to try, not prescriptions."
)


# --------------------------------------------------------------------------- #
# Core                                                                         #
# --------------------------------------------------------------------------- #
def compute_counterfactuals(
    audio_path: str | Path,
    *,
    file_hash: str | None = None,
    name: str = "",
    max_seconds: float = MAX_SECONDS,
) -> CounterfactualReport:
    """Produce measured "what would help" projections for ONE of the user's tracks.

    Loads the (truncated) source audio, measures the baseline fast spectral +
    stereo reports and their tonal / low-end / stereo sub-scores, then for each
    issue ACTUALLY FLAGGED for this track applies one corrective move, re-runs
    only the affected analyzer, and records the measured before -> after for the
    relevant metric and sub-score. Capped to a handful, worst-first.

    The base grade is never touched: this only CALLS the existing fast analyzers
    and the (private) quality sub-score builders. ``target_is_trustworthy`` is
    left at the fast-path default (False) so the tonal sub-score matches the fast
    report's guide-mode score.
    """
    audio = _truncate(load_audio(audio_path), max_seconds)
    fs = audio.sample_rate
    x = audio.samples
    stereo_capable = audio.channels >= 2

    # Baseline measurements (one spectral + one stereo pass).
    spectral0 = analyze_spectral(audio)
    stereo0 = analyze_stereo(audio)
    tonal0 = _score_tonal(spectral0)[0].score
    low0 = _score_low_end(spectral0, stereo0)[0].score
    st0 = _score_stereo(stereo0)[0].score
    mud0, harsh0 = _mud_harsh_ratios(spectral0)
    rumble0 = float(spectral0.subRumbleDb)
    bass0 = float(stereo0.bassCorrelation)
    width0 = float(stereo0.widthIndex)

    suggestions: list[CounterfactualSuggestion] = []

    # --- Muddy low-mids: -3 dB bell @ 300 Hz -> re-run spectral, tonal sub ---
    if mud0 > MUD_GOOD_RATIO:
        sp = analyze_spectral(_with_samples(audio, _correct_mud(x, fs)))
        mud_a, _ = _mud_harsh_ratios(sp)
        tonal_a = _score_tonal(sp)[0].score
        suggestions.append(
            CounterfactualSuggestion(
                issue="Muddy low-mids",
                move=f"{MUD_CUT_DB:+.0f} dB bell @ {MUD_FREQ_HZ:.0f} Hz (Q {MUD_Q:.1f})",
                paramDetails=(
                    f"Peaking EQ cut, f0={MUD_FREQ_HZ:.0f} Hz, gain={MUD_CUT_DB:+.1f} dB, "
                    f"Q={MUD_Q:.1f} (inverse of the +dB low-mid ablation bell)."
                ),
                metric="Low-mid mud ratio (250-500 Hz vs mids)",
                unit="x",
                before=round(mud0, 2),
                after=round(mud_a, 2),
                subScore="Tonal balance",
                subScoreBefore=round(tonal0, 1),
                subScoreAfter=round(tonal_a, 1),
            )
        )

    # --- Harsh 2-4 kHz: -3 dB bell @ 3 kHz -> re-run spectral, tonal sub ------
    if harsh0 > HARSH_GOOD_RATIO:
        sp = analyze_spectral(_with_samples(audio, _correct_harsh(x, fs)))
        _, harsh_a = _mud_harsh_ratios(sp)
        tonal_a = _score_tonal(sp)[0].score
        _harsh_khz = HARSH_FREQ_HZ / 1000
        suggestions.append(
            CounterfactualSuggestion(
                issue="Harsh 2-4 kHz high-mids",
                move=f"{HARSH_CUT_DB:+.0f} dB bell @ {_harsh_khz:.0f} kHz (Q {HARSH_Q:.1f})",
                paramDetails=(
                    f"Peaking EQ cut, f0={HARSH_FREQ_HZ:.0f} Hz, gain={HARSH_CUT_DB:+.1f} dB, "
                    f"Q={HARSH_Q:.1f} (inverse of the +dB high-mid harshness bell)."
                ),
                metric="High-mid harshness ratio (2-4 kHz vs mids)",
                unit="x",
                before=round(harsh0, 2),
                after=round(harsh_a, 2),
                subScore="Tonal balance",
                subScoreBefore=round(tonal0, 1),
                subScoreAfter=round(tonal_a, 1),
            )
        )

    # --- Untamed sub / rumble: HPF @ 30 Hz -> re-run spectral, low-end sub ----
    if rumble0 > RUMBLE_GOOD_DB:
        sp = analyze_spectral(_with_samples(audio, _correct_rumble(x, fs)))
        rumble_a = float(sp.subRumbleDb)
        low_a = _score_low_end(sp, stereo0)[0].score
        suggestions.append(
            CounterfactualSuggestion(
                issue="Untamed sub / rumble",
                move=f"High-pass @ {RUMBLE_HPF_HZ:.0f} Hz (order {RUMBLE_HPF_ORDER})",
                paramDetails=(
                    f"Butterworth high-pass, cutoff={RUMBLE_HPF_HZ:.0f} Hz, "
                    f"order={RUMBLE_HPF_ORDER} (inverse of the sub-rumble injection)."
                ),
                metric="Sub-30 Hz rumble vs bass",
                unit="dB",
                before=round(rumble0, 2),
                after=round(rumble_a, 2),
                subScore="Low-end control",
                subScoreBefore=round(low0, 1),
                subScoreAfter=round(low_a, 1),
            )
        )

    # --- Out-of-phase / over-wide bass: mono < 120 Hz -> re-run stereo, low-end
    if stereo_capable and bass0 < BASS_CORR_GOOD:
        stc = analyze_stereo(_with_samples(audio, _correct_bass_mono(x, fs)))
        bass_a = float(stc.bassCorrelation)
        low_a = _score_low_end(spectral0, stc)[0].score
        suggestions.append(
            CounterfactualSuggestion(
                issue="Out-of-phase / over-wide bass",
                move=f"Mono everything below {BASS_MONO_HZ:.0f} Hz",
                paramDetails=(
                    f"Sum the L/R low band (< {BASS_MONO_HZ:.0f} Hz, 4th-order split) to "
                    "mono (inverse of the low-band polarity-flip / stereo-collapse ablation)."
                ),
                metric="Bass phase correlation",
                unit="",
                before=round(bass0, 2),
                after=round(bass_a, 2),
                subScore="Low-end control",
                subScoreBefore=round(low0, 1),
                subScoreAfter=round(low_a, 1),
            )
        )

    # --- Narrow image: widen mid/side -> re-run stereo, stereo sub -----------
    if stereo_capable and width0 < WIDTH_GOOD_LO:
        stc = analyze_stereo(_with_samples(audio, _correct_widen(x, fs)))
        width_a = float(stc.widthIndex)
        st_a = _score_stereo(stc)[0].score
        suggestions.append(
            CounterfactualSuggestion(
                issue="Narrow stereo image",
                move=f"Widen the sides (mid/side width x{WIDEN_SCALE:.1f})",
                paramDetails=(
                    f"Scale the side (L-R) channel by {WIDEN_SCALE:.1f} (inverse of the "
                    "side-channel collapse ablation). Keep the low end mono."
                ),
                metric="Stereo width index",
                unit="",
                before=round(width0, 2),
                after=round(width_a, 2),
                subScore="Stereo & phase",
                subScoreBefore=round(st0, 1),
                subScoreAfter=round(st_a, 1),
            )
        )

    # Worst sub-score first, capped to a handful (keeps the surface focused).
    suggestions.sort(key=lambda s: s.subScoreBefore)
    suggestions = suggestions[:MAX_SUGGESTIONS]

    return CounterfactualReport(
        fileHash=file_hash,
        name=name,
        note=_NOTE,
        suggestions=suggestions,
    )


# --------------------------------------------------------------------------- #
# Tiny on-disk cache (keyed by content hash + version), mirroring deep_cache.  #
# --------------------------------------------------------------------------- #
def _cache_dir() -> Path:
    from ..history import history_dir  # local import: avoid cycles at module load

    d = history_dir().parent / "counterfactual_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cached_counterfactuals(file_hash: str) -> CounterfactualReport | None:
    """Return a current-version cached projection set for ``file_hash``, if any."""
    if not file_hash:
        return None
    p = _cache_dir() / f"{file_hash}.json"
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if payload.get("version") != COUNTERFACTUAL_VERSION:
        return None
    try:
        return CounterfactualReport.model_validate(payload.get("report") or {})
    except Exception:  # noqa: BLE001 - stale/incompatible cache shape
        return None


def cache_counterfactuals(file_hash: str, report: CounterfactualReport) -> None:
    """Best-effort persist (logged, never raises) so a re-view is instant."""
    if not file_hash:
        return
    try:
        payload = {
            "version": COUNTERFACTUAL_VERSION,
            "report": report.model_dump(mode="json"),
        }
        (_cache_dir() / f"{file_hash}.json").write_text(json.dumps(payload))
    except OSError:
        _LOG.exception("Failed to cache counterfactuals for %s", file_hash)
