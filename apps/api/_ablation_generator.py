#!/usr/bin/env python
"""Synthetic single-flaw ABLATION generator (offline negative-data infra).

The grader (:mod:`app.analysis.quality`) is a transparent, hand-tuned THRESHOLD
system, so it does not learn from data — but it badly needs *labelled* negatives
to (a) place its thresholds with confidence and (b) prove a known flaw is caught.
The corpus has only 3 real negative anchors, far too few to estimate a
false-negative rate.

This script manufactures the cheapest, most perfectly-labelled negatives
possible: it takes a handful of *known-good* corpus masters and renders versions
with exactly ONE variable ruined, offline, using only numpy/scipy/soundfile. One
axis is changed from a known-good source, so each output is a clean
threshold-calibration probe and a deterministic regression fixture.

Flaws rendered (each maps to a specific quality.py sub-score / threshold — see
``_negative_data_plan.md`` for the full map):

  mud         +N dB peaking bell at ~300 Hz   -> tonal MUD_GOOD_RATIO
  rumble      inject sub-30 Hz energy          -> tonal/low_end/cleanliness RUMBLE_*
  crushed     brick-wall peak-limit (squash)   -> dynamics DR/PLR/CREST + PUNCH
  narrow      collapse stereo sides to mono    -> stereo WIDTH_*
  bass_phase  polarity-flip one bass channel   -> low_end BASS_CORR_* + stereo CORR
  harsh       +N dB peaking bell at ~3 kHz     -> tonal HARSH_*_SHARE + tilt

Outputs WAVs to ``_ablations/`` and a manifest ``_ablations/_ablation_manifest.json``
plus a corpus-shaped ``_negative_manifest.json`` (seeded with the ablations; the
``fast`` metric blocks are filled in by ``_negative_validation.py``).

Throwaway / offline: prefix ``_``; never imported by the product. Deterministic
(fixed RNG seed) so fixtures are byte-stable across runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

API_DIR = Path(__file__).resolve().parent
MANIFEST = API_DIR / "_corpus_manifest.json"
GOOD_AUDIO = API_DIR / "reference_library" / "audio"
OUT_DIR = API_DIR / "_ablations"
ABLATION_MANIFEST = OUT_DIR / "_ablation_manifest.json"
NEGATIVE_MANIFEST = API_DIR / "_negative_manifest.json"

# Reproducible noise for the rumble injection.
_RNG_SEED = 1234

# Five representative good masters spanning the corpus archetypes (club/peak,
# melodic/storytelling, lo-fi/soft). Chosen for clean baselines so a single
# rendered flaw is unambiguous. ids are reference_library ids (audio at
# reference_library/audio/<id>.wav).
SOURCES = [
    ("9b42d6cceb", "04-ct_kidobo-racing_thoughts", "peak_techno"),  # tight, punchy, clean
    ("3e6f6db4a9", "01 - Co3mo3", "club"),                          # loud, deep low end
    ("b2ed8a3ca4", "James Shinra - Pinwheel", "melodic"),           # warm, clean reference
    ("4345651dca", "04 No Rat", "melodic_soft"),                    # smooth, un-punchy A+
    ("07d59e0d1a", "10 - Do Something to Forget", "lofi"),          # dark/soft A+
]

# The single source that also gets the EXTREME rung (a far-past-threshold probe
# to bracket where the grader's threshold fully saturates).
RAMP_SOURCE_ID = "b2ed8a3ca4"

# Severity TIERS per flaw. Two tiers are rendered for EVERY source:
#   - "subtle": a competent mixer's borderline, needs-a-touch flaw — the
#     REALISTIC negative. These are designed to sit NEAR the good/bad boundary
#     (some only just trip a threshold, some land just inside the good band), so
#     the harness can measure whether the grader discriminates good-but-imperfect
#     from genuinely-good, and the classifier can study the soft boundary.
#   - "strong": an obvious, single-variable flaw — a clean threshold-calibration
#     probe and regression fixture (these are SUPPOSED to fire).
# A third "extreme" tier is rendered only for the ramp source, to see where each
# threshold fully saturates.
FLAW_SEVERITIES = {
    # mud / harsh: peaking-bell gain in dB.
    "mud": {"subtle": 2.5, "strong": 6.0, "extreme": 9.0},
    "harsh": {"subtle": 3.0, "strong": 6.0, "extreme": 10.0},
    # rumble: target sub-30 Hz level RELATIVE to the 30-120 Hz bass band (dB).
    # Less negative = more rumble. Good corpus median ~ -27, p90 ~ -20; the
    # RUMBLE_GOOD_DB edge is -15, so the subtle rung (-14) only just trips it.
    "rumble": {"subtle": -14.0, "strong": -8.0, "extreme": -3.0},
    # crushed: drive in dB into a soft saturator (collapses crest/DR/PLR). The
    # subtle rung (4 dB) only gently over-compresses (crest ~11, still above the
    # CREST_GOOD floor of 8) — a competent-but-hot master, not a brick wall.
    "crushed": {"subtle": 4.0, "strong": 12.0, "extreme": 18.0},
    # narrow: side-channel scale (1.0 = untouched, 0.0 = mono). Subtle = a touch
    # narrowed (0.6) rather than collapsed.
    "narrow": {"subtle": 0.6, "strong": 0.15, "extreme": 0.0},
    # bass_phase: low-band polarity scale on ONE channel (-1 = full flip). Subtle
    # = a partial phase smear (-0.25), not a hard polarity inversion.
    "bass_phase": {"subtle": -0.25, "strong": -0.85, "extreme": -1.0},
}

# Which tiers each source gets. Every source gets subtle+strong; only the ramp
# source additionally gets extreme.
TIERS_ALL = ["subtle", "strong"]
TIERS_RAMP = ["subtle", "strong", "extreme"]

FLAWS = list(FLAW_SEVERITIES.keys())


# --------------------------------------------------------------------------- #
# Biquad helpers (RBJ audio-EQ cookbook), applied per channel via lfilter.    #
# --------------------------------------------------------------------------- #
def _peaking(fs: float, f0: float, gain_db: float, q: float):
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    b = np.array([1 + alpha * a, -2 * cw, 1 - alpha * a])
    av = np.array([1 + alpha / a, -2 * cw, 1 - alpha / a])
    return b / av[0], av / av[0]


def _apply_biquad(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Apply a biquad to every channel of a (frames, channels) buffer."""
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = signal.lfilter(b, a, x[:, ch])
    return out


def _butter_sos(fs: float, cutoff: float, btype: str, order: int = 4):
    return signal.butter(order, cutoff / (fs / 2.0), btype=btype, output="sos")


def _band_rms(x_mono: np.ndarray, fs: float, lo: float, hi: float) -> float:
    sos = signal.butter(4, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band", output="sos")
    y = signal.sosfilt(sos, x_mono)
    return float(np.sqrt(np.mean(y * y) + 1e-20))


# --------------------------------------------------------------------------- #
# Flaw renderers. Each takes (audio, fs, param) and returns the ruined buffer. #
# --------------------------------------------------------------------------- #
def render_mud(x: np.ndarray, fs: float, gain_db: float) -> np.ndarray:
    b, a = _peaking(fs, 300.0, gain_db, q=1.0)
    return _apply_biquad(x, b, a)


def render_harsh(x: np.ndarray, fs: float, gain_db: float) -> np.ndarray:
    b, a = _peaking(fs, 3000.0, gain_db, q=1.0)
    return _apply_biquad(x, b, a)


def render_rumble(x: np.ndarray, fs: float, target_db: float) -> np.ndarray:
    """Inject sub-30 Hz rumble at ``target_db`` relative to the 30-120 Hz bass.

    Simulates bypassing the sub high-pass: deterministic low-passed noise (a few
    discrete low tones + noise floor) is added below ~28 Hz at a level keyed to
    the track's own bass band, so the resulting sub/bass ratio lands near
    ``target_db`` regardless of how much sub the source already had.
    """
    mono = x.mean(axis=1)
    bass_rms = _band_rms(mono, fs, 30.0, 120.0)
    rng = np.random.default_rng(_RNG_SEED)
    n = x.shape[0]
    noise = rng.standard_normal(n)
    sos = _butter_sos(fs, 28.0, "low", order=6)
    sub = signal.sosfilt(sos, noise)
    # A couple of discrete sub tones make it a realistic "untamed sub" rather
    # than pure noise, and guarantee energy right in the <30 Hz region.
    t = np.arange(n) / fs
    sub = sub + 0.6 * np.sin(2 * np.pi * 18.0 * t) + 0.4 * np.sin(2 * np.pi * 24.0 * t)
    sub_rms = float(np.sqrt(np.mean(sub * sub) + 1e-20))
    target = bass_rms * (10.0 ** (target_db / 20.0))
    sub = sub * (target / sub_rms)
    out = x + sub[:, None]
    return out


def render_crushed(x: np.ndarray, fs: float, drive_db: float) -> np.ndarray:
    """Over-compressed / "loudness-warred" master: squash the crest factor.

    A pure feed-forward peak limiter that is re-normalised afterwards is a near
    no-op on the crest factor (it pulls the body down by the same drive it pushes
    the peaks up). To genuinely collapse the macro-dynamics we instead drive into
    a soft saturator (``tanh``): the curve clamps the peaks while passing the
    body, so RMS rises toward the ceiling and crest factor / DR / PLR collapse —
    exactly the over-limited signature the dynamics FLOOR is meant to catch.
    Validated (Pinwheel): 6 dB -> crest 9.8/DR 8.1, 12 dB -> crest 6.4/DR 4.8,
    18 dB -> crest 3.9/DR 2.7. Re-normalised to -0.3 dBFS (no hard clipping).
    """
    drive = 10.0 ** (drive_db / 20.0)
    peak = float(np.max(np.abs(x)) + 1e-12)
    y = np.tanh(drive * x / peak)
    out_peak = float(np.max(np.abs(y)) + 1e-12)
    return y * (10.0 ** (-0.3 / 20.0) / out_peak)


def render_narrow(x: np.ndarray, fs: float, side_scale: float) -> np.ndarray:
    if x.shape[1] < 2:
        return x.copy()
    left, right = x[:, 0], x[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right) * side_scale
    out = np.empty_like(x)
    out[:, 0] = mid + side
    out[:, 1] = mid - side
    return out


def render_bass_phase(x: np.ndarray, fs: float, low_scale: float) -> np.ndarray:
    """Flip the polarity of ONE channel's low band (out-of-phase bass)."""
    if x.shape[1] < 2:
        return x.copy()
    sos = _butter_sos(fs, 120.0, "low", order=4)
    out = x.copy()
    right = x[:, 1]
    low = signal.sosfilt(sos, right)
    high = right - low
    out[:, 1] = high + low_scale * low
    return out


RENDERERS = {
    "mud": render_mud,
    "harsh": render_harsh,
    "rumble": render_rumble,
    "crushed": render_crushed,
    "narrow": render_narrow,
    "bass_phase": render_bass_phase,
}


def _safe_write(path: Path, x: np.ndarray, fs: int) -> None:
    """Write a WAV, peak-limiting only to avoid hard inter-sample overflow.

    We deliberately do NOT loudness-normalise (that would erase the flaw) — only
    a safety scale-down if a renderer pushed past full scale, so soundfile's PCM
    write doesn't wrap.
    """
    peak = float(np.max(np.abs(x)) + 1e-12)
    if peak > 0.999:
        x = x * (0.999 / peak)
    sf.write(str(path), x.astype(np.float32), fs, subtype="PCM_24")


def _plan() -> list[dict]:
    """The (source, flaw, tier) matrix to render."""
    plan: list[dict] = []
    for sid, sname, arch in SOURCES:
        tiers = TIERS_RAMP if sid == RAMP_SOURCE_ID else TIERS_ALL
        for flaw in FLAWS:
            for tier in tiers:
                plan.append(
                    {
                        "sourceId": sid,
                        "sourceName": sname,
                        "sourceArchetype": arch,
                        "flaw": flaw,
                        "severity": tier,
                        "tier": tier,
                        "param": FLAW_SEVERITIES[flaw][tier],
                    }
                )
    return plan


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    plan = _plan()
    entries: list[dict] = []
    cache: dict[str, np.ndarray] = {}

    print(f"Rendering {len(plan)} single-flaw ablations from {len(SOURCES)} sources...")
    for item in plan:
        sid = item["sourceId"]
        src_path = GOOD_AUDIO / f"{sid}.wav"
        if not src_path.exists():
            print(f"  MISSING source audio: {src_path}")
            continue
        if sid not in cache:
            data, fs = sf.read(str(src_path), dtype="float64", always_2d=True)
            cache[sid] = data
            cache[f"{sid}__fs"] = fs
        x = cache[sid]
        fs = int(cache[f"{sid}__fs"])

        ruined = RENDERERS[item["flaw"]](x, fs, item["param"])
        out_name = f"{sid}__{item['flaw']}__{item['severity']}.wav"
        out_path = OUT_DIR / out_name
        _safe_write(out_path, ruined, fs)

        neg_id = f"{sid}__{item['flaw']}__{item['severity']}"
        entries.append(
            {
                "id": neg_id,
                "name": f"{item['sourceName']} [{item['flaw']}/{item['severity']}]",
                "audioFile": str(out_path),
                "sourceId": sid,
                "sourceName": item["sourceName"],
                "sourceArchetype": item["sourceArchetype"],
                "flaw": item["flaw"],
                "severity": item["severity"],
                "tier": item["tier"],
                "param": item["param"],
            }
        )
        print(f"  + {out_name}")

    ABLATION_MANIFEST.write_text(json.dumps({"ablations": entries}, indent=2))
    _write_negative_manifest(entries)
    print(f"\nWrote {len(entries)} ablations to {OUT_DIR}")
    print(f"Ablation manifest -> {ABLATION_MANIFEST}")
    print(f"Negative manifest -> {NEGATIVE_MANIFEST}")


def _write_negative_manifest(entries: list[dict]) -> None:
    """Seed the corpus-shaped negative manifest with the synthetic ablations.

    Mirrors ``_corpus_manifest.json`` (top-level counts + ``tracks`` list) but
    every track is ``kind="negative"`` and carries the extra ``flawTags`` /
    ``flawSeverity`` label fields. The ``fast`` metric block is left null here
    and filled in by ``_negative_validation.py`` (which runs the live analyzer
    over each ablation), so this file is the labelled negative dataset.
    """
    import time as _time

    tracks = []
    for e in entries:
        tracks.append(
            {
                "kind": "negative",
                "source": "synthetic_ablation",
                "id": e["id"],
                "name": e["name"],
                "audioFile": e["audioFile"],
                "sourceId": e["sourceId"],
                "sourceName": e["sourceName"],
                "sourceArchetype": e["sourceArchetype"],
                "flawTags": [e["flaw"]],
                "flawSeverity": e["severity"],
                "flawTier": e["tier"],
                "flawParam": e["param"],
                "fast": None,
                "subscores": None,
            }
        )
    payload = {
        "generatedAt": _time.time(),
        "schema": "mirrors _corpus_manifest.json tracks[] with added flawTags/flawSeverity",
        "counts": {"negative": len(tracks), "synthetic": len(tracks), "real": 0},
        "tracks": tracks,
    }
    NEGATIVE_MANIFEST.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
