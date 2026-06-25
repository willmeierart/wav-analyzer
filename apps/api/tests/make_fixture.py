"""Generate a synthetic stereo dance-music-like WAV for testing.

Creates a track with an intro, a breakdown, a build, and a drop so the
arrangement analyzer has real structure to find. Not musical art - just enough
spectral/dynamic/structural variety to exercise every analysis path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BPM = 126.0


def _kick(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    env = np.exp(-t * 18.0)
    freq = 120.0 * np.exp(-t * 30.0) + 45.0
    return (np.sin(2 * np.pi * np.cumsum(freq) / SR) * env).astype(np.float64)


def _hat(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    env = np.exp(-t * 90.0)
    return (np.random.default_rng(0).standard_normal(n) * env * 0.4)


def build_track(seconds: float = 60.0) -> np.ndarray:
    n = int(seconds * SR)
    beat = 60.0 / BPM
    samples_per_beat = int(beat * SR)

    left = np.zeros(n)
    right = np.zeros(n)

    # Sustained melodic pad (stereo-detuned) - harmonic content.
    t = np.arange(n) / SR
    for f, pan in [(220.0, 0.0), (277.18, 0.3), (329.63, -0.3)]:
        tone = 0.08 * np.sin(2 * np.pi * f * t)
        left += tone * (1 - max(0.0, pan))
        right += tone * (1 - max(0.0, -pan))

    klen = int(0.4 * SR)
    kick = _kick(klen)
    hat = _hat(int(0.1 * SR))

    def section(start_s: float, end_s: float, kicks: bool, hats: bool, gain: float):
        s = max(0, int(start_s * SR))
        e = min(n, int(end_s * SR))
        if kicks:
            for pos in range(s, e, samples_per_beat):
                if pos >= n:
                    break
                end = min(pos + klen, n)
                left[pos:end] += kick[: end - pos] * gain
                right[pos:end] += kick[: end - pos] * gain
        if hats:
            for pos in range(s + samples_per_beat // 2, e, samples_per_beat):
                if pos >= n:
                    break
                end = min(pos + hat.size, n)
                left[pos:end] += hat[: end - pos] * gain * 0.5
                right[pos:end] += hat[: end - pos] * gain * 0.5

    # intro (no kick) | drop (kick+hats) | breakdown (no kick) | build | drop
    section(0, 12, kicks=False, hats=False, gain=0.6)
    section(12, 28, kicks=True, hats=True, gain=1.0)
    section(28, 40, kicks=False, hats=False, gain=0.5)
    section(40, 48, kicks=True, hats=True, gain=0.8)  # build-ish
    section(48, 60, kicks=True, hats=True, gain=1.0)

    stereo = np.stack([left, right], axis=1)
    peak = np.max(np.abs(stereo))
    if peak > 0:
        stereo = stereo / peak * 0.89  # leave headroom
    return stereo.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures/synthetic.wav")
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), build_track(args.seconds), SR, subtype="PCM_24")
    print(f"wrote {out} ({args.seconds}s)")


if __name__ == "__main__":
    main()
