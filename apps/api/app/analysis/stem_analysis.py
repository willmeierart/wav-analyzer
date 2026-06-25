"""Per-stem metrics + mud/masking localization built on separated stems.

Every number here comes from the *same* deterministic DSP the main engine uses
(band powers, centroid, crest) — applied per stem. The ML only decides *which
audio* goes into each bucket; the measurements stay trustworthy. This is what
turns "it feels muddy" into "the bass stem owns the 250-500 Hz low-mids and is
fighting the 'other' bus there".
"""

from __future__ import annotations

import numpy as np

from .dsp import EPS, db
from .loader import LoadedAudio
from .spectral import BANDS
from .stems import StemSet, stem_display
from .waveform import compute_waveform

_NFFT = 4096


def _psd(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    if mono.size < _NFFT:
        mono = np.pad(mono, (0, _NFFT - mono.size))
    hop = _NFFT // 2
    window = np.hanning(_NFFT)
    n_frames = max(1, 1 + (mono.size - _NFFT) // hop)
    acc = np.zeros(_NFFT // 2 + 1, dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + _NFFT]
        if seg.size < _NFFT:
            seg = np.pad(seg, (0, _NFFT - seg.size))
        acc += np.abs(np.fft.rfft(seg * window)) ** 2
    acc /= n_frames
    freqs = np.fft.rfftfreq(_NFFT, 1.0 / sr)
    return freqs, acc


def _band_powers(freqs: np.ndarray, psd: np.ndarray) -> dict[str, float]:
    """Linear power summed within each named band."""
    out: dict[str, float] = {}
    for bid, _label, lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out[bid] = float(np.sum(psd[mask]))
    return out


def _stem_metrics(name: str, audio: LoadedAudio) -> dict:
    mono = audio.mono.astype(np.float64)
    rms = float(np.sqrt(np.mean(mono**2) + EPS))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    freqs, psd = _psd(mono, audio.sample_rate)
    centroid = float(np.sum(freqs * psd) / max(np.sum(psd), EPS))
    band_pow = _band_powers(freqs, psd)
    total = sum(band_pow.values()) + EPS
    bands = [
        {
            "id": bid,
            "label": label,
            "db": round(db(band_pow[bid]), 2),
            "sharePct": round(100.0 * band_pow[bid] / total, 1),
        }
        for bid, label, _lo, _hi in BANDS
    ]
    return {
        "name": name,
        "levelDb": round(db(rms), 2),
        "peakDb": round(db(peak), 2),
        "crestDb": round(db(peak) - db(rms), 2),
        "centroidHz": round(centroid, 1),
        "bands": bands,
        "rms": rms,  # interim, stripped before output
        "bandPow": band_pow,  # interim, stripped before output
        "waveform": compute_waveform(audio, columns=1400),
    }


def _localize_mud(metrics: list[dict]) -> dict:
    """Which stem contributes the most *actual* 250-500 Hz energy to the mix.

    Ranked by absolute low-mid power (not intra-stem share) so a quiet stem that
    happens to be low-mid-heavy on its own isn't unfairly blamed for mud.
    """
    mix_low_mid = sum(m["bandPow"].get("low_mid", 0.0) for m in metrics) + EPS
    worst = None
    for m in metrics:
        lm = m["bandPow"].get("low_mid", 0.0)
        contrib = 100.0 * lm / mix_low_mid  # share of the mix's low-mids
        if worst is None or contrib > worst["lowMidContribPct"]:
            worst = {"stem": m["name"], "lowMidContribPct": round(contrib, 1)}
    if worst is None:
        return {}
    # ``stem`` stays the raw Demucs key (an identifier other layers match on);
    # the human note uses the user-facing display label.
    disp = stem_display(worst["stem"])
    note = (
        f"The {disp} stem supplies most of the mix's 250-500 Hz energy "
        f"({worst['lowMidContribPct']}% of the low-mids). If it reads muddy, a "
        f"gentle dip there on the {disp} is the first place to look."
    )
    worst["note"] = note
    return worst


def _detect_masking(metrics: list[dict]) -> list[dict]:
    """Bands where two stems both spend a large share of their energy = collision."""
    out: list[dict] = []
    for bid, label, _lo, _hi in BANDS:
        contenders = []
        for m in metrics:
            total = sum(m["bandPow"].values()) + EPS
            share = m["bandPow"].get(bid, 0.0) / total
            if share > 0.18:  # this band is a meaningful part of the stem
                contenders.append((m["name"], round(100.0 * share, 1)))
        if len(contenders) >= 2:
            contenders.sort(key=lambda c: -c[1])
            # ``stems`` stays raw keys (identifiers); the note uses display names.
            names = " + ".join(stem_display(c[0]) for c in contenders[:3])
            out.append(
                {
                    "bandId": bid,
                    "bandLabel": label,
                    "stems": [c[0] for c in contenders[:3]],
                    "note": (
                        f"{names} are all crowding the {label.lower()} — carve a little "
                        "space (complementary EQ / sidechain) so one leads there."
                    ),
                }
            )
    # Most-contended bands first.
    out.sort(key=lambda d: -len(d["stems"]))
    return out[:4]


def analyze_stems(stem_set: StemSet) -> dict:
    """Full per-stem report: metrics, energy share, mud + masking, and viz data."""
    metrics = [_stem_metrics(name, audio) for name, audio in stem_set.stems.items()]

    total_energy = sum(m["rms"] ** 2 for m in metrics) + EPS
    for m in metrics:
        m["energySharePct"] = round(100.0 * (m["rms"] ** 2) / total_energy, 1)

    mud = _localize_mud(metrics)
    masking = _detect_masking(metrics)

    # Strip interim fields not meant for the API surface.
    for m in metrics:
        m.pop("rms", None)
        m.pop("bandPow", None)

    return {
        "model": stem_set.model,
        "sampleRate": stem_set.sample_rate,
        "stems": metrics,
        "mud": mud,
        "masking": masking,
    }
