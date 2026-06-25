"""CLAP audio-text embeddings — the learned-perception layer (opt-in, on-device).

CLAP maps audio and text into a shared space, which gives us three things the
pure-DSP engine can't:

1. reference similarity (cosine distance between tracks / to a corpus centroid);
2. an auto genre-target suggestion (which genre prompt the track sits closest to);
3. contrastive "vibe" descriptors (clean vs muddy, bright vs dark, ...), scored
   as a *margin* between antonym prompts rather than a raw absolute score, which
   is far more stable.

Everything here is INFERRED and confidence-gated — it describes character, it
does not measure it. Runs locally via HuggingFace transformers; no tokens.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from .loader import LoadedAudio

logger = logging.getLogger("wav_analyzer.embeddings")

_MODEL_ID = os.getenv("WAV_ANALYZER_CLAP_MODEL", "laion/clap-htsat-unfused")
_TARGET_SR = 48000
# CLAP/HTSAT was trained on 10 s clips. Its default feature extractor handles a
# longer clip with "feature fusion", which samples RANDOM chunks of the audio —
# so the embedding (and the clean<->muddy clarity margin + genre label derived
# from it) is NON-DETERMINISTIC run-to-run. We instead slice the audio into
# FIXED, dense, non-overlapping 10 s windows and mean-pool their per-window
# embeddings, which is fully reproducible (no random sampling) and covers the
# whole track densely rather than a few random crops. See the calibration log's
# "CLAP clarity caveat".
_WINDOW_SAMPLES = _TARGET_SR * 10  # 480000 = exactly the model's max clip length
# Keep a trailing remainder only when it is a musically meaningful tail; a tiny
# sliver would be dominated by repeat-padding and add noise to the mean-pool.
_MIN_TAIL_SAMPLES = _TARGET_SR  # >= 1 s

# Contrastive descriptor axes: (id, positive prompt, negative prompt).
# Score = cos(audio, positive) - cos(audio, negative); >0 leans positive.
#
# IMPORTANT — these margins are a COARSE FLAG, not a ranking. Validation across
# four tracks showed the SIGN of the clarity margin reliably separates a clean
# mix (positive) from a muddy one (negative), but the MAGNITUDE is small (±~0.2)
# and noisy, so it must NOT be used to order tracks by severity (it wrongly rated
# the least-muddy of three muddy mixes). So we report the sign as a flag and gate
# the descriptor behind confidence: a small |margin| reads "borderline" rather
# than committing to a pole. Genre classification + its confidence (below) are
# trustworthy and are left as-is.
_AXES: tuple[tuple[str, str, str], ...] = (
    ("clarity", "a clean, clear, well-separated mix", "a muddy, cluttered, masked mix"),
    (
        "brightness",
        "a bright, airy mix with crisp highs",
        "a dark, dull mix with rolled-off highs",
    ),
    ("warmth", "a warm, full-bodied mix", "a thin, harsh, brittle mix"),
    (
        "punch",
        "a punchy, dynamic mix with strong transients",
        "a flat, lifeless, over-compressed mix",
    ),
    ("space", "a wide, spacious, three-dimensional mix", "a narrow, flat, congested mix"),
)

# Genre prompts -> genre-target preset ids (see genre_targets.py).
_GENRE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("melodic", "melodic house and progressive techno"),
    ("peak_techno", "dark driving peak-time techno"),
    ("festival", "big-room festival EDM"),
    ("dnb", "drum and bass with heavy sub bass"),
    ("bass_music", "dubstep and trap bass music"),
    ("lofi", "lo-fi chill downtempo beats"),
    ("pop", "polished commercial pop"),
    ("ambient", "ambient cinematic soundscape"),
)


# A contrastive margin smaller than this (in cosine-difference units) is too weak
# to trust the pole it leans toward, so the descriptor reads "borderline" instead
# of "clean"/"muddy"/etc. Calibrated so a small lean like blue's clarity ~0.06
# (which mis-ordered as "less muddy") is treated as undecided, while a clear lean
# like Pinwheel's +0.12 or castaway's -0.16 still commits.
_DESCRIPTOR_BORDERLINE = 0.08
# A margin at/above this is treated as a fully confident lean; between the two
# the confidence scales. (Wider than the old 0.05 scale, which saturated for
# borderline margins and reported high confidence on a near-coin-flip.)
_DESCRIPTOR_DECISIVE = 0.15


def _device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load():
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(_MODEL_ID)
    processor = ClapProcessor.from_pretrained(_MODEL_ID)
    model.eval()
    return model, processor


def _to_48k_mono(audio: LoadedAudio) -> np.ndarray:
    import torch
    import torchaudio

    mono = audio.mono.astype("float32")
    if audio.sample_rate != _TARGET_SR:
        t = torch.from_numpy(np.ascontiguousarray(mono))[None]
        t = torchaudio.functional.resample(t, audio.sample_rate, _TARGET_SR)
        mono = t[0].numpy()
    return mono


def _l2(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _features_to_mat(out) -> np.ndarray:
    """Extract a (n, dim) float64 matrix from a CLAP feature output.

    transformers >=5 returns a pooled-output object; older versions return a
    tensor directly. Handle both.
    """
    tensor = getattr(out, "pooler_output", out)
    arr = tensor.detach().cpu().numpy().astype("float64")
    return arr.reshape(-1, arr.shape[-1])


def _fixed_windows(mono: np.ndarray) -> list[np.ndarray]:
    """Fixed, dense, non-overlapping 10 s windows over the whole clip.

    Each window is at most the model's max clip length, so the feature extractor
    never triggers its RANDOM feature-fusion sampling — making the resulting
    embedding deterministic. A short clip yields a single window; a trailing
    remainder is kept only when it is at least ``_MIN_TAIL_SAMPLES`` long.
    """
    if mono.size <= _WINDOW_SAMPLES:
        return [mono]
    n_full = mono.size // _WINDOW_SAMPLES
    windows = [mono[i * _WINDOW_SAMPLES : (i + 1) * _WINDOW_SAMPLES] for i in range(n_full)]
    tail = mono[n_full * _WINDOW_SAMPLES :]
    if tail.size >= _MIN_TAIL_SAMPLES:
        windows.append(tail)
    return windows


def embed_audio(audio: LoadedAudio) -> np.ndarray:
    """Deterministic L2-normalized CLAP audio embedding (float64 vector).

    Embeds FIXED, dense, non-overlapping 10 s windows (no random feature-fusion
    sampling) and mean-pools them, so the same file always yields the same
    embedding — and therefore the same clarity margin and genre label — across
    runs.
    """
    import torch

    model, processor = _load()
    mono = _to_48k_mono(audio)
    embs: list[np.ndarray] = []
    for window in _fixed_windows(mono):
        inputs = processor(audio=window, sampling_rate=_TARGET_SR, return_tensors="pt")
        with torch.no_grad():
            feats = model.get_audio_features(**inputs)
        embs.append(_features_to_mat(feats).mean(axis=0))
    pooled = np.mean(np.stack(embs, axis=0), axis=0)
    return _l2(pooled)


@lru_cache(maxsize=8)
def _embed_text_cached(prompts: tuple[str, ...]) -> tuple:
    import torch

    model, processor = _load()
    inputs = processor(text=list(prompts), return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    mat = _l2(_features_to_mat(feats))
    return tuple(map(tuple, mat))  # hashable cache value


def _embed_text(prompts: tuple[str, ...]) -> np.ndarray:
    return np.asarray(_embed_text_cached(prompts), dtype=np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_l2(a), _l2(b)))


def descriptor_axes(audio_emb: np.ndarray) -> list[dict]:
    """Contrastive vibe descriptors, scored as antonym-prompt margins.

    The margin's SIGN is a coarse flag (which pole the track leans toward); its
    MAGNITUDE is noisy and is deliberately NOT used to rank tracks. A margin too
    small to trust reads "borderline" instead of committing to a pole, and the
    confidence reflects how decisive the lean is. The raw ``score`` (margin) is
    still surfaced for transparency/audit, not for ordering.
    """
    pos = _embed_text(tuple(a[1] for a in _AXES))
    neg = _embed_text(tuple(a[2] for a in _AXES))
    out: list[dict] = []
    for i, (aid, pos_p, neg_p) in enumerate(_AXES):
        margin = float(np.dot(audio_emb, pos[i]) - np.dot(audio_emb, neg[i]))
        pos_word = pos_p.split(",")[0].replace("a ", "").strip()
        neg_word = neg_p.split(",")[0].replace("a ", "").strip()
        if abs(margin) < _DESCRIPTOR_BORDERLINE:
            # Too weak to trust the pole: report it as undecided, not a verdict.
            leaning = f"borderline ({pos_word} vs {neg_word})"
        else:
            leaning = pos_word if margin >= 0 else neg_word
        out.append(
            {
                "id": aid,
                "score": round(margin, 4),  # >0 = positive pole (sign = coarse flag)
                "leaning": leaning,
                # Confidence from how decisively the margin clears the borderline
                # band; a near-coin-flip lean now reports low confidence.
                "confidence": round(min(1.0, abs(margin) / _DESCRIPTOR_DECISIVE) * 0.6 + 0.2, 2),
            }
        )
    return out


def classify_genre(audio_emb: np.ndarray) -> dict:
    """Closest genre-target preset by CLAP similarity (a suggestion, not a verdict)."""
    mat = _embed_text(tuple(p for _id, p in _GENRE_PROMPTS))
    sims = mat @ audio_emb
    order = np.argsort(-sims)
    ranked = [
        {
            "id": _GENRE_PROMPTS[i][0],
            "prompt": _GENRE_PROMPTS[i][1],
            "similarity": round(float(sims[i]), 4),
        }
        for i in order
    ]
    top = ranked[0]
    margin = float(sims[order[0]] - sims[order[1]]) if len(order) > 1 else 0.0
    return {
        "suggestedTargetId": top["id"],
        "confidence": round(min(1.0, margin / 0.05) * 0.6 + 0.2, 2),
        "ranked": ranked[:4],
    }


def analyze_embedding(audio: LoadedAudio) -> dict:
    """Full learned-perception read for one track."""
    emb = embed_audio(audio)
    return {
        "model": _MODEL_ID,
        "embedding": [round(float(x), 5) for x in emb],
        "descriptors": descriptor_axes(emb),
        "genre": classify_genre(emb),
    }
