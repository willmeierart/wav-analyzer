"""Local ML stem separation (Demucs) — the foundation of the opt-in deep pass.

Separates a mixdown into drums / bass / vocals / other entirely on-device
(Apple MPS / CUDA / CPU). Results are cached to disk keyed by file content so a
track is only ever separated once: the cached stem WAVs double as playable
audio for the per-stem visualizer.

This is heavy (PyTorch + ~hundreds of MB of weights), so it lives behind the
optional ``ml`` extra and is only imported when the deep pass actually runs.
The fast deterministic engine never touches this module.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .loader import LoadedAudio

logger = logging.getLogger("wav_analyzer.stems")

STEM_NAMES = ("drums", "bass", "vocals", "other")
_MODEL_NAME = os.getenv("WAV_ANALYZER_DEMUCS_MODEL", "htdemucs")

# User-facing display names for the separated stems (single source of truth for
# every prose layer: story, stem mud/masking notes, quality recommendations).
# Demucs always separates drums/bass/vocals/other, but on instrumental
# electronic tracks the "vocals" stem actually captures the lead / top-line
# melodic content, so it is DISPLAYED as "Lead / Melody". The internal stem key
# stays "vocals" (see STEM_NAMES) for model compatibility — only the display
# name changes. The non-vocal names are kept lowercase so they read naturally
# mid-sentence in the generated prose ("drums and bass and Lead / Melody ...").
STEM_DISPLAY = {
    "drums": "drums",
    "bass": "bass",
    "vocals": "Lead / Melody",
    "other": "synths & pads",
}


def stem_display(name: str) -> str:
    """User-facing display label for a Demucs stem key (key itself unchanged)."""
    return STEM_DISPLAY.get(name, name)


@dataclass
class StemSet:
    """Separated stems, each as a canonical LoadedAudio at the model rate."""

    stems: dict[str, LoadedAudio]
    sample_rate: int
    model: str
    cache_dir: Path


def _cache_root() -> Path:
    env = os.environ.get("WAV_ANALYZER_STEM_CACHE")
    base = Path(env) if env else Path(__file__).resolve().parents[2] / "stem_cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _file_key(path: Path) -> str:
    """Content hash (+ model name) so identical audio reuses cached stems."""
    h = hashlib.sha1()
    h.update(_MODEL_NAME.encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_device() -> str:
    """Best available torch device: Apple MPS > CUDA > CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load_model():
    """Load + cache the Demucs model (expensive; do it once per process)."""
    from demucs.pretrained import get_model

    model = get_model(_MODEL_NAME)
    model.eval()
    return model


def _read_for_demucs(path: Path, target_sr: int):
    """Load audio as a (channels=2, samples) float32 tensor at the model rate.

    Uses soundfile for decoding (torchaudio 2.11 delegates file IO to the
    optional torchcodec package, which we deliberately avoid depending on).
    """
    import soundfile as sf
    import torch
    import torchaudio

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, channels)
    wav = torch.from_numpy(np.ascontiguousarray(data.T))  # (channels, frames)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.to(torch.float32)


def _stems_from_cache(cache_dir: Path) -> dict[str, LoadedAudio] | None:
    import soundfile as sf

    out: dict[str, LoadedAudio] = {}
    for name in STEM_NAMES:
        fp = cache_dir / f"{name}.wav"
        if not fp.exists():
            return None
        data, sr = sf.read(str(fp), dtype="float32", always_2d=True)
        samples = np.ascontiguousarray(data.T)
        out[name] = LoadedAudio(
            samples=samples,
            sample_rate=int(sr),
            channels=int(samples.shape[0]),
            frames=int(samples.shape[1]),
            bit_depth=32,
            codec="WAV/FLOAT",
            filename=f"{name}.wav",
        )
    return out


def separate(path: str | Path, *, use_cache: bool = True) -> StemSet:
    """Separate ``path`` into stems, using the on-disk cache when available."""
    import torch
    from demucs.apply import apply_model

    src = Path(path)
    key = _file_key(src)
    cache_dir = _cache_root() / key
    cache_dir.mkdir(parents=True, exist_ok=True)

    if use_cache:
        cached = _stems_from_cache(cache_dir)
        if cached is not None:
            logger.info("stems cache hit %s", key)
            return StemSet(cached, cached["drums"].sample_rate, _MODEL_NAME, cache_dir)

    model = _load_model()
    target_sr = int(model.samplerate)
    device = get_device()
    logger.info("separating stems (%s) on %s -> %s", _MODEL_NAME, device, key)

    wav = _read_for_demucs(src, target_sr)
    ref = wav.mean(0)
    std = ref.std() + 1e-8
    mean = ref.mean()
    wav_norm = (wav - mean) / std

    try:
        model.to(device)
        with torch.no_grad():
            est = apply_model(
                model, wav_norm[None], device=device, progress=False, split=True, overlap=0.25
            )[0]
    except Exception as exc:  # MPS can OOM/fault on long files — fall back to CPU.
        logger.warning("stem separation on %s failed (%s); retrying on cpu", device, exc)
        model.to("cpu")
        with torch.no_grad():
            est = apply_model(model, wav_norm[None], device="cpu", progress=False, split=True)[0]

    est = est * std + mean
    model_sources = list(model.sources)  # e.g. ['drums','bass','other','vocals']

    import soundfile as sf

    stems: dict[str, LoadedAudio] = {}
    for name in STEM_NAMES:
        idx = model_sources.index(name)
        arr = est[idx].cpu().numpy().astype(np.float32)  # (channels, samples)
        if use_cache:
            sf.write(str(cache_dir / f"{name}.wav"), arr.T, target_sr, subtype="FLOAT")
        stems[name] = LoadedAudio(
            samples=np.ascontiguousarray(arr),
            sample_rate=target_sr,
            channels=int(arr.shape[0]),
            frames=int(arr.shape[1]),
            bit_depth=32,
            codec="WAV/FLOAT",
            filename=f"{name}.wav",
        )

    return StemSet(stems, target_sr, _MODEL_NAME, cache_dir)
