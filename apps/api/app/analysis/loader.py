"""Audio decoding into numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Soundfile subtype -> approximate bit depth.
_SUBTYPE_BITS = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


@dataclass
class LoadedAudio:
    """Decoded audio kept in a canonical shape.

    `samples` is float32 with shape (channels, frames). Always at native rate.
    """

    samples: np.ndarray  # (channels, frames), float32 in [-1, 1]
    sample_rate: int
    channels: int
    frames: int
    bit_depth: int | None
    codec: str
    filename: str

    @property
    def duration_sec(self) -> float:
        return self.frames / float(self.sample_rate) if self.sample_rate else 0.0

    @property
    def mono(self) -> np.ndarray:
        """Downmix to a single channel (mean of channels)."""
        if self.channels == 1:
            return self.samples[0]
        return self.samples.mean(axis=0)


def load_audio(path: str | Path) -> LoadedAudio:
    path = Path(path)
    # always_2d -> (frames, channels). dtype float32 keeps memory reasonable.
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    info = sf.info(str(path))

    # Transpose to (channels, frames).
    samples = np.ascontiguousarray(data.T)
    channels = samples.shape[0]
    frames = samples.shape[1]

    bit_depth = _SUBTYPE_BITS.get(info.subtype or "", None)

    return LoadedAudio(
        samples=samples,
        sample_rate=int(sr),
        channels=int(channels),
        frames=int(frames),
        bit_depth=bit_depth,
        codec=f"{info.format}/{info.subtype}",
        filename=path.name,
    )
