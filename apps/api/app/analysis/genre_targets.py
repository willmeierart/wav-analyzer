"""Built-in genre / vibe tonal-target presets.

The *baseline* contour is grounded in published long-term-average-spectrum
research, not guessed: a ~-4.53 dB/oct slope from ~90 Hz to 4.5 kHz with a
gradually steeper top (Elowsson & Friberg, 2017; Pestana et al., 2013, AES),
and an extended low end. Each genre is then expressed as small, documented
*deviations* from that measured baseline (e.g. electronic/bass genres push a
more extended low end and a touch more air; lo-fi rolls the top off), since the
literature finds genre differences live mainly in low-end reach and brightness.

These remain approximate references (labelled "heuristic" in the UI). The most
trustworthy target is still a corpus average of real tracks the user picks from
their reference library; that path is honestly labelled "measured from N tracks".

Each preset renders to a 0 dB-peak normalized curve on the shared
``reference_library.REFERENCE_GRID`` so it drops straight into the existing
``analyze_spectral(audio, target_curve=...)`` override path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reference_library import REFERENCE_GRID

# Measured LTAS baseline (see module docstring).
CORNER_HZ = 90.0
KNEE_HZ = 4500.0
HF_EXTRA_SLOPE = -1.6  # additional dB/oct above the knee
DEEP_SUB_SLOPE = -3.0  # dB/oct roll-off below 30 Hz


@dataclass(frozen=True)
class GenrePreset:
    id: str
    label: str
    description: str
    tilt_db_per_oct: float  # slope above the pivot (negative = darker top)
    low_shelf_db: float  # lift below low_shelf_hz
    low_shelf_hz: float
    presence_db: float = 0.0  # Gaussian bump (high-mids) ; negative = scoop
    presence_hz: float = 3000.0
    mid_scoop_db: float = 0.0  # Gaussian dip around mid_scoop_hz (use negative)
    mid_scoop_hz: float = 500.0
    air_db: float = 0.0  # high shelf lift/cut above air_hz
    air_hz: float = 10000.0


# Tuned for the app's focus (melodic / electro / IDM dance) plus common siblings.
PRESETS: tuple[GenrePreset, ...] = (
    GenrePreset(
        id="melodic",
        label="Melodic / Progressive",
        description="Warm, controlled top with solid sub weight — melodic house/techno.",
        tilt_db_per_oct=-4.4,
        low_shelf_db=1.0,
        low_shelf_hz=90.0,
        presence_db=0.5,
        presence_hz=2500.0,
    ),
    GenrePreset(
        id="peak_techno",
        label="Peak-time / Driving Techno",
        description="Dense low-mids, restrained highs — dark, hypnotic, club-focused.",
        tilt_db_per_oct=-4.9,
        low_shelf_db=1.5,
        low_shelf_hz=75.0,
        air_db=-1.0,
        air_hz=11000.0,
    ),
    GenrePreset(
        id="festival",
        label="Festival / Big-room",
        description="Big sub, bright top, slightly scooped mids — main-stage energy.",
        tilt_db_per_oct=-4.1,
        low_shelf_db=2.0,
        low_shelf_hz=70.0,
        presence_db=1.5,
        presence_hz=3500.0,
        mid_scoop_db=-1.5,
        mid_scoop_hz=500.0,
        air_db=1.0,
        air_hz=12000.0,
    ),
    GenrePreset(
        id="dnb",
        label="Drum & Bass / Neuro",
        description="Strong sub, fast transients, crisp and bright up top.",
        tilt_db_per_oct=-4.2,
        low_shelf_db=1.5,
        low_shelf_hz=60.0,
        presence_db=1.0,
        presence_hz=3000.0,
        air_db=1.5,
        air_hz=12000.0,
    ),
    GenrePreset(
        id="bass_music",
        label="Bass / Dubstep / Trap",
        description="Huge sub, scooped low-mids, crisp highs — sound-system bass music.",
        tilt_db_per_oct=-4.3,
        low_shelf_db=2.5,
        low_shelf_hz=55.0,
        presence_db=1.0,
        presence_hz=3000.0,
        mid_scoop_db=-2.0,
        mid_scoop_hz=500.0,
        air_db=1.0,
        air_hz=12000.0,
    ),
    GenrePreset(
        id="lofi",
        label="Lo-fi / Chill",
        description="Dark and cozy: gentle sub, rolled-off air — lo-fi/chill/downtempo.",
        tilt_db_per_oct=-5.2,
        low_shelf_db=1.0,
        low_shelf_hz=100.0,
        air_db=-3.0,
        air_hz=9000.0,
    ),
    GenrePreset(
        id="pop",
        label="Pop / Commercial",
        description="Vocal-forward presence and open air with a tighter low end.",
        tilt_db_per_oct=-4.0,
        low_shelf_db=0.5,
        low_shelf_hz=90.0,
        presence_db=2.0,
        presence_hz=3000.0,
        air_db=2.0,
        air_hz=12000.0,
    ),
    GenrePreset(
        id="ambient",
        label="Ambient / Cinematic",
        description="Smooth, gentle slope with minimal shaping — ambient/cinematic beds.",
        tilt_db_per_oct=-4.6,
        low_shelf_db=1.0,
        low_shelf_hz=90.0,
    ),
)

_BY_ID = {p.id: p for p in PRESETS}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_curve(preset: GenrePreset, freqs: np.ndarray | None = None) -> dict:
    """Render a preset to a {freqs, db} curve normalized to a 0 dB peak."""
    f = REFERENCE_GRID if freqs is None else np.asarray(freqs, dtype=np.float64)
    lf = np.log2(np.maximum(f, 1.0))

    # Measured-LTAS baseline: main slope from the low corner, gradually steeper
    # above the knee, with a deep-sub roll-off and a flat extended low end below
    # the corner. `tilt_db_per_oct` is the per-genre main-band slope (~ -4.5).
    db = preset.tilt_db_per_oct * (lf - np.log2(CORNER_HZ))
    db = np.where(f < CORNER_HZ, 0.0, db)
    db = db + np.where(f > KNEE_HZ, HF_EXTRA_SLOPE * (lf - np.log2(KNEE_HZ)), 0.0)
    db = db + np.where(f < 30.0, DEEP_SUB_SLOPE * (np.log2(30.0) - lf), 0.0)

    # Low shelf: full lift well below the corner, tapering to 0 above it.
    db = db + preset.low_shelf_db * (1.0 - _sigmoid((lf - np.log2(preset.low_shelf_hz)) * 2.0))

    # Presence bump / mid scoop: Gaussian in log-frequency (~0.9 octave width).
    if preset.presence_db:
        db = db + preset.presence_db * np.exp(
            -(((lf - np.log2(preset.presence_hz)) / 0.9) ** 2)
        )
    if preset.mid_scoop_db:
        db = db + preset.mid_scoop_db * np.exp(
            -(((lf - np.log2(preset.mid_scoop_hz)) / 0.7) ** 2)
        )

    # Air: high shelf above the corner.
    if preset.air_db:
        db = db + preset.air_db * _sigmoid((lf - np.log2(preset.air_hz)) * 2.0)

    db = db - float(np.max(db))  # normalize to 0 dB peak
    return {
        "freqs": [round(float(x), 2) for x in f],
        "db": [round(float(x), 2) for x in db],
    }


def list_presets() -> list[dict]:
    """All presets as schema-ready dicts (id, label, description, freqs, db)."""
    out: list[dict] = []
    for p in PRESETS:
        curve = build_curve(p)
        out.append(
            {
                "id": p.id,
                "label": p.label,
                "description": p.description,
                "freqs": curve["freqs"],
                "db": curve["db"],
            }
        )
    return out


def get_curve(preset_id: str) -> dict | None:
    """Return the {freqs, db} target curve for a preset id, or None."""
    preset = _BY_ID.get(preset_id)
    if preset is None:
        return None
    return build_curve(preset)
