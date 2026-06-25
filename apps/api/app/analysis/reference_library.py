"""Reference-track library + corpus-fitted genre target curve.

This is the data layer behind two features:

1. A persistent *library* of reference tracks the user trusts. Each track is
   analyzed once (via :func:`app.analysis.analyzer.analyze_file`) and its
   long-term spectrum + key macro metrics are cached as JSON, so it can be
   reused across sessions without re-analyzing.
2. A *corpus-fitted* genre target curve: the user ticks a subset of the library
   and we average their spectra (and headline metrics) into a single target.
   That average is far more trustworthy than a hand-drawn ideal because it is
   the measured average of real masters the user chose.

Design choices that keep this honest and conflict-free:
- Storage is plain JSON + (optionally) a copied audio file for in-app playback;
  no database, no schema/Pydantic coupling here. The API layer adapts these
  dataclasses into response models.
- Averaging happens on a fixed log-frequency grid so tracks at different sample
  rates line up. The averaged curve is normalized to a 0 dB peak to match the
  convention of the built-in synthetic target.
- If the caller selects nothing (or the library is empty), there is simply no
  corpus target and the analyzer keeps using its built-in synthetic curve,
  which remains the trustworthy default.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

_LOG = logging.getLogger(__name__)

# Fixed log-frequency grid (20 Hz .. 20 kHz) used to align spectra of tracks
# recorded at different sample rates before averaging.
GRID_FMIN = 20.0
GRID_FMAX = 20000.0
GRID_POINTS = 256
REFERENCE_GRID = np.logspace(np.log10(GRID_FMIN), np.log10(GRID_FMAX), GRID_POINTS)

# Keep in sync with ``app.main.ALLOWED_SUFFIXES`` so every accepted upload can
# also cache its playable audio (``.wave`` was previously missing here, which
# silently dropped audio for otherwise-valid uploads).
_AUDIO_EXTS = {".wav", ".wave", ".aiff", ".aif", ".flac", ".mp3"}

# Formats browsers reliably decode (both <audio> and Web Audio decodeAudioData).
# Anything else (notably AIFF, which Chrome cannot decode) is transcoded to PCM
# WAV at ingest time so the serving endpoint only ever streams playable bytes.
_WEB_AUDIO_EXTS = {".wav", ".wave"}
# 24-bit PCM keeps the cached copy faithful while remaining universally
# decodable in the browser.
_WAV_SUBTYPE = "PCM_24"

# References are gold standards, so their analysis must read as a description of
# the track's character/strengths — never a list of fixes. We replace the
# structured quality recommendations with a single neutral note (instead of an
# empty list) so the UI can show *why* there are no suggestions. The narrative's
# suggestion sentences are suppressed separately via ``is_reference=True``.
_REFERENCE_RECOMMENDATION = (
    "Treated as a reference / gold standard — no fix suggestions."
)


def _suppress_reference_suggestions(payload: dict) -> None:
    """Strip improvement suggestions from a reference report payload (in place).

    Mutates the JSON-shaped report so the structured quality recommendations
    carry only a neutral gold-standard note. The narrative is produced with
    ``is_reference=True`` upstream, so it already omits suggestion sentences.
    """
    quality = payload.get("quality")
    if isinstance(quality, dict):
        quality["recommendations"] = [_REFERENCE_RECOMMENDATION]


def _transcode_to_wav(src: Path, dest: Path) -> None:
    """Decode any supported audio file and write a browser-playable PCM WAV.

    Uses soundfile (libsndfile) which reads AIFF/FLAC/WAV/MP3 and writes PCM
    WAV. Reads as float32 in [-1, 1] and lets libsndfile requantize to the
    target PCM subtype on write. MP3 (lossy, with encoder delay) decodes to the
    same float PCM as the lossless formats, which is fine for playback/analysis.
    """
    import soundfile as sf  # local import keeps module import cheap

    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    sf.write(str(dest), data, int(sr), subtype=_WAV_SUBTYPE)


def _cache_playable_audio(src: Path, rid: str) -> str | None:
    """Persist ``src`` as a browser-playable WAV under ``audio/<rid>.wav``.

    Already-web-playable inputs are copied verbatim; everything else is
    transcoded once here at ingest time. Returns the stored filename, or
    ``None`` (logged) on failure — audio is best-effort and never blocks adding
    the reference.
    """
    dest = library_dir() / "audio" / f"{rid}.wav"
    try:
        if src.suffix.lower() in _WEB_AUDIO_EXTS:
            shutil.copy2(src, dest)
        else:
            _transcode_to_wav(src, dest)
        return dest.name
    except Exception:  # noqa: BLE001 - playback audio is best-effort
        _LOG.exception("Failed to cache playable audio for reference %s: %s", rid, src)
        return None


# --------------------------------------------------------------------------- #
# Storage location                                                            #
# --------------------------------------------------------------------------- #
def library_dir() -> Path:
    """Directory holding the reference library (override via env var)."""
    env = os.environ.get("WAV_ANALYZER_REF_LIB")
    base = Path(env) if env else Path(__file__).resolve().parents[2] / "reference_library"
    base.mkdir(parents=True, exist_ok=True)
    (base / "audio").mkdir(parents=True, exist_ok=True)
    return base


def _index_path() -> Path:
    return library_dir() / "index.json"


def _reports_dir() -> Path:
    d = library_dir() / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _report_path(rid: str) -> Path:
    return _reports_dir() / f"{rid}.json"


# --------------------------------------------------------------------------- #
# Data model (plain dataclasses; the API layer maps these to response models) #
# --------------------------------------------------------------------------- #
@dataclass
class ReferenceEntry:
    id: str
    name: str
    durationSec: float
    sampleRate: int
    channels: int
    bpm: float
    keyNotation: str
    camelot: str
    integratedLufs: float
    loudnessRangeLu: float
    crestFactorDb: float
    psrDb: float
    dynamicRangeDr: float
    truePeakDbtp: float
    spectralCentroidHz: float
    tiltDbPerOct: float
    bandShares: dict[str, float]
    # Long-term spectrum at the track's native log grid (normalized to 0 dB peak).
    spectrumFreqs: list[float]
    spectrumDb: list[float]
    audioFile: str | None = None  # filename under <lib>/audio for playback
    # sha256 of the ORIGINAL uploaded bytes — the dedupe key so the same file
    # can't be double-added (e.g. selected twice in a multi-file upload). None
    # for legacy entries written before dedupe existed.
    fileHash: str | None = None
    addedAt: float = field(default_factory=lambda: time.time())

    def summary(self) -> dict:
        """Lightweight dict for listings (omits the heavy spectrum arrays)."""
        d = asdict(self)
        d.pop("spectrumFreqs", None)
        d.pop("spectrumDb", None)
        # Internal dedupe key; not part of the public listing model.
        d.pop("fileHash", None)
        return d


# --------------------------------------------------------------------------- #
# Index read / write                                                          #
# --------------------------------------------------------------------------- #
def _load_raw() -> dict[str, dict]:
    p = _index_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        # A corrupt/unreadable index silently emptying the library is exactly
        # how a reference can "disappear" from the list. Log loudly so the
        # failure is diagnosable instead of vanishing.
        _LOG.exception(
            "Reference library index is unreadable; treating as empty: %s", p
        )
        return {}
    if not isinstance(data, dict):
        _LOG.error("Reference library index is not a JSON object: %s", p)
        return {}
    return data


def _save_raw(raw: dict[str, dict]) -> None:
    tmp = _index_path().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    tmp.replace(_index_path())


def load_index() -> dict[str, ReferenceEntry]:
    out: dict[str, ReferenceEntry] = {}
    for rid, d in _load_raw().items():
        try:
            out[rid] = ReferenceEntry(**d)
        except TypeError:
            # Skip entries written by an incompatible version, but log it: a
            # silently dropped entry is another way a reference "disappears".
            _LOG.exception(
                "Skipping unreadable reference entry %s (incompatible fields)", rid
            )
            continue
    return out


def list_references() -> list[ReferenceEntry]:
    return sorted(load_index().values(), key=lambda e: e.addedAt)


def _make_id(name: str) -> str:
    h = hashlib.sha1(f"{name}-{time.time()}".encode()).hexdigest()[:10]
    return h


def _hash_file(path: Path) -> str | None:
    """sha256 of a file's raw bytes, streamed. ``None`` on read error.

    This is the dedupe key for the library — the sha256 of the *original*
    uploaded bytes (matching how saved history dedupes). It is computed before
    the slow ingest so an identical re-upload is rejected without re-analyzing.
    """
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        _LOG.exception("Could not hash audio for reference dedupe: %s", path)
        return None


def _find_by_hash(raw: dict[str, dict], file_hash: str) -> str | None:
    """Return the id of an existing entry with the same content hash, if any."""
    for rid, d in raw.items():
        if d.get("fileHash") == file_hash:
            return rid
    return None


# --------------------------------------------------------------------------- #
# Adding / removing references                                                #
# --------------------------------------------------------------------------- #
def add_reference(
    path: str | Path,
    *,
    name: str | None = None,
    keep_audio: bool = True,
) -> ReferenceEntry:
    """Analyze a track and add it to the library, caching its spectrum + metrics.

    Importing the analyzer lazily keeps this module cheap to import and avoids a
    hard import cycle with the analysis package.
    """
    from .analyzer import analyze_file  # local import to avoid import cycles

    src = Path(path)
    display = name or src.stem

    # Content-hash dedupe: if the identical file is already in the library,
    # reuse the existing entry instead of double-adding (and skip the slow
    # re-ingest entirely). Mirrors how saved history dedupes by sha256.
    file_hash = _hash_file(src)
    if file_hash:
        raw_existing = _load_raw()
        existing_id = _find_by_hash(raw_existing, file_hash)
        if existing_id is not None:
            try:
                return ReferenceEntry(**raw_existing[existing_id])
            except TypeError:
                # Stored entry is from an incompatible version — fall through
                # and re-add it rather than failing the upload.
                _LOG.warning(
                    "Dedupe matched unreadable entry %s; re-adding instead",
                    existing_id,
                )

    # References are gold standards: mark the analysis so the narrative omits
    # improvement suggestions, then suppress the structured recommendations below.
    report = analyze_file(src, display_name=display, is_reference=True)
    report.quality.recommendations = [_REFERENCE_RECOMMENDATION]

    rid = _make_id(display)
    audio_file: str | None = None
    if keep_audio and src.suffix.lower() in _AUDIO_EXTS:
        # Store a browser-playable WAV (transcoding AIFF/FLAC) so playback works
        # without any per-request conversion in the serving endpoint.
        audio_file = _cache_playable_audio(src, rid)

    shares = {b.id: round(float(b.share), 4) for b in report.spectral.bands}
    entry = ReferenceEntry(
        id=rid,
        name=display,
        durationSec=round(float(report.info.durationSec), 3),
        sampleRate=int(report.info.sampleRate),
        channels=int(report.info.channels),
        bpm=round(float(report.musical.bpm), 2),
        keyNotation=report.musical.keyNotation,
        camelot=report.musical.camelot,
        integratedLufs=round(float(report.loudness.integratedLufs), 2),
        loudnessRangeLu=round(float(report.loudness.loudnessRangeLu), 2),
        crestFactorDb=round(float(report.loudness.crestFactorDb), 2),
        psrDb=round(float(report.loudness.psrDb), 2),
        dynamicRangeDr=round(float(report.loudness.dynamicRangeDr), 2),
        truePeakDbtp=round(float(report.loudness.truePeakDbtp), 2),
        spectralCentroidHz=round(float(report.spectral.spectralCentroidHz), 1),
        tiltDbPerOct=round(float(report.spectral.tiltDbPerOct), 2),
        bandShares=shares,
        spectrumFreqs=[round(float(f), 2) for f in report.spectral.spectrum.freqs],
        spectrumDb=[round(float(v), 2) for v in report.spectral.spectrum.db],
        audioFile=audio_file,
        fileHash=file_hash,
    )

    # Cache the full report so "view analysis" is instant later (best-effort:
    # a cache-write failure must not block adding the reference itself).
    try:
        _report_path(rid).write_text(json.dumps(report.model_dump(mode="json")))
    except OSError:
        _LOG.exception("Failed to cache full report for reference %s", rid)

    raw = _load_raw()
    raw[rid] = asdict(entry)
    _save_raw(raw)
    return entry


def remove_reference(rid: str) -> bool:
    raw = _load_raw()
    entry = raw.pop(rid, None)
    if entry is None:
        return False
    audio = entry.get("audioFile")
    if audio:
        try:
            (library_dir() / "audio" / audio).unlink(missing_ok=True)
        except OSError:
            _LOG.exception("Failed to delete cached audio for reference %s", rid)
    try:
        _report_path(rid).unlink(missing_ok=True)
    except OSError:
        _LOG.exception("Failed to delete cached report for reference %s", rid)
    _save_raw(raw)
    return True


def _repoint_audio(rid: str, filename: str) -> None:
    """Update an entry's cached-audio pointer in the index, in place."""
    raw = _load_raw()
    if rid in raw:
        raw[rid]["audioFile"] = filename
        _save_raw(raw)


def audio_path(rid: str) -> Path | None:
    """Path to a reference's cached, browser-playable audio.

    Legacy references saved in a non-web format (e.g. Pinwheel's ``.aiff``) are
    migrated to WAV on first access: transcode once, repoint the index, drop the
    old file, and return the new WAV. New references are already stored as WAV.
    """
    entry = load_index().get(rid)
    if entry is None or not entry.audioFile:
        return None
    current = library_dir() / "audio" / entry.audioFile
    if not current.exists():
        return None
    if current.suffix.lower() in _WEB_AUDIO_EXTS:
        return current

    # One-time backfill: convert the legacy file to WAV and repoint the index.
    dest = current.with_name(f"{rid}.wav")
    try:
        _transcode_to_wav(current, dest)
    except Exception:  # noqa: BLE001 - fall back to the original on failure
        _LOG.exception("Failed to migrate reference %s audio to WAV: %s", rid, current)
        return current
    _repoint_audio(rid, dest.name)
    if current != dest:
        try:
            current.unlink(missing_ok=True)
        except OSError:
            _LOG.exception("Failed to remove legacy audio after migration: %s", current)
    return dest


def full_report(rid: str) -> dict | None:
    """Return a reference track's full :class:`AnalysisReport` as a dict.

    Mirrors how saved history exposes a recallable report. The heavy report is
    cached on disk; if it is missing (e.g. an entry added before caching, or a
    cache miss) it is recomputed from the track's cached audio on first request
    and then persisted. Returns ``None`` when the reference (or its audio) is
    gone, so the API layer can answer 404.

    Cache invalidation: a cached report is only served when its
    ``analysisVersion`` matches the current analysis code
    (:data:`app.analysis.analyzer.ANALYSIS_VERSION`). A stale cache (e.g. written
    before the structure label-merge fix landed) is recomputed and re-cached so
    the UI never renders an out-of-date analysis. A matching version is returned
    as-is without recomputing.
    """
    if rid not in load_index():
        return None

    from .analyzer import ANALYSIS_VERSION, analyze_file  # local: avoid import cycles

    cached = _report_path(rid)
    if cached.exists():
        try:
            payload = json.loads(cached.read_text())
        except (json.JSONDecodeError, OSError):
            # A bad cache file shouldn't be fatal — log and recompute below.
            _LOG.exception("Cached reference report unreadable; recomputing: %s", cached)
        else:
            if isinstance(payload, dict) and payload.get("analysisVersion") == ANALYSIS_VERSION:
                # Belt-and-braces: a current-version cache is already clean
                # (written by this code path), but suppress again so any cache
                # predating this guard can never serve reference suggestions.
                _suppress_reference_suggestions(payload)
                return payload
            _LOG.info(
                "Reference report %s is stale (version %r != %d); recomputing "
                "deterministically as a gold-standard reference (LLM disabled, "
                "narrative regenerated without suggestions)",
                rid,
                payload.get("analysisVersion") if isinstance(payload, dict) else None,
                ANALYSIS_VERSION,
            )

    audio = audio_path(rid)
    if audio is None:
        _LOG.warning("Cannot build report for reference %s: no cached audio", rid)
        return None

    entry = load_index().get(rid)
    display = entry.name if entry else audio.stem
    # Viewing a reference is a passive action: recompute the deterministic
    # analysis with the LLM DISABLED (no paid call). ``is_reference=True`` makes
    # the deterministic narrative omit improvement suggestions, and we suppress
    # the structured recommendations below — both with zero LLM cost.
    #
    # We deliberately do NOT reuse the prior cached narrative here: a legacy
    # reference cache (e.g. Pinwheel's) may contain a "biggest opportunities"
    # suggestions sentence, so reusing it would re-introduce suggestions. The
    # fresh deterministic reference narrative is already clean and stable.
    report = analyze_file(
        audio, display_name=display, use_llm=False, is_reference=True
    )
    payload = report.model_dump(mode="json")
    _suppress_reference_suggestions(payload)
    try:
        cached.write_text(json.dumps(payload))
    except OSError:
        _LOG.exception("Failed to cache recomputed report for reference %s", rid)
    return payload


def cached_analysis_version(rid: str) -> int | None:
    """Stored ``analysisVersion`` of a reference's cached report, or ``None``.

    Read-only and side-effect-free — it NEVER recomputes (unlike
    :func:`full_report`). The background reprocessor uses it to decide fast-layer
    staleness without paying for a recompute. A cache missing the field reports
    version 0 (treated as stale by current code, matching :func:`full_report`);
    a missing/unreadable cache yields ``None`` so the caller skips it.
    """
    cached = _report_path(rid)
    if not cached.exists():
        return None
    try:
        payload = json.loads(cached.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    return int(payload.get("analysisVersion", 0) or 0)


def _reuse_ai_text(payload: dict, prior: dict | None) -> None:
    """Splice previously-cached LLM-authored text into a fresh deterministic
    recompute, so a passive recompute never regenerates (pays for) AI prose.

    Carries over the ``narrative`` and any optional story ``journey`` block. When
    the prior cache has no such text, the deterministic draft is kept as-is — we
    never call the LLM to fill it.
    """
    if not prior:
        return
    prior_narrative = prior.get("narrative")
    if isinstance(prior_narrative, str) and prior_narrative.strip():
        payload["narrative"] = prior_narrative
    prior_story = prior.get("story")
    if isinstance(prior_story, dict) and prior_story:
        payload["story"] = prior_story


# --------------------------------------------------------------------------- #
# Corpus averaging                                                            #
# --------------------------------------------------------------------------- #
def _resample_db(freqs: list[float], db: list[float]) -> np.ndarray | None:
    """Interpolate a (freqs, db) spectrum onto the shared REFERENCE_GRID."""
    f = np.asarray(freqs, dtype=np.float64)
    d = np.asarray(db, dtype=np.float64)
    if f.size < 2 or f.size != d.size:
        return None
    order = np.argsort(f)
    f, d = f[order], d[order]
    # np.interp clamps outside the range to the edge values, which is fine for
    # the small extrapolation at the grid extremes.
    return np.interp(REFERENCE_GRID, f, d)


def averaged_target(ids: list[str]) -> dict | None:
    """Average the spectra + headline metrics of the selected references.

    Returns a dict shaped like::

        {
          "freqs": [...], "db": [...],          # 0 dB-peak normalized curve
          "sourceIds": [...], "sourceNames": [...],
          "metrics": { "integratedLufs": ..., "loudnessRangeLu": ...,
                       "crestFactorDb": ..., "psrDb": ..., "dynamicRangeDr": ...,
                       "truePeakDbtp": ..., "spectralCentroidHz": ...,
                       "tiltDbPerOct": ..., "bandShares": {...} }
        }

    or ``None`` if no usable reference was selected (caller then falls back to
    the built-in synthetic curve).
    """
    index = load_index()
    chosen = [index[i] for i in ids if i in index]
    if not chosen:
        return None

    curves = []
    for e in chosen:
        resampled = _resample_db(e.spectrumFreqs, e.spectrumDb)
        if resampled is not None:
            # Mean-subtract each curve so loudness differences between references
            # don't bias the *shape* we are averaging.
            curves.append(resampled - float(np.mean(resampled)))
    if not curves:
        return None

    mean_db = np.mean(np.vstack(curves), axis=0)
    mean_db = mean_db - float(np.max(mean_db))  # normalize to 0 dB peak

    def _avg(attr: str) -> float:
        return round(float(np.mean([getattr(e, attr) for e in chosen])), 2)

    band_ids: set[str] = set()
    for e in chosen:
        band_ids.update(e.bandShares.keys())
    band_shares = {
        bid: round(float(np.mean([e.bandShares.get(bid, 0.0) for e in chosen])), 4)
        for bid in sorted(band_ids)
    }

    return {
        "freqs": [round(float(f), 2) for f in REFERENCE_GRID],
        "db": [round(float(v), 2) for v in mean_db],
        "sourceIds": [e.id for e in chosen],
        "sourceNames": [e.name for e in chosen],
        "metrics": {
            "integratedLufs": _avg("integratedLufs"),
            "loudnessRangeLu": _avg("loudnessRangeLu"),
            "crestFactorDb": _avg("crestFactorDb"),
            "psrDb": _avg("psrDb"),
            "dynamicRangeDr": _avg("dynamicRangeDr"),
            "truePeakDbtp": _avg("truePeakDbtp"),
            "spectralCentroidHz": _avg("spectralCentroidHz"),
            "tiltDbPerOct": _avg("tiltDbPerOct"),
            "bandShares": band_shares,
        },
    }
