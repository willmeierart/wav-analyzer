#!/usr/bin/env python
"""TEMPORARY overnight corpus orchestrator (PHASE 1: analysis only).

Goal: make sure the ENTIRE reference corpus (the user's "good" mixes) plus the
known NEGATIVE ANCHORS each have a CURRENT-version fast + deep result cached
exactly the way the app caches/recalls them, then emit a manifest + corpus
summary statistics for the later calibration phase.

This file is deliberately throwaway (prefix ``_``). It does NOT change any
scoring logic; it only orchestrates the existing analysis APIs:

- references are listed via ``reference_library.list_references`` and their fast
  report is produced/refreshed by ``reference_library.full_report`` (the exact
  path the "view reference" endpoint uses).
- the deep pass is produced by ``deep_analysis.run_deep_analysis`` keyed by the
  audio CONTENT HASH (``content_hash`` of the reference's cached WAV, which is
  the same key the app's deep cache / by-hash endpoints use). Version-gated:
  a stale (older ``DEEP_ANALYSIS_VERSION``) cache is recomputed automatically.

Resilience: every track is isolated in try/except, failures are recorded and
retried a bounded number of times across rescans, and the loop keeps watching
for newly uploaded references until the corpus is "settled" (no new reference
for ~SETTLE_SECONDS AND every track has a current fast+deep result).

Safe to delete after calibration. Does NOT touch deep_cache/stem_cache except
to ADD results via the normal API.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path

# Run from apps/api so the default reference_library / deep_cache / stem_cache
# directories resolve exactly as the server resolves them.
API_DIR = Path(__file__).resolve().parent
os.chdir(API_DIR)
sys.path.insert(0, str(API_DIR))

from app import history  # noqa: E402
from app.analysis import reference_library as ref_lib  # noqa: E402
from app.analysis.analyzer import ANALYSIS_VERSION, analyze_file  # noqa: E402
from app.analysis.deep_analysis import (  # noqa: E402
    DEEP_ANALYSIS_VERSION,
    cached_deep_result,
    content_hash,
    run_deep_analysis,
)

# --------------------------------------------------------------------------- #
# Config                                                                      #
# --------------------------------------------------------------------------- #
LOG_PATH = API_DIR / "_corpus_progress.log"
MANIFEST_PATH = API_DIR / "_corpus_manifest.json"
STATS_PATH = API_DIR / "_corpus_summary_stats.json"

# The "not as good" mixes that must stay in the corpus so calibration keeps its
# discrimination. Located in Downloads (verified to exist at authoring time).
ANCHORS: list[tuple[str, str]] = [
    ("castaway", "/Users/wm/Downloads/castaway.wav"),
    ("for my dead dogs v2", "/Users/wm/Downloads/for my dead dogs v2.wav"),
    ("the blue of distance v2", "/Users/wm/Downloads/the blue of distance v2.wav"),
]

# Corpus is "settled" once NO new reference has appeared for this long AND every
# track has a current fast+deep result. The user is still uploading, so we wait.
SETTLE_SECONDS = 12 * 60
# How often to re-enumerate the library (and re-emit the manifest) while idle.
RESCAN_INTERVAL_SECONDS = 60
# Bounded retries so one genuinely-bad file can't loop forever but a transient
# failure (e.g. a file mid-upload) still gets another chance on later rescans.
MAX_ATTEMPTS = 3

BAND_IDS = ["sub", "bass", "low_mid", "mid", "high_mid", "presence", "air"]

# --------------------------------------------------------------------------- #
# Logging                                                                     #
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("corpus")
# Quiet down the noisy ML libs so the progress log stays readable.
for noisy in ("wav_analyzer.deep", "wav_analyzer.embeddings", "numba", "matplotlib"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


# --------------------------------------------------------------------------- #
# Metric extraction (defensive: never assume a field is present)              #
# --------------------------------------------------------------------------- #
def _g(d, *path, default=None):
    cur = d
    for k in path:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def _band_share_map(fast: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for b in _g(fast, "spectral", "bands", default=[]) or []:
        bid = b.get("id")
        if bid:
            out[bid] = float(b.get("share", 0.0) or 0.0)
    return out


def _mud_ratio(shares: dict[str, float]) -> float:
    """Low-mid mud ratio = 250-500 Hz share / 500-2000 Hz share (quality.py)."""
    mid = shares.get("mid", 0.0)
    return float(shares.get("low_mid", 0.0) / mid) if mid > 1e-9 else 0.0


def extract_fast_metrics(fast: dict) -> dict:
    """Pull the grade-driving fast metrics out of an AnalysisReport dict."""
    shares = _band_share_map(fast)
    sections = _g(fast, "structure", "sections", default=[]) or []
    groove_variants = [
        s.get("grooveVariant") for s in sections if s.get("grooveVariant")
    ]
    return {
        # loudness / dynamics
        "integratedLufs": _g(fast, "loudness", "integratedLufs"),
        "loudnessRangeLu": _g(fast, "loudness", "loudnessRangeLu"),
        "plrDb": _g(fast, "loudness", "plrDb"),
        "psrDb": _g(fast, "loudness", "psrDb"),
        "crestFactorDb": _g(fast, "loudness", "crestFactorDb"),
        "dynamicRangeDr": _g(fast, "loudness", "dynamicRangeDr"),
        "truePeakDbtp": _g(fast, "loudness", "truePeakDbtp"),
        "samplePeakDbfs": _g(fast, "loudness", "samplePeakDbfs"),
        "clippingSampleCount": _g(fast, "loudness", "clippingSampleCount"),
        "clippingRegions": _g(fast, "loudness", "clippingRegions"),
        # spectral / tonal
        "tiltDbPerOct": _g(fast, "spectral", "tiltDbPerOct"),
        "spectralCentroidHz": _g(fast, "spectral", "spectralCentroidHz"),
        "spectralRolloffHz": _g(fast, "spectral", "spectralRolloffHz"),
        "spectralFlatness": _g(fast, "spectral", "spectralFlatness"),
        "subRumbleDb": _g(fast, "spectral", "subRumbleDb"),
        "targetDeviationDb": _g(fast, "spectral", "targetDeviationDb"),
        "mudRatio": round(_mud_ratio(shares), 3),
        "bandShares": {b: round(shares.get(b, 0.0), 4) for b in BAND_IDS},
        "tonalDescriptors": _g(fast, "spectral", "tonalDescriptors", default=[]),
        # stereo
        "stereoCorrelation": _g(fast, "stereo", "correlation"),
        "widthIndex": _g(fast, "stereo", "widthIndex"),
        "bassCorrelation": _g(fast, "stereo", "bassCorrelation"),
        "bassMonoSafe": _g(fast, "stereo", "bassMonoSafe"),
        "isMono": _g(fast, "stereo", "isMono"),
        # musical
        "bpm": _g(fast, "musical", "bpm"),
        "keyNotation": _g(fast, "musical", "keyNotation"),
        "camelot": _g(fast, "musical", "camelot"),
        # structure
        "form": _g(fast, "structure", "form"),
        "sectionCount": len(sections),
        "transitionCount": len(_g(fast, "structure", "transitions", default=[]) or []),
        "dropCount": len(_g(fast, "structure", "drops", default=[]) or []),
        "buildCount": len(_g(fast, "structure", "builds", default=[]) or []),
        "grooveVariants": groove_variants,
        # transient / punch
        "punch": _g(fast, "transient", "punch"),
        "attackMs": _g(fast, "transient", "attackMs"),
        "transientDensity": _g(fast, "transient", "transientDensity"),
        "transientCrestDb": _g(fast, "transient", "crestDb"),
        "transientDescriptor": _g(fast, "transient", "descriptor"),
        # fast-pass overall quality (for reference; deep refines tonal)
        "fastOverallScore": _g(fast, "quality", "overallScore"),
        "fastGrade": _g(fast, "quality", "grade"),
        # headline info
        "durationSec": _g(fast, "info", "durationSec"),
        "sampleRate": _g(fast, "info", "sampleRate"),
        "channels": _g(fast, "info", "channels"),
        # full LTAS curve so calibration can average tonal shapes
        "spectrumFreqs": _g(fast, "spectral", "spectrum", "freqs", default=[]),
        "spectrumDb": _g(fast, "spectral", "spectrum", "db", default=[]),
    }


def extract_deep_metrics(deep: dict) -> dict:
    """Pull the deep metrics out of a DeepAnalysisReport dict."""
    stems = []
    for s in _g(deep, "stems", "stems", default=[]) or []:
        stems.append(
            {
                "name": s.get("name"),
                "energySharePct": s.get("energySharePct"),
                "levelDb": s.get("levelDb"),
                "centroidHz": s.get("centroidHz"),
                "crestDb": s.get("crestDb"),
                "bands": [
                    {"id": b.get("id"), "sharePct": b.get("sharePct"), "db": b.get("db")}
                    for b in (s.get("bands") or [])
                ],
            }
        )
    masking = [
        {"bandId": m.get("bandId"), "stems": m.get("stems")}
        for m in (_g(deep, "stems", "masking", default=[]) or [])
    ]
    cohesion_components = {
        c.get("id"): c.get("score")
        for c in (_g(deep, "cohesion", "components", default=[]) or [])
    }
    descriptors = [
        {
            "id": d.get("id"),
            "score": d.get("score"),
            "leaning": d.get("leaning"),
            "confidence": d.get("confidence"),
        }
        for d in (_g(deep, "embeddings", "descriptors", default=[]) or [])
    ]
    subscores = {
        s.get("id"): s.get("score")
        for s in (_g(deep, "quality", "subscores", default=[]) or [])
    }
    return {
        "stemModel": _g(deep, "stems", "model"),
        "stems": stems,
        "stemEnergyShares": {
            s["name"]: s["energySharePct"] for s in stems if s.get("name")
        },
        "mudStem": _g(deep, "stems", "mud", "stem"),
        "mudLowMidContribPct": _g(deep, "stems", "mud", "lowMidContribPct"),
        "masking": masking,
        "cohesionScore": _g(deep, "cohesion", "score"),
        "cohesionConfidence": _g(deep, "cohesion", "confidence"),
        "cohesionDescriptor": _g(deep, "cohesion", "descriptor"),
        "bandCoupling": _g(deep, "cohesion", "bandCoupling"),
        "tonalJitterOct": _g(deep, "cohesion", "tonalJitterOct"),
        "levelJitterDb": _g(deep, "cohesion", "levelJitterDb"),
        "widthJitter": _g(deep, "cohesion", "widthJitter"),
        "cohesionComponents": cohesion_components,
        "clapDescriptors": descriptors,
        "clapGenre": _g(deep, "embeddings", "genre", "suggestedTargetId"),
        "clapGenreConfidence": _g(deep, "embeddings", "genre", "confidence"),
        "deepOverallScore": _g(deep, "quality", "overallScore"),
        "deepGrade": _g(deep, "quality", "grade"),
        "deepSubscores": subscores,
        "story_form": _g(deep, "story", "form"),
        "processingSec": _g(deep, "processingSec"),
    }


# --------------------------------------------------------------------------- #
# Per-track processing (isolated)                                             #
# --------------------------------------------------------------------------- #
def process_reference(rid: str, name: str) -> dict:
    """Ensure a current fast + deep result for one library reference."""
    audio = ref_lib.audio_path(rid)
    if audio is None:
        raise RuntimeError("no cached audio for reference")
    deep_hash = content_hash(audio)
    if not deep_hash:
        raise RuntimeError("could not hash reference audio")

    t0 = time.perf_counter()
    fast = ref_lib.full_report(rid)  # auto-recomputes if stale, returns current dict
    if fast is None:
        raise RuntimeError("full_report returned None")
    fast_secs = time.perf_counter() - t0

    cached = cached_deep_result(deep_hash)
    deep_recomputed = cached is None
    t1 = time.perf_counter()
    if cached is None:
        # Cache miss or stale-version cache -> compute (version-gated recompute).
        report = run_deep_analysis(
            audio, display_name=name, file_hash=deep_hash, is_reference=True
        )
        cached = report.model_dump(mode="json")
    deep_secs = time.perf_counter() - t1

    return {
        "kind": "good",
        "id": rid,
        "name": name,
        "audioFile": str(audio),
        "deepHash": deep_hash,
        "analysisVersion": fast.get("analysisVersion"),
        "deepAnalysisVersion": cached.get("deepAnalysisVersion"),
        "deepRecomputed": deep_recomputed,
        "fast": extract_fast_metrics(fast),
        "deep": extract_deep_metrics(cached),
        "timing": {"fastSec": round(fast_secs, 2), "deepSec": round(deep_secs, 2)},
    }


def process_anchor(name: str, path_str: str) -> dict:
    """Ensure a current fast + deep result for one negative-anchor file."""
    path = Path(path_str)
    if not path.exists():
        raise RuntimeError(f"anchor file not found: {path_str}")
    deep_hash = content_hash(path)
    if not deep_hash:
        raise RuntimeError("could not hash anchor audio")

    t0 = time.perf_counter()
    fast_report = analyze_file(path, display_name=name, use_llm=False)
    fast = fast_report.model_dump(mode="json")
    fast_secs = time.perf_counter() - t0

    # Make the anchor recallable by the app the way history recalls a track
    # (best-effort; dedupes by content hash so re-runs don't pile up copies).
    try:
        history.autosave_result(fast, name=name, source_path=path)
    except Exception:  # noqa: BLE001 - history is a convenience, never block
        log.exception("history autosave failed for anchor %s", name)

    cached = cached_deep_result(deep_hash)
    deep_recomputed = cached is None
    t1 = time.perf_counter()
    if cached is None:
        report = run_deep_analysis(
            path, display_name=name, file_hash=deep_hash, is_reference=False
        )
        cached = report.model_dump(mode="json")
    deep_secs = time.perf_counter() - t1

    return {
        "kind": "anchor",
        "id": deep_hash[:10],
        "name": name,
        "audioFile": str(path),
        "deepHash": deep_hash,
        "analysisVersion": fast.get("analysisVersion"),
        "deepAnalysisVersion": cached.get("deepAnalysisVersion"),
        "deepRecomputed": deep_recomputed,
        "fast": extract_fast_metrics(fast),
        "deep": extract_deep_metrics(cached),
        "timing": {"fastSec": round(fast_secs, 2), "deepSec": round(deep_secs, 2)},
    }


# --------------------------------------------------------------------------- #
# Corpus summary statistics (robust central tendency + spread + clusters)     #
# --------------------------------------------------------------------------- #
def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] * (hi - k) + sorted_vals[hi] * (k - lo)


def _stat_block(values: list[float]) -> dict | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((v - mean) ** 2 for v in s) / n if n > 1 else 0.0
    q1 = _percentile(s, 25)
    q3 = _percentile(s, 75)
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(s[0], 4),
        "p10": round(_percentile(s, 10), 4),
        "p25": round(q1, 4),
        "median": round(_percentile(s, 50), 4),
        "p75": round(q3, 4),
        "p90": round(_percentile(s, 90), 4),
        "max": round(s[-1], 4),
        "iqr": round(q3 - q1, 4),
        "clusters": _detect_clusters(s),
    }


def _detect_clusters(sorted_vals: list[float]) -> dict | None:
    """Cheap 1-D bimodality flag via the largest interior gap.

    Reports a 2-cluster split only when it is BOTH well-separated (the gap is
    large vs the overall spread) AND balanced (each side holds a meaningful
    share), so a single misleading central value can be flagged for metrics like
    LUFS where club-loud and soft-ambient mixes form distinct modes.
    """
    n = len(sorted_vals)
    if n < 6:
        return None
    spread = sorted_vals[-1] - sorted_vals[0]
    if spread <= 1e-9:
        return None
    best_gap = 0.0
    best_i = -1
    for i in range(1, n):
        gap = sorted_vals[i] - sorted_vals[i - 1]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    left = sorted_vals[:best_i]
    right = sorted_vals[best_i:]
    min_share = 0.2
    well_separated = best_gap > 0.33 * spread
    balanced = (len(left) / n) >= min_share and (len(right) / n) >= min_share
    if not (well_separated and balanced):
        return None
    return {
        "bimodal": True,
        "gap": round(best_gap, 4),
        "lowCluster": {
            "n": len(left),
            "median": round(_percentile(left, 50), 4),
            "min": round(left[0], 4),
            "max": round(left[-1], 4),
        },
        "highCluster": {
            "n": len(right),
            "median": round(_percentile(right, 50), 4),
            "min": round(right[0], 4),
            "max": round(right[-1], 4),
        },
    }


# Flat (scalar) metrics aggregated across the GOOD set for summary stats.
_SCALAR_FAST_METRICS = [
    "integratedLufs", "loudnessRangeLu", "plrDb", "psrDb", "crestFactorDb",
    "dynamicRangeDr", "truePeakDbtp", "clippingSampleCount", "clippingRegions",
    "tiltDbPerOct", "spectralCentroidHz", "spectralRolloffHz", "spectralFlatness",
    "subRumbleDb", "targetDeviationDb", "mudRatio", "stereoCorrelation",
    "widthIndex", "bassCorrelation", "bpm", "sectionCount", "transitionCount",
    "punch", "attackMs", "transientDensity", "transientCrestDb",
    "fastOverallScore", "durationSec",
]
_SCALAR_DEEP_METRICS = [
    "cohesionScore", "bandCoupling", "tonalJitterOct", "levelJitterDb",
    "widthJitter", "mudLowMidContribPct", "deepOverallScore",
]


def build_summary(good_records: list[dict]) -> dict:
    """Robust central tendency + spread for every scalar metric across GOOD set,
    plus per-band shares, per-stem energy shares, deep subscores, the averaged
    LTAS curve, and categorical distributions."""
    summary: dict = {"nGood": len(good_records), "metrics": {}}

    for m in _SCALAR_FAST_METRICS:
        block = _stat_block([r["fast"].get(m) for r in good_records])
        if block:
            summary["metrics"][m] = block
    for m in _SCALAR_DEEP_METRICS:
        block = _stat_block([r["deep"].get(m) for r in good_records])
        if block:
            summary["metrics"][m] = block

    # Per-band tonal shares.
    summary["bandShares"] = {}
    for b in BAND_IDS:
        block = _stat_block(
            [r["fast"].get("bandShares", {}).get(b) for r in good_records]
        )
        if block:
            summary["bandShares"][b] = block

    # Per-stem energy share (deep).
    stem_names: set[str] = set()
    for r in good_records:
        stem_names.update((r["deep"].get("stemEnergyShares") or {}).keys())
    summary["stemEnergyShares"] = {}
    for name in sorted(stem_names):
        block = _stat_block(
            [(r["deep"].get("stemEnergyShares") or {}).get(name) for r in good_records]
        )
        if block:
            summary["stemEnergyShares"][name] = block

    # Deep quality subscores.
    sub_ids: set[str] = set()
    for r in good_records:
        sub_ids.update((r["deep"].get("deepSubscores") or {}).keys())
    summary["deepSubscores"] = {}
    for sid in sorted(sub_ids):
        block = _stat_block(
            [(r["deep"].get("deepSubscores") or {}).get(sid) for r in good_records]
        )
        if block:
            summary["deepSubscores"][sid] = block

    # Averaged LTAS curve on the shared reference grid (shape only: each curve is
    # mean-subtracted before averaging, matching reference_library.averaged_target).
    summary["averagedLtas"] = _averaged_ltas(good_records)

    # Categorical distributions.
    summary["formDistribution"] = _count([r["fast"].get("form") for r in good_records])
    summary["keyDistribution"] = _count(
        [r["fast"].get("keyNotation") for r in good_records]
    )
    summary["clapGenreDistribution"] = _count(
        [r["deep"].get("clapGenre") for r in good_records]
    )
    summary["mudStemDistribution"] = _count(
        [r["deep"].get("mudStem") for r in good_records]
    )

    # CLAP descriptor leanings (sign-only flags) tallied per axis.
    desc_tally: dict[str, dict[str, int]] = {}
    for r in good_records:
        for d in r["deep"].get("clapDescriptors") or []:
            axis = d.get("id")
            lean = d.get("leaning")
            if axis and lean:
                desc_tally.setdefault(axis, {})
                desc_tally[axis][lean] = desc_tally[axis].get(lean, 0) + 1
    summary["clapDescriptorLeanings"] = desc_tally

    return summary


def _count(values: list) -> dict:
    out: dict = {}
    for v in values:
        if v is None:
            continue
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _averaged_ltas(good_records: list[dict]) -> dict | None:
    import numpy as np

    grid = ref_lib.REFERENCE_GRID
    curves = []
    for r in good_records:
        freqs = r["fast"].get("spectrumFreqs") or []
        db = r["fast"].get("spectrumDb") or []
        resampled = ref_lib._resample_db(freqs, db)
        if resampled is not None:
            curves.append(resampled - float(np.mean(resampled)))
    if not curves:
        return None
    stacked = np.vstack(curves)
    mean_db = np.mean(stacked, axis=0)
    mean_db = mean_db - float(np.max(mean_db))  # 0 dB-peak normalize (app convention)
    std_db = np.std(stacked, axis=0)
    return {
        "freqs": [round(float(f), 2) for f in grid],
        "meanDb": [round(float(v), 2) for v in mean_db],
        "stdDb": [round(float(v), 3) for v in std_db],
        "nCurves": len(curves),
    }


# --------------------------------------------------------------------------- #
# Manifest emission (atomic)                                                  #
# --------------------------------------------------------------------------- #
def emit_manifest(records: dict[str, dict], failures: list[dict], settled: bool) -> None:
    good = [r for r in records.values() if r.get("kind") == "good"]
    anchors = [r for r in records.values() if r.get("kind") == "anchor"]
    good.sort(key=lambda r: r.get("name", ""))
    anchors.sort(key=lambda r: r.get("name", ""))

    manifest = {
        "generatedAt": time.time(),
        "generatedAtIso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "settled": settled,
        "analysisVersion": ANALYSIS_VERSION,
        "deepAnalysisVersion": DEEP_ANALYSIS_VERSION,
        "counts": {
            "good": len(good),
            "anchors": len(anchors),
            "failures": len(failures),
        },
        "tracks": good + anchors,
        "failures": failures,
        "corpusSummary": build_summary(good) if good else None,
    }
    _atomic_write(MANIFEST_PATH, manifest)
    if manifest["corpusSummary"] is not None:
        _atomic_write(STATS_PATH, manifest["corpusSummary"])


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Main settle loop                                                            #
# --------------------------------------------------------------------------- #
def main() -> None:
    log.info("=" * 78)
    log.info(
        "Corpus orchestrator START (analysisVersion=%d deepAnalysisVersion=%d)",
        ANALYSIS_VERSION,
        DEEP_ANALYSIS_VERSION,
    )
    log.info("manifest=%s  stats=%s  log=%s", MANIFEST_PATH, STATS_PATH, LOG_PATH)

    # key -> record (key = "ref:<rid>" or "anchor:<name>"); only CURRENT results.
    records: dict[str, dict] = {}
    attempts: dict[str, int] = {}
    failures_map: dict[str, dict] = {}
    known_ref_ids: set[str] = set()
    last_new_ref_time = time.time()

    while True:
        # 1) Enumerate the current reference library + the fixed anchors.
        try:
            refs = ref_lib.list_references()
        except Exception:  # noqa: BLE001
            log.exception("Failed to list references; will retry")
            refs = []

        current_ids = {r.id for r in refs}
        new_ids = current_ids - known_ref_ids
        if new_ids:
            last_new_ref_time = time.time()
            names = {r.id: r.name for r in refs}
            for nid in new_ids:
                log.info("NEW reference detected: %s (%s)", names.get(nid, "?"), nid)
        known_ref_ids |= current_ids

        # 2) Build the worklist of tracks lacking a current result this pass.
        worklist: list[tuple[str, str, str, str]] = []  # (key, kind, ident, name)
        for r in refs:
            key = f"ref:{r.id}"
            if key not in records and attempts.get(key, 0) < MAX_ATTEMPTS:
                worklist.append((key, "good", r.id, r.name))
        for name, path_str in ANCHORS:
            key = f"anchor:{name}"
            if key not in records and attempts.get(key, 0) < MAX_ATTEMPTS:
                worklist.append((key, "anchor", path_str, name))

        # 3) Process sequentially (deep is single-worker CPU/GPU heavy).
        for key, kind, ident, name in worklist:
            attempts[key] = attempts.get(key, 0) + 1
            attempt_no = attempts[key]
            log.info(
                "PROCESS [%s] %s (attempt %d/%d)", kind, name, attempt_no, MAX_ATTEMPTS
            )
            t0 = time.perf_counter()
            try:
                if kind == "good":
                    rec = process_reference(ident, name)
                else:
                    rec = process_anchor(name, ident)
                records[key] = rec
                failures_map.pop(key, None)
                dt = time.perf_counter() - t0
                log.info(
                    "DONE [%s] %s hash=%s av=%s dv=%s deepRecomputed=%s "
                    "lufs=%s mud=%.2f deepGrade=%s (%.1fs total)",
                    kind,
                    name,
                    rec["deepHash"][:12],
                    rec["analysisVersion"],
                    rec["deepAnalysisVersion"],
                    rec["deepRecomputed"],
                    rec["fast"].get("integratedLufs"),
                    rec["fast"].get("mudRatio") or 0.0,
                    rec["deep"].get("deepGrade"),
                    dt,
                )
                # Re-emit the manifest incrementally so progress survives a crash.
                emit_manifest(records, list(failures_map.values()), settled=False)
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
                dt = time.perf_counter() - t0
                log.exception("FAILED [%s] %s after %.1fs", kind, name, dt)
                failures_map[key] = {
                    "key": key,
                    "kind": kind,
                    "name": name,
                    "ident": ident,
                    "attempts": attempt_no,
                    "error": repr(exc),
                    "lastTriedIso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                emit_manifest(records, list(failures_map.values()), settled=False)

        # 4) Settle check: every ref + anchor either has a CURRENT result or has
        #    exhausted its retries, AND no new reference for SETTLE_SECONDS.
        pending = []
        for r in refs:
            key = f"ref:{r.id}"
            if key not in records and attempts.get(key, 0) < MAX_ATTEMPTS:
                pending.append(key)
        for name, _ in ANCHORS:
            key = f"anchor:{name}"
            if key not in records and attempts.get(key, 0) < MAX_ATTEMPTS:
                pending.append(key)

        quiet = time.time() - last_new_ref_time
        n_good = sum(1 for k in records if k.startswith("ref:"))
        n_anchor = sum(1 for k in records if k.startswith("anchor:"))
        exhausted = len(failures_map)
        log.info(
            "STATUS good=%d anchors=%d failed=%d pending=%d quiet=%.0fs/%ds",
            n_good,
            n_anchor,
            exhausted,
            len(pending),
            quiet,
            SETTLE_SECONDS,
        )

        if not pending and quiet >= SETTLE_SECONDS:
            log.info(
                "SETTLED: no new references for %.0fs and all tracks resolved.", quiet
            )
            break

        time.sleep(RESCAN_INTERVAL_SECONDS)

    # 5) Final manifest + summary stats.
    emit_manifest(records, list(failures_map.values()), settled=True)
    n_good = sum(1 for k in records if k.startswith("ref:"))
    n_anchor = sum(1 for k in records if k.startswith("anchor:"))
    log.info(
        "FINAL: good=%d anchors=%d failures=%d -> manifest=%s stats=%s",
        n_good,
        n_anchor,
        len(failures_map),
        MANIFEST_PATH,
        STATS_PATH,
    )
    if failures_map:
        for f in failures_map.values():
            log.warning("UNRESOLVED %s: %s", f["name"], f["error"])
    log.info("Corpus orchestrator COMPLETE.")


if __name__ == "__main__":
    main()
