#!/usr/bin/env python
"""Negative-data REGRESSION / VALIDATION harness (offline).

Runs the LIVE analysis pipeline (read-only — imports the production analyzers,
never mutates them) over three groups and proves, per flaw, that the grader
actually catches what it should:

  * GOOD corpus (n=46) + the 3 real ANCHORS  -> scored from the cached
    ``_corpus_manifest.json`` metrics via the real ``analyze_quality`` (exactly
    like ``_calibration_harness.py``), in FAST mode so it is apples-to-apples
    with the ablations (which have no deep CLAP/stem inputs).
  * SYNTHETIC single-flaw ablations (from ``_ablation_generator.py``) -> each
    re-analysed live: loudness/spectral/stereo recomputed from the ruined audio,
    transient PUNCH recomputed over the source's own section spans (so the
    temporal punch read is faithful), then scored with the real
    ``analyze_quality`` in the same FAST mode.

For EACH flaw tag it reports, in the style of the existing harness:
  - the relevant sub-score for the ablations vs the good-set distribution
    (does the catch FIRE? i.e. does the ablation drop below the good p25?),
  - the raw measured quantity (mud ratio, sub-rumble dB, width, ...) and where
    it lands in the good-set percentiles (the threshold-placement evidence),
  - delta vs the ablation's own clean source (single-variable proof),
  - FALSE-POSITIVE check: how many GOOD tracks already sit at/below the worst
    ablation on that sub-score (if many do, the sub-score can't discriminate
    that flaw — reported honestly).

Side effects: caches the live ablation analysis to ``_negative_analysis_cache.json``
(keyed by file mtime, so reruns are instant) and back-fills the ``fast`` /
``subscores`` blocks of ``_negative_manifest.json``.

Throwaway / offline: prefix ``_``; safe to delete.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

API_DIR = Path(__file__).resolve().parent
os.chdir(API_DIR)
sys.path.insert(0, str(API_DIR))

# Reuse the cached-metric scoring path used during calibration.
from _calibration_harness import score_record  # noqa: E402
from app.analysis.loader import load_audio  # noqa: E402
from app.analysis.loudness import analyze_loudness  # noqa: E402
from app.analysis.quality import analyze_quality  # noqa: E402
from app.analysis.rhythm import analyze_transients  # noqa: E402
from app.analysis.spectral import analyze_spectral  # noqa: E402
from app.analysis.stereo import analyze_stereo  # noqa: E402

MANIFEST = API_DIR / "_corpus_manifest.json"
GOOD_REPORTS = API_DIR / "reference_library" / "reports"
ABLATION_MANIFEST = API_DIR / "_ablations" / "_ablation_manifest.json"
NEGATIVE_MANIFEST = API_DIR / "_negative_manifest.json"
CACHE = API_DIR / "_negative_analysis_cache.json"

# Flaw -> (sub-scores that SHOULD drop, in priority order), and the raw measured
# quantity the threshold keys off (built straight from quality.py).
FLAW_MAP = {
    "mud": {
        "subs": ["tonal"],
        "raw": "mudRatio",
        "raw_label": "low-mid/mid ratio",
        "raw_worse": "higher",
        "threshold": "MUD_GOOD_RATIO=1.6 .. MUD_FAIL_RATIO=2.6 (tonal mud component)",
    },
    "harsh": {
        "subs": ["tonal"],
        "raw": "highMidShare",
        "raw_label": "2-4 kHz share",
        "raw_worse": "higher",
        "threshold": "HARSH_GOOD_SHARE=0.18 .. HARSH_FAIL_SHARE=0.30 (tonal harsh component)",
    },
    "rumble": {
        "subs": ["low_end", "cleanliness", "tonal"],
        "raw": "subRumbleDb",
        "raw_label": "sub-30 Hz vs bass (dB)",
        "raw_worse": "higher",
        "threshold": "RUMBLE_GOOD_DB=-15 .. RUMBLE_FAIL_DB=-5 (tonal+low_end+cleanliness)",
    },
    "crushed": {
        "subs": ["dynamics"],
        "raw": "crestFactorDb",
        "raw_label": "crest factor (dB)",
        "raw_worse": "lower",
        "threshold": "CREST_GOOD=8/DR_GOOD=6/PLR_GOOD=7 macro floor + temporal PUNCH",
    },
    "narrow": {
        "subs": ["stereo"],
        "raw": "widthIndex",
        "raw_label": "stereo width index",
        "raw_worse": "lower",
        "threshold": "WIDTH_FAIL_LO=0.05 .. WIDTH_GOOD_LO=0.3 (stereo width plateau)",
    },
    "bass_phase": {
        "subs": ["low_end", "stereo"],
        "raw": "bassCorrelation",
        "raw_label": "bass correlation",
        "raw_worse": "lower",
        "threshold": "BASS_CORR_FAIL=0.3 .. BASS_CORR_GOOD=0.8 (low_end) + stereo CORR",
    },
}


def _pctl(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _pct_rank(vals: list[float], x: float) -> float:
    """Percentile (0..100) of x within vals (fraction strictly below x)."""
    if not vals:
        return float("nan")
    return 100.0 * sum(1 for v in vals if v < x) / len(vals)


def _raw_from_manifest_fast(fast: dict) -> dict:
    bands = fast.get("bandShares") or {}
    return {
        "mudRatio": float(fast.get("mudRatio") or 0.0),
        "highMidShare": float(bands.get("high_mid") or 0.0),
        "subRumbleDb": float(fast.get("subRumbleDb") or 0.0),
        "crestFactorDb": float(fast.get("crestFactorDb") or 0.0),
        "dynamicRangeDr": float(fast.get("dynamicRangeDr") or 0.0),
        "plrDb": float(fast.get("plrDb") or 0.0),
        "widthIndex": float(fast.get("widthIndex") or 0.0),
        "bassCorrelation": float(fast.get("bassCorrelation") or 0.0),
        "integratedLufs": float(fast.get("integratedLufs") or 0.0),
    }


# --------------------------------------------------------------------------- #
# Live re-analysis of one ablation (fast, faithful).                          #
# --------------------------------------------------------------------------- #
def _source_sections(source_id: str):
    """Section spans/labels/energy from the source's cached good report.

    Reused so the temporal punch read aligns to the same arrangement; only the
    transient PUNCH is recomputed from the ruined audio (the one thing the
    'crushed' flaw is supposed to flatten).
    """
    p = GOOD_REPORTS / f"{source_id}.json"
    if not p.exists():
        return []
    rep = json.loads(p.read_text())
    return (rep.get("structure") or {}).get("sections") or []


def analyze_ablation(entry: dict) -> dict:
    """Run the live analyzers over one ruined WAV and score it in FAST mode."""
    audio = load_audio(Path(entry["audioFile"]))
    loud = analyze_loudness(audio)
    spec = analyze_spectral(audio)
    ster = analyze_stereo(audio)

    secs = _source_sections(entry["sourceId"])
    spans = [(float(s["startSec"]), float(s["endSec"])) for s in secs]
    structure = SimpleNamespace(
        durationSec=audio.duration_sec,
        sections=[
            SimpleNamespace(
                index=s["index"], energyDb=float(s.get("energyDb", -60.0)), label=s.get("label")
            )
            for s in secs
        ],
    )
    transient = None
    if spans:
        track, per = analyze_transients(audio.mono.astype("float32"), audio.sample_rate, spans)
        transient = SimpleNamespace(
            punch=float(track.punch),
            crestDb=float(track.crest_db),
            perSection=[
                SimpleNamespace(index=ps.index, punch=float(ps.stats.punch),
                                crestDb=float(ps.stats.crest_db))
                for ps in per
            ],
        )

    musical = SimpleNamespace(bpm=120.0)
    rep = analyze_quality(
        loud, spec, ster, musical, structure,
        target_is_trustworthy=False, stem_report=None, transient=transient,
        clap_descriptors=None, clap_genre=None, is_reference=False,
    )
    by_id = {b.id: float(b.share) for b in spec.bands}
    low_mid, mid = by_id.get("low_mid", 0.0), by_id.get("mid", 0.0)
    raw = {
        "mudRatio": (low_mid / mid) if mid > 1e-9 else 0.0,
        "highMidShare": by_id.get("high_mid", 0.0),
        "subRumbleDb": float(spec.subRumbleDb),
        "crestFactorDb": float(loud.crestFactorDb),
        "dynamicRangeDr": float(loud.dynamicRangeDr),
        "plrDb": float(loud.plrDb),
        "psrDb": float(getattr(loud, "psrDb", 0.0) or 0.0),
        "widthIndex": float(ster.widthIndex),
        "bassCorrelation": float(ster.bassCorrelation),
        "integratedLufs": float(loud.integratedLufs),
        "loudnessRangeLu": float(loud.loudnessRangeLu),
        "truePeakDbtp": float(loud.truePeakDbtp),
        "tiltDbPerOct": float(spec.tiltDbPerOct),
        "spectralCentroidHz": float(getattr(spec, "spectralCentroidHz", 0.0) or 0.0),
        "targetDeviationDb": float(spec.targetDeviationDb),
        "stereoCorrelation": float(ster.correlation),
        "punch": float(transient.punch) if transient else 0.0,
        "transientCrestDb": float(transient.crestDb) if transient else 0.0,
    }
    return {
        "overall": rep.overallScore,
        "grade": rep.grade,
        "subs": {s.id: s.score for s in rep.subscores},
        "raw": raw,
    }


def _load_cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def analyze_all_ablations(force: bool = False) -> dict:
    entries = json.loads(ABLATION_MANIFEST.read_text())["ablations"]
    cache = {} if force else _load_cache()
    out: dict[str, dict] = {}
    for i, e in enumerate(entries, 1):
        path = Path(e["audioFile"])
        key = e["id"]
        mtime = path.stat().st_mtime if path.exists() else 0.0
        cached = cache.get(key)
        # Re-analyse if the audio changed OR the cache predates the richer raw
        # feature set (tiltDbPerOct is the sentinel for the extended vector).
        fresh = (
            cached
            and abs(cached.get("_mtime", -1) - mtime) < 1e-6
            and "tiltDbPerOct" in (cached.get("raw") or {})
        )
        if fresh:
            out[key] = cached
            continue
        print(f"  [{i}/{len(entries)}] analysing {key} ...", flush=True)
        res = analyze_ablation(e)
        res["_mtime"] = mtime
        res.update({k: e[k] for k in ("flaw", "severity", "tier", "sourceId", "sourceName")})
        out[key] = res
    CACHE.write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# Good + anchor baseline (cached metrics -> real analyze_quality, FAST mode).  #
# --------------------------------------------------------------------------- #
def score_corpus_fast() -> tuple[list[dict], list[dict]]:
    manifest = json.loads(MANIFEST.read_text())
    good_rows, anchor_rows = [], []
    for t in manifest["tracks"]:
        rep = score_record(t, deep=False)
        row = {
            "name": t["name"],
            "id": t["id"],
            "overall": rep.overallScore,
            "grade": rep.grade,
            "subs": {s.id: s.score for s in rep.subscores},
            "raw": _raw_from_manifest_fast(t["fast"]),
        }
        (good_rows if t["kind"] == "good" else anchor_rows).append(row)
    return good_rows, anchor_rows


def _enrich_negative_manifest(abl: dict) -> None:
    if not NEGATIVE_MANIFEST.exists():
        return
    payload = json.loads(NEGATIVE_MANIFEST.read_text())
    for tr in payload.get("tracks", []):
        res = abl.get(tr["id"])
        if res:
            tr["fast"] = {"overall": res["overall"], "grade": res["grade"], **res["raw"]}
            tr["subscores"] = res["subs"]
    NEGATIVE_MANIFEST.write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def main() -> None:
    force = "--force" in sys.argv
    print("Scoring good corpus + anchors (cached metrics, FAST mode)...")
    good, anchors = score_corpus_fast()
    print("Analysing synthetic ablations (live pipeline, FAST mode)...")
    abl = analyze_all_ablations(force=force)
    _enrich_negative_manifest(abl)

    good_overall = [g["overall"] for g in good]
    g_med = _pctl(good_overall, 0.5)
    print("=" * 100)
    print(f"GOOD n={len(good)}  overall median={g_med:.1f}  "
          f"min={min(good_overall):.1f}  max={max(good_overall):.1f}  (FAST mode)")
    print("ANCHORS:", ", ".join(f"{a['name']}={a['overall']:.1f}{a['grade']}" for a in anchors))
    print("=" * 100)

    # Per-sub-score good-set percentiles (the discrimination reference).
    sub_ids = ["headroom", "dynamics", "tonal", "low_end", "stereo", "cleanliness"]
    good_subs = {sid: [g["subs"][sid] for g in good] for sid in sub_ids}
    print("\nGOOD-SET sub-score distribution (p10 / p25 / median):")
    for sid in sub_ids:
        v = good_subs[sid]
        print(f"  {sid:<12} {_pctl(v,.1):6.1f} {_pctl(v,.25):6.1f} {_pctl(v,.5):6.1f}")

    # Group ablations by flaw.
    by_flaw: dict[str, list[dict]] = {}
    for res in abl.values():
        by_flaw.setdefault(res["flaw"], []).append(res)

    clean_by_id = {g["id"]: g for g in good}

    print("\n" + "=" * 100)
    print("PER-FLAW CATCH REPORT  (FIRE = relevant sub-score < good p25; the SUBTLE")
    print("tier is the realistic competent-mixer test — watch where it lands vs the good band)")
    print("=" * 100)

    tier_order = {"subtle": 0, "strong": 1, "extreme": 2}
    summary = []
    for flaw, info in FLAW_MAP.items():
        rows = by_flaw.get(flaw, [])
        if not rows:
            continue
        primary = info["subs"][0]
        good_p25 = _pctl(good_subs[primary], 0.25)
        good_p10 = _pctl(good_subs[primary], 0.10)
        good_raw = [g["raw"][info["raw"]] for g in good]
        rows = sorted(rows, key=lambda r: (tier_order.get(r["tier"], 9), r["sourceName"]))

        print(f"\n### {flaw.upper()}   primary sub-score: {primary}")
        print(f"    threshold: {info['threshold']}")
        print(f"    good {primary}: p10={good_p10:.1f} p25={good_p25:.1f}")
        print(f"    {'tier':<8}{'source':<22}{'sub':>6}{'ovr':>7}{'Δovr':>7}"
              f"   {info['raw_label']} (gpctl) [catch]")
        per_tier: dict[str, dict] = {}
        for r in rows:
            clean = clean_by_id.get(r["sourceId"])
            sub_val = r["subs"][primary]
            raw_val = r["raw"][info["raw"]]
            raw_pct = _pct_rank(good_raw, raw_val)
            clean_ovr = clean["overall"] if clean else float("nan")
            fired = sub_val < good_p25
            # "inside the good band" = a false-negative risk: the flaw did not even
            # pull the relevant sub-score below the good 10th percentile.
            inside = sub_val >= good_p10
            mark = "FIRE" if fired else ("INSIDE" if inside else "edge")
            t = per_tier.setdefault(r["tier"], {"n": 0, "fire": 0, "inside": 0,
                                                "subs": [], "ovr": []})
            t["n"] += 1
            t["fire"] += int(fired)
            t["inside"] += int(inside)
            t["subs"].append(sub_val)
            t["ovr"].append(r["overall"])
            print(f"    {r['tier']:<8}{r['sourceName'][:21]:<22}{sub_val:6.1f}"
                  f"{r['overall']:7.1f}{r['overall']-clean_ovr:+7.1f}"
                  f"   {raw_val:7.2f} ({raw_pct:3.0f}%) [{mark}]")

        # Per-tier roll-up. Margin = how far the tier's WORST relevant sub-score
        # sits below good p25 (positive = clearly caught; negative = inside band).
        for tier in ("subtle", "strong", "extreme"):
            t = per_tier.get(tier)
            if not t:
                continue
            worst = min(t["subs"])
            margin = good_p25 - worst
            ovr_min = min(t["ovr"])
            print(f"    -> {tier:<8} fires {t['fire']}/{t['n']}  inside-good-band "
                  f"{t['inside']}/{t['n']}  worstSub {worst:.1f} (margin vs p25 "
                  f"{margin:+.1f})  minOverall {ovr_min:.1f}")
        # False-positive check uses the STRONG-tier worst sub as the catch level.
        strong = per_tier.get("strong") or per_tier.get("subtle")
        strong_worst = min(strong["subs"]) if strong else 100.0
        fp = sum(1 for g in good if g["subs"][primary] <= strong_worst)
        print(f"    -> good tracks at/below strong-worst {primary}={strong_worst:.1f}: "
              f"{fp}/{len(good)} (false-positive risk)")
        st = per_tier.get("subtle", {"fire": 0, "n": 0, "inside": 0})
        sg = per_tier.get("strong", {"fire": 0, "n": 0})
        summary.append((flaw, primary, st, sg, fp, good_p25))

    print("\n" + "=" * 100)
    print("SUMMARY  —  subtle tier = the realistic boundary test")
    print(f"{'flaw':<12}{'sub':<11}{'subtle fire':<12}{'subtle inside':<14}"
          f"{'strong fire':<12}{'goodP25':>8}{'FP':>5}")
    for flaw, primary, st, sg, fp, p25 in summary:
        sub_fire = f"{st['fire']}/{st['n']}"
        sub_inside = f"{st['inside']}/{st['n']}"
        str_fire = f"{sg['fire']}/{sg['n']}"
        print(f"{flaw:<12}{primary:<11}{sub_fire:<12}{sub_inside:<14}"
              f"{str_fire:<12}{p25:8.1f}{fp:5d}")
    print("=" * 100)
    print("subtle fire   = subtle ablations caught (relevant sub < good p25)")
    print("subtle inside = subtle ablations that stayed inside the good band "
          "(>= good p10) = FALSE-NEGATIVE risk")
    print("FP            = good tracks already at/below the strong ablation level "
          "= FALSE-POSITIVE risk")


if __name__ == "__main__":
    main()
