#!/usr/bin/env python
"""TEMPORARY overnight calibration harness (PHASE 2).

Reproduces the app's *exact* grade for every corpus track by feeding the metrics
cached in ``_corpus_manifest.json`` straight into the real
:func:`app.analysis.quality.analyze_quality`. Because it calls the production
scoring code (not a copy), any edit to ``quality.py`` is reflected immediately,
so this is a fast inner loop for the calibration: edit quality.py -> rerun this.

The deep grade is the objective (the app surfaces the deep-refined quality), so
we score every track in guide mode (no chosen target) with the per-stem mud
localization fed in, exactly like ``deep_analysis.run_deep_analysis`` does.

Only the stereo/cleanliness DC-offset input is not carried in the manifest; a
finished master sits at ~0 DC, so we pass 0.0 (validated: harness deep score
reproduces the manifest's stored deepOverallScore within rounding for the good
set and the anchors).

Throwaway: prefix ``_``; safe to delete after calibration.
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

from app.analysis.quality import _grade, analyze_quality  # noqa: E402

MANIFEST = API_DIR / "_corpus_manifest.json"
GOOD_REPORTS = API_DIR / "reference_library" / "reports"
ANCHOR_REPORTS = API_DIR / "analysis_history" / "reports"
ANCHOR_INDEX = API_DIR / "analysis_history" / "index.json"

ANCHOR_NAMES = {"castaway", "for my dead dogs v2", "the blue of distance v2"}

_ANCHOR_IDX = json.loads(ANCHOR_INDEX.read_text()) if ANCHOR_INDEX.exists() else {}

# Fresh CLAP (production-like, with run-to-run noise captured as min/mean/max).
_CLAP_FRESH_PATH = API_DIR / "_corpus_clap_fresh.json"
_CLAP_FRESH = json.loads(_CLAP_FRESH_PATH.read_text()) if _CLAP_FRESH_PATH.exists() else {}
# How to pick the clarity margin: "mean" (typical), "min" (most-muddy draw, to
# stress-test that good tracks never crater under CLAP noise), or "manifest".
CLARITY_MODE = "mean"


def _load_full_report(track: dict) -> dict | None:
    """Load the cached full AnalysisReport (per-section transient + sections)."""
    if track["kind"] == "good":
        p = GOOD_REPORTS / f"{track['id']}.json"
        return json.loads(p.read_text()) if p.exists() else None
    for hid, meta in _ANCHOR_IDX.items():
        if (meta.get("name") or "").strip().lower() == track["name"].strip().lower():
            p = ANCHOR_REPORTS / f"{hid}.json"
            return json.loads(p.read_text()) if p.exists() else None
    return None


def _band_objs(shares: dict) -> list:
    out = []
    for bid in ("sub", "bass", "low_mid", "mid", "high_mid", "presence", "air"):
        out.append(SimpleNamespace(id=bid, share=float(shares.get(bid, 0.0) or 0.0)))
    return out


def _reports_from_record(rec: dict):
    fast = rec["fast"]
    deep = rec.get("deep") or {}

    loudness = SimpleNamespace(
        integratedLufs=fast["integratedLufs"],
        loudnessRangeLu=fast["loudnessRangeLu"],
        plrDb=fast["plrDb"],
        psrDb=fast["psrDb"],
        crestFactorDb=fast["crestFactorDb"],
        dynamicRangeDr=fast["dynamicRangeDr"],
        truePeakDbtp=fast["truePeakDbtp"],
        clippingSampleCount=int(fast.get("clippingSampleCount") or 0),
        clippingRegions=int(fast.get("clippingRegions") or 0),
    )
    spectral = SimpleNamespace(
        targetDeviationDb=fast["targetDeviationDb"],
        tiltDbPerOct=fast["tiltDbPerOct"],
        subRumbleDb=fast["subRumbleDb"],
        spectralCentroidHz=fast.get("spectralCentroidHz"),
        bands=_band_objs(fast.get("bandShares") or {}),
    )
    stereo = SimpleNamespace(
        correlation=fast["stereoCorrelation"],
        widthIndex=fast["widthIndex"],
        bassCorrelation=fast["bassCorrelation"],
        bassMonoSafe=bool(fast.get("bassMonoSafe")),
        dcOffset=[0.0, 0.0],
    )
    musical = SimpleNamespace(bpm=fast.get("bpm"))

    # Per-section structure + transient from the cached full report (temporal).
    full = _load_full_report(rec)
    sections = []
    transient = None
    if full:
        for s in (full.get("structure") or {}).get("sections") or []:
            sections.append(SimpleNamespace(index=s["index"], energyDb=s.get("energyDb", -60.0),
                                            label=s.get("label")))
        tr = full.get("transient") or {}
        if tr:
            per = [
                SimpleNamespace(index=p["index"], punch=p.get("punch", 0.0),
                                crestDb=p.get("crestDb", 0.0))
                for p in (tr.get("perSection") or [])
            ]
            transient = SimpleNamespace(
                punch=tr.get("punch", 0.0), crestDb=tr.get("crestDb", 0.0),
                attackMs=tr.get("attackMs", 0.0), transientDensity=tr.get("transientDensity", 0.0),
                perSection=per,
            )
    structure = SimpleNamespace(durationSec=fast.get("durationSec") or 1.0, sections=sections)

    stem_report = None
    mud_stem = deep.get("mudStem")
    if mud_stem:
        stem_report = {
            "mud": {
                "stem": mud_stem,
                "lowMidContribPct": deep.get("mudLowMidContribPct") or 0.0,
            },
            "masking": deep.get("masking") or [],
        }
    # Use FRESH CLAP clarity (production recomputes it; the manifest's single
    # sample was a lucky draw). CLARITY_MODE selects typical vs worst-case.
    fresh = _CLAP_FRESH.get(rec["name"])
    clap_descriptors = list(deep.get("clapDescriptors") or [])
    if fresh:
        if CLARITY_MODE == "min":
            margin = fresh["clarityMin"]
        elif CLARITY_MODE == "manifest":
            margin = fresh.get("manifestClarity")
        else:
            margin = fresh["clarityMean"]
        clap_descriptors = [
            ({"id": "clarity", "score": margin} if d.get("id") == "clarity" else d)
            for d in clap_descriptors
        ]
    clap_genre = deep.get("clapGenre")
    return (loudness, spectral, stereo, musical, structure, stem_report, transient,
            clap_descriptors, clap_genre, deep)


def score_record(rec: dict, *, deep: bool = True):
    (loud, spec, ster, mus, struct, stem_report, transient, clap_desc, clap_genre,
     deepm) = _reports_from_record(rec)
    rep = analyze_quality(
        loud,
        spec,
        ster,
        mus,
        struct,
        target_is_trustworthy=False,
        stem_report=stem_report if deep else None,
        transient=transient,
        clap_descriptors=clap_desc if deep else None,
        clap_genre=clap_genre if deep else None,
        is_reference=False,
    )
    return rep


GRADE_ORDER = [
    "F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+",
]


def grade_rank(g: str) -> int:
    return GRADE_ORDER.index(g) if g in GRADE_ORDER else -1


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    tracks = manifest["tracks"]
    good = [t for t in tracks if t.get("kind") == "good"]
    anchors = [t for t in tracks if t.get("kind") == "anchor"]

    show_validate = "--validate" in sys.argv
    show_full = "--full" in sys.argv
    use_deep = "--fast" not in sys.argv

    rows = []
    for t in good + anchors:
        rep = score_record(t, deep=use_deep)
        subs = {s.id: s.score for s in rep.subscores}
        stored = (t.get("deep") or {}).get("deepOverallScore")
        rows.append(
            {
                "kind": t["kind"],
                "name": t["name"],
                "score": rep.overallScore,
                "grade": rep.grade,
                "stored": stored,
                "subs": subs,
                "archetype": getattr(rep, "matchedArchetype", None),
            }
        )

    good_rows = [r for r in rows if r["kind"] == "good"]
    anchor_rows = [r for r in rows if r["kind"] == "anchor"]

    def dist(rs):
        d = {}
        for r in rs:
            d[r["grade"]] = d.get(r["grade"], 0) + 1
        return {g: d[g] for g in reversed(GRADE_ORDER) if g in d}

    good_scores = sorted(r["score"] for r in good_rows)
    good_med = good_scores[len(good_scores) // 2]

    print("=" * 100)
    print(f"GOOD n={len(good_rows)}  median={good_med:.1f}  "
          f"min={min(good_scores):.1f}  max={max(good_scores):.1f}")
    print("GOOD grade dist:", dist(good_rows))
    n_df = sum(1 for r in good_rows if r["grade"] in ("F", "D-", "D", "D+"))
    n_bplus = sum(1 for r in good_rows if grade_rank(r["grade"]) >= grade_rank("B+"))
    print(f"GOOD in D/F: {n_df}    GOOD >= B+: {n_bplus}")
    print("-" * 100)
    print("ANCHOR grade dist:", dist(anchor_rows))
    for r in anchor_rows:
        below = sum(1 for g in good_rows if g["score"] < r["score"])
        print(f"  ANCHOR {r['name']:<28} score={r['score']:5.1f} {r['grade']:>2}  "
              f"(good tracks below it: {below}/{len(good_rows)})")
    anchor_max = max(r["score"] for r in anchor_rows)
    good_below_worstanchor = sum(1 for g in good_rows if g["score"] <= anchor_max)
    print(f"  -> good tracks at/below the HIGHEST anchor ({anchor_max:.1f}): "
          f"{good_below_worstanchor}")
    print("=" * 100)

    if show_validate:
        print("\nVALIDATION (harness deep score vs manifest stored deepOverallScore):")
        worst = 0.0
        for r in rows:
            if r["stored"] is None:
                continue
            diff = abs(r["score"] - r["stored"])
            worst = max(worst, diff)
            flag = "  <-- DRIFT" if diff > 1.5 else ""
            print(f"  {r['kind']:<6} {r['name']:<30} harness={r['score']:5.1f} "
                  f"stored={r['stored']:5.1f}  d={diff:4.1f}{flag}")
        print(f"  worst |diff| = {worst:.2f}")

    if show_full:
        print("\nPER-TRACK (sorted by score):")
        for r in sorted(rows, key=lambda x: x["score"]):
            arch = f"  [{r['archetype']}]" if r.get("archetype") else ""
            print(f"  {r['kind']:<6} {r['score']:5.1f} {r['grade']:>2}  "
                  f"{r['name']:<32} "
                  f"hd={r['subs'].get('headroom',0):4.0f} "
                  f"dy={r['subs'].get('dynamics',0):4.0f} "
                  f"to={r['subs'].get('tonal',0):4.0f} "
                  f"lo={r['subs'].get('low_end',0):4.0f} "
                  f"st={r['subs'].get('stereo',0):4.0f} "
                  f"cl={r['subs'].get('cleanliness',0):4.0f}{arch}")


if __name__ == "__main__":
    main()
