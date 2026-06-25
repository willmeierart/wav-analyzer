#!/usr/bin/env python
"""Stage A/B temporal feature extraction.

Whole-track averages hide intentional arrangement (a quiet breakdown + a loud
punchy drop averages to a misleading "medium"). This reads the per-section data
already cached in each track's full report and derives temporal summaries:

- section energy contrast (loudest vs quietest section) = intentional dynamics;
- peak / body punch = how hard the track hits in its LOUDEST (groove/drop)
  sections, ignoring quiet intros/breakdowns that legitimately don't punch;
- peak transient crest in the loud sections;
- whether the track has a genuine quiet breakdown/intro that recontextualizes.

Emits ``_corpus_temporal.json`` keyed by track name, and prints how the anchors
sit in the good distribution for the temporal features (vs the whole-track ones).
"""

from __future__ import annotations

import json
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
MANIFEST = API_DIR / "_corpus_manifest.json"
GOOD_REPORTS = API_DIR / "reference_library" / "reports"
ANCHOR_REPORTS = API_DIR / "analysis_history" / "reports"
ANCHOR_INDEX = API_DIR / "analysis_history" / "index.json"
OUT = API_DIR / "_corpus_temporal.json"


def _load_report_for(track: dict) -> dict | None:
    if track["kind"] == "good":
        p = GOOD_REPORTS / f"{track['id']}.json"
        if p.exists():
            return json.loads(p.read_text())
    else:
        idx = json.loads(ANCHOR_INDEX.read_text())
        for hid, meta in idx.items():
            if (meta.get("name") or "").strip().lower() == track["name"].strip().lower():
                p = ANCHOR_REPORTS / f"{hid}.json"
                if p.exists():
                    return json.loads(p.read_text())
    return None


def _pctl(vals, p):
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def temporal_features(report: dict) -> dict:
    struct = report.get("structure") or {}
    sections = struct.get("sections") or []
    trans = report.get("transient") or {}
    per = {p["index"]: p for p in (trans.get("perSection") or [])}

    rows = []
    for s in sections:
        idx = s["index"]
        e = float(s.get("energyDb", -60.0))
        dur = max(0.0, float(s.get("endSec", 0)) - float(s.get("startSec", 0)))
        ps = per.get(idx) or {}
        rows.append(
            {
                "energyDb": e,
                "dur": dur,
                "punch": float((s.get("features") or {}).get("punch", 0.0) or 0.0),
                "secPunch": float(ps.get("punch", 0.0) or 0.0),
                "secCrest": float(ps.get("crestDb", 0.0) or 0.0),
                "label": s.get("label"),
            }
        )

    if not rows:
        return {"nSections": 0}

    energies = [r["energyDb"] for r in rows]
    loud = max(energies)
    quiet = min(energies)
    # "Loud" sections = within 4 dB of the loudest (the groove/drop body).
    loud_rows = [r for r in rows if r["energyDb"] >= loud - 4.0]
    # Use the transient.perSection punch where present, else section feature punch.
    def punch_of(r):
        return r["secPunch"] if r["secPunch"] > 0 else r["punch"]

    def crest_of(r):
        return r["secCrest"]

    loud_punch = [punch_of(r) for r in loud_rows if punch_of(r) > 0]
    all_punch = [punch_of(r) for r in rows if punch_of(r) > 0]
    loud_crest = [crest_of(r) for r in loud_rows if crest_of(r) > 0]

    labels = [r["label"] for r in rows]
    has_breakdown = any(lbl in ("breakdown", "intro", "build") for lbl in labels)

    return {
        "nSections": len(rows),
        "energyContrastDb": round(loud - quiet, 2),
        "loudestDb": round(loud, 2),
        "quietestDb": round(quiet, 2),
        # peakPunch: punch in the loudest sections (where punch should exist).
        "peakPunch": round(max(loud_punch), 3) if loud_punch else 0.0,
        "loudPunchMean": round(sum(loud_punch) / len(loud_punch), 3) if loud_punch else 0.0,
        "bodyPunchMax": round(max(all_punch), 3) if all_punch else 0.0,
        "peakCrestDb": round(max(loud_crest), 2) if loud_crest else 0.0,
        "hasBreakdown": has_breakdown,
    }


def main() -> None:
    man = json.loads(MANIFEST.read_text())
    tracks = man["tracks"]
    out = {}
    for t in tracks:
        rep = _load_report_for(t)
        if rep is None:
            print("MISSING report for", t["kind"], t["name"])
            continue
        out[t["name"]] = {"kind": t["kind"], **temporal_features(rep)}
    OUT.write_text(json.dumps(out, indent=2))

    good = {k: v for k, v in out.items() if v["kind"] == "good"}
    anch = {k: v for k, v in out.items() if v["kind"] == "anchor"}

    def pr(vals, x):
        vals = sorted(vals)
        return 100.0 * sum(1 for v in vals if v < x) / len(vals)

    feats = ["peakPunch", "loudPunchMean", "bodyPunchMax", "peakCrestDb",
             "energyContrastDb", "nSections"]
    print("=" * 96)
    print("TEMPORAL FEATURES — anchor location in GOOD distribution")
    print(f"{'feature':<18}{'good_p10':>9}{'good_med':>9}{'good_p90':>9} | anchors (value(pctile))")
    for f in feats:
        gv = [v[f] for v in good.values() if v.get(f) is not None]
        p10, med, p90 = _pctl(gv, .1), _pctl(gv, .5), _pctl(gv, .9)
        cells = []
        for nm, v in anch.items():
            x = v.get(f)
            cells.append(f"{nm[:12]}={x}({pr(gv, x):.0f}%)")
        print(f"{f:<18}{p10:>9.2f}{med:>9.2f}{p90:>9.2f} | " + "  ".join(cells))
    print("=" * 96)
    print("Anchors temporal detail:")
    for nm, v in anch.items():
        print(f"  {nm}: {v}")


if __name__ == "__main__":
    main()
