#!/usr/bin/env python
"""Stage A analytics: locate each anchor in the GOOD distribution per metric,
and dump a compact per-track metric table for the anatomy write-up."""

from __future__ import annotations

import json
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
MANIFEST = API_DIR / "_corpus_manifest.json"


def pct_rank(vals: list[float], x: float) -> float:
    vals = sorted(vals)
    n = len(vals)
    below = sum(1 for v in vals if v < x)
    return 100.0 * below / n


def get(rec, *path, default=None):
    cur = rec
    for k in path:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


# Metrics to profile: (label, fast/deep, key, lower_is_more_negative_ok)
FAST_KEYS = [
    "integratedLufs", "loudnessRangeLu", "plrDb", "psrDb", "crestFactorDb",
    "dynamicRangeDr", "truePeakDbtp", "clippingSampleCount", "clippingRegions",
    "tiltDbPerOct", "spectralCentroidHz", "spectralFlatness", "subRumbleDb",
    "targetDeviationDb", "mudRatio", "stereoCorrelation", "widthIndex",
    "bassCorrelation", "punch", "attackMs", "transientDensity",
    "transientCrestDb", "fastOverallScore",
]
DEEP_KEYS = [
    "cohesionScore", "bandCoupling", "tonalJitterOct", "levelJitterDb",
    "widthJitter", "mudLowMidContribPct", "deepOverallScore",
]
DEEP_SUBS = ["cleanliness", "dynamics", "headroom", "low_end", "stereo", "tonal"]


def main() -> None:
    man = json.loads(MANIFEST.read_text())
    tracks = man["tracks"]
    good = [t for t in tracks if t["kind"] == "good"]
    anchors = [t for t in tracks if t["kind"] == "anchor"]

    def gvals(src, key):
        out = []
        for t in good:
            v = (t[src] or {}).get(key)
            if isinstance(v, (int, float)):
                out.append(float(v))
        return out

    def gsub(key):
        out = []
        for t in good:
            v = (get(t, "deep", "deepSubscores") or {}).get(key)
            if isinstance(v, (int, float)):
                out.append(float(v))
        return out

    print("=" * 110)
    print("ANCHOR LOCATION IN GOOD DISTRIBUTION  (pctile = % of good tracks below the anchor value)")
    print("=" * 110)
    header = f"{'metric':<22} {'good_p10':>9} {'good_med':>9} {'good_p90':>9} | "
    header += " | ".join(f"{a['name'][:14]:>14}" for a in anchors)
    print(header)

    def line(label, gv, avals):
        if not gv:
            return
        s = sorted(gv)
        p10 = s[max(0, int(0.1 * len(s)))]
        med = s[len(s) // 2]
        p90 = s[min(len(s) - 1, int(0.9 * len(s)))]
        row = f"{label:<22} {p10:>9.2f} {med:>9.2f} {p90:>9.2f} | "
        cells = []
        for av in avals:
            if av is None:
                cells.append(f"{'--':>14}")
            else:
                pr = pct_rank(gv, av)
                cells.append(f"{av:>8.2f}({pr:>3.0f}%)")
        row += " | ".join(cells)
        print(row)

    for k in FAST_KEYS:
        line(k, gvals("fast", k), [(a["fast"] or {}).get(k) for a in anchors])
    print("-" * 110)
    for k in DEEP_KEYS:
        line(k, gvals("deep", k), [(a["deep"] or {}).get(k) for a in anchors])
    print("-" * 110)
    for k in DEEP_SUBS:
        avals = [(get(a, "deep", "deepSubscores") or {}).get(k) for a in anchors]
        line("sub:" + k, gsub(k), avals)

    print("-" * 110)
    # band shares
    for b in ["sub", "bass", "low_mid", "mid", "high_mid", "presence", "air"]:
        gv = [float((t["fast"].get("bandShares") or {}).get(b, 0.0)) for t in good]
        avals = [(a["fast"].get("bandShares") or {}).get(b) for a in anchors]
        line("band:" + b, gv, avals)
    print("-" * 110)
    # stem energy shares
    for s in ["bass", "drums", "other", "vocals"]:
        gv = [float((t["deep"].get("stemEnergyShares") or {}).get(s, 0.0)) for t in good
              if (t["deep"].get("stemEnergyShares") or {}).get(s) is not None]
        avals = [(a["deep"].get("stemEnergyShares") or {}).get(s) for a in anchors]
        line("stem:" + s, gv, avals)

    print("-" * 110)
    # masking count + clap
    for a in anchors:
        masking = a["deep"].get("masking") or []
        clap = {d["id"]: (d.get("leaning"), d.get("score")) for d in (a["deep"].get("clapDescriptors") or [])}
        print(f"  {a['name']}: maskingPairs={len(masking)} mudStem={a['deep'].get('mudStem')} "
              f"clapGenre={a['deep'].get('clapGenre')}")
        print(f"      clap={clap}")
    gmask = [len(t["deep"].get("masking") or []) for t in good]
    print(f"  GOOD maskingPairs: p10={sorted(gmask)[len(gmask)//10]} med={sorted(gmask)[len(gmask)//2]} "
          f"p90={sorted(gmask)[min(len(gmask)-1,int(0.9*len(gmask)))]} max={max(gmask)}")


if __name__ == "__main__":
    main()
