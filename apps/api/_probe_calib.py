#!/usr/bin/env python
"""READ-ONLY calibration probe (offline).

Dumps good-corpus + anchor distributions of the raw features the three fixes
key off (harshness, bass phase, compound multi-axis), so thresholds can be
placed against real numbers. Touches nothing: prefix ``_``; safe to delete.
"""

from __future__ import annotations

import json
from pathlib import Path

API = Path(__file__).resolve().parent
m = json.load(open(API / "_corpus_manifest.json"))
good = [t for t in m["tracks"] if t["kind"] == "good"]
anchors = [t for t in m["tracks"] if t["kind"] == "anchor"]


def hm(t):
    return float((t["fast"].get("bandShares") or {}).get("high_mid", 0.0))


def feat(t, k):
    return float(t["fast"].get(k) or 0.0)


def pct(vals, p):
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


FEATS = {
    "highMidShare": hm,
    "bassCorrelation": lambda t: feat(t, "bassCorrelation"),
    "stereoCorrelation": lambda t: feat(t, "stereoCorrelation"),
    "mudRatio": lambda t: feat(t, "mudRatio"),
    "tiltDbPerOct": lambda t: feat(t, "tiltDbPerOct"),
    "targetDeviationDb": lambda t: feat(t, "targetDeviationDb"),
    "widthIndex": lambda t: feat(t, "widthIndex"),
    "punch": lambda t: feat(t, "punch"),
    "subRumbleDb": lambda t: feat(t, "subRumbleDb"),
}

print("FEATURE             good: p50   p75   p90   p95   max     |  anchors (castaway/dogs/blue)")
anames = [a["name"] for a in anchors]
for name, fn in FEATS.items():
    gv = [fn(t) for t in good]
    av = {a["name"]: fn(a) for a in anchors}
    astr = " / ".join(f"{av[n]:.3f}" for n in anames)
    print(f"  {name:<18} {pct(gv,.5):6.3f}{pct(gv,.75):6.3f}{pct(gv,.9):6.3f}"
          f"{pct(gv,.95):6.3f}{max(gv):7.3f}   |  {astr}")

print("\nanchor order:", anames)

# How many good tracks exceed candidate harsh edges (false-positive probe).
for edge in (0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07):
    n = sum(1 for t in good if hm(t) >= edge)
    print(f"  good highMidShare >= {edge:.3f}: {n}/46")

# top good highMidShare tracks
print("\ntop good highMidShare:")
for t in sorted(good, key=hm, reverse=True)[:6]:
    print(f"  {hm(t):.4f}  {t['name']}")
