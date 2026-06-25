#!/usr/bin/env python
"""READ-ONLY harsh-signal probe. Compare raw 2-4 kHz share vs a 'prominence'
(2-4 kHz relative to its mid/presence neighbours) on good corpus, the I Sit On
Acid outlier, and the harsh ablations. Offline; prefix _; safe to delete."""
from __future__ import annotations

import json
from pathlib import Path

API = Path(__file__).resolve().parent
m = json.load(open(API / "_corpus_manifest.json"))
neg = json.load(open(API / "_negative_manifest.json"))
good = [t for t in m["tracks"] if t["kind"] == "good"]


def bands(t):
    return t["fast"].get("bandShares") or {}


def prom(b):
    hm = float(b.get("high_mid", 0.0))
    mid = float(b.get("mid", 0.0))
    pres = float(b.get("presence", 0.0))
    neigh = (mid + pres) / 2.0
    return hm, hm / neigh if neigh > 1e-9 else 0.0


def ratios(b):
    hm = float(b.get("high_mid", 0.0))
    mid = float(b.get("mid", 0.0))
    pres = float(b.get("presence", 0.0))
    hm_mid = hm / mid if mid > 1e-9 else 0.0
    hm_pres = hm / pres if pres > 1e-9 else 0.0
    # geometric-mean neighbour (a bell pokes ABOVE the interpolated neighbours)
    import math
    gneigh = math.sqrt(max(mid, 1e-9) * max(pres, 1e-9))
    bump = hm / gneigh if gneigh > 1e-9 else 0.0
    return hm_mid, hm_pres, bump


def pct(vals, p):
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


gp = [prom(bands(t)) for t in good]
print("GOOD high_mid share  p50 %.3f p90 %.3f p95 %.3f max %.3f" % (
    pct([x[0] for x in gp], .5), pct([x[0] for x in gp], .9),
    pct([x[0] for x in gp], .95), max(x[0] for x in gp)))
print("GOOD prominence(hm/neigh) p50 %.2f p90 %.2f p95 %.2f max %.2f" % (
    pct([x[1] for x in gp], .5), pct([x[1] for x in gp], .9),
    pct([x[1] for x in gp], .95), max(x[1] for x in gp)))

gr = [ratios(bands(t)) for t in good]
print("GOOD hm/mid   p50 %.2f p90 %.2f p95 %.2f max %.2f" % (
    pct([x[0] for x in gr], .5), pct([x[0] for x in gr], .9),
    pct([x[0] for x in gr], .95), max(x[0] for x in gr)))
print("GOOD hm/pres  p50 %.2f p90 %.2f p95 %.2f max %.2f" % (
    pct([x[1] for x in gr], .5), pct([x[1] for x in gr], .9),
    pct([x[1] for x in gr], .95), max(x[1] for x in gr)))
print("GOOD bump(hm/gmean) p50 %.2f p90 %.2f p95 %.2f max %.2f" % (
    pct([x[2] for x in gr], .5), pct([x[2] for x in gr], .9),
    pct([x[2] for x in gr], .95), max(x[2] for x in gr)))

print("\ntop good by bump:")
for t in sorted(good, key=lambda t: ratios(bands(t))[2], reverse=True)[:8]:
    hm, pr = prom(bands(t))
    hm_mid, hm_pres, bump = ratios(bands(t))
    print(f"  hm={hm:.4f} hm/mid={hm_mid:.2f} hm/pres={hm_pres:.2f} bump={bump:.2f}  {t['name']}")

print("\nI Sit On Acid:")
for t in good:
    if "Sit On Acid" in t["name"]:
        hm, pr = prom(bands(t))
        b = bands(t)
        print(f"  hm={hm:.4f} prom={pr:.2f}  mid={b.get('mid'):.3f} "
              f"pres={b.get('presence'):.3f} air={b.get('air'):.3f}")

print("\nHARSH ablations (hm share / prominence) — live spectral recompute:")
import os
import sys
os.chdir(API)
sys.path.insert(0, str(API))
from app.analysis.loader import load_audio  # noqa: E402
from app.analysis.spectral import analyze_spectral  # noqa: E402

abl = json.load(open(API / "_ablations" / "_ablation_manifest.json"))["ablations"]
for e in abl:
    if e["flaw"] != "harsh":
        continue
    spec = analyze_spectral(load_audio(Path(e["audioFile"])))
    b = {bd.id: bd.share for bd in spec.bands}
    hm, pr = prom(b)
    hm_mid, hm_pres, bump = ratios(b)
    print(f"  {e['severity']:<7} hm={hm:.4f} hm/mid={hm_mid:.2f} hm/pres={hm_pres:.2f} "
          f"bump={bump:.2f} prom={pr:.2f}  {e['sourceName']}")

