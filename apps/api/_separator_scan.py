"""Find the STABLE (non-CLAP, non-loudness) signals that best separate the 3
anchors from the 46 good tracks. For every candidate metric we report the good
distribution (p10/median/p90) and each anchor's percentile rank, then rank
metrics by how low (or high) all three anchors sit together."""

import json
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
man = json.loads((API_DIR / "_corpus_manifest.json").read_text())
temporal = json.loads((API_DIR / "_corpus_temporal.json").read_text())


def get(t, *path, default=None):
    cur = t
    for p in path:
        if isinstance(cur, dict):
            cur = cur.get(p)
        else:
            cur = None
        if cur is None:
            return default
    return cur


def feats(t):
    f = t["fast"]
    d = t["deep"]
    tp = temporal.get(t["name"], {})
    ses = d.get("stemEnergyShares") or {}
    return {
        # temporal punch / transient (stable DSP)
        "loudPunchMean": tp.get("loudPunchMean"),
        "peakCrestDb": tp.get("peakCrestDb"),
        "bodyPunchMax": tp.get("bodyPunchMax"),
        "punch_track": f.get("punch"),
        "transientDensity": f.get("transientDensity"),
        "attackMs": f.get("attackMs"),
        # tonal (stable DSP)
        "mudRatio": f.get("mudRatio"),
        "tiltDbPerOct": f.get("tiltDbPerOct"),
        "centroidHz": f.get("spectralCentroidHz"),
        "subRumbleDb": f.get("subRumbleDb"),
        "harshShare": f.get("harshShare"),
        # stereo (stable DSP)
        "correlation": f.get("stereoCorrelation"),
        "widthIndex": f.get("widthIndex"),
        "bassCorrelation": f.get("bassCorrelation"),
        # deep (stable: stems, cohesion, masking) — NOT CLAP
        "mudLowMidContribPct": d.get("mudLowMidContribPct"),
        "cohesionScore": d.get("cohesionScore"),
        "bandCoupling": d.get("bandCoupling"),
        "tonalJitter": d.get("tonalJitter"),
        "levelJitter": d.get("levelJitter"),
        "widthJitter": d.get("widthJitter"),
        "maskingCount": len(d.get("masking") or []),
        "stemDrums": ses.get("drums"),
        "stemBass": ses.get("bass"),
        "stemOther": ses.get("other"),
        "stemVocals": ses.get("vocals"),
        # dynamics
        "dr": f.get("dynamicRangeDr"),
        "lra": f.get("loudnessRangeLu"),
        "plr": f.get("plrDb"),
    }


good = [feats(t) for t in man["tracks"] if t["kind"] == "good"]
anch = {t["name"]: feats(t) for t in man["tracks"] if t["kind"] == "anchor"}
ANAMES = list(anch.keys())


def pctl(vals, p):
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * p
    lo, hi = int(k), min(len(s) - 1, int(k) + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def rank(vals, x):
    vals = sorted(vals)
    return 100.0 * sum(1 for v in vals if v < x) / len(vals)


keys = list(good[0].keys())
scored = []
for k in keys:
    gv = [g[k] for g in good if g.get(k) is not None]
    if len(gv) < 30:
        continue
    aranks = []
    avals = []
    for nm in ANAMES:
        x = anch[nm].get(k)
        if x is None:
            aranks = None
            break
        aranks.append(rank(gv, x))
        avals.append(x)
    if aranks is None:
        continue
    # Separation score: how far all 3 anchors sit from the median (50). A good
    # separator has all 3 anchors on the SAME extreme side and far from 50.
    lo_sep = max(aranks)  # if all anchors LOW, worst (highest) anchor rank is small
    hi_sep = 100 - min(aranks)  # if all anchors HIGH
    sep = min(lo_sep, hi_sep)  # smaller = cleaner one-sided separation
    side = "LOW" if lo_sep <= hi_sep else "HIGH"
    scored.append((sep, side, k, pctl(gv, .1), pctl(gv, .5), pctl(gv, .9), aranks, avals))

scored.sort(key=lambda r: r[0])
print(f"{'metric':<20}{'side':>5}{'sep':>6}{'g_p10':>9}{'g_med':>9}{'g_p90':>9}  anchor pctiles")
for sep, side, k, p10, med, p90, aranks, avals in scored:
    rks = " ".join(f"{r:3.0f}%" for r in aranks)
    vls = " ".join(f"{v:.2f}" for v in avals)
    print(f"{k:<20}{side:>5}{sep:>6.0f}{p10:>9.2f}{med:>9.2f}{p90:>9.2f}  [{rks}]  vals=[{vls}]")
print("\nanchors:", ANAMES)
