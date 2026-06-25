"""TEMP probe: isolate the impact of THIS pass's 3 changes on the good corpus.

Scores every good track + anchor twice via the calibration harness path:
  * baseline  = the 3 new behaviours monkey-patched OFF (old harsh = inert,
                old stereo weights, compound penalty disabled),
  * new       = production code as edited.
Reports per-track before -> after and flags any good track that CROSSES the
B boundary (83) downward = "newly sunk below B". Offline, throwaway (prefix _).
"""

from __future__ import annotations

import json

import _calibration_harness as H
from app.analysis import quality as Q

MANIFEST = H.MANIFEST


def score_all(deep: bool):
    tracks = json.loads(MANIFEST.read_text())["tracks"]
    good = [t for t in tracks if t.get("kind") == "good"]
    anchors = [t for t in tracks if t.get("kind") == "anchor"]
    out = {}
    for t in good + anchors:
        rep = H.score_record(t, deep=deep)
        out[t["name"]] = {
            "kind": t["kind"],
            "score": rep.overallScore,
            "grade": rep.grade,
            "cmp": float(getattr(rep, "compoundFlawPenalty", 0.0) or 0.0),
            "flaws": list(getattr(rep, "compoundFlaws", []) or []),
            "stereo": {s.id: s.score for s in rep.subscores}.get("stereo"),
            "tonal": {s.id: s.score for s in rep.subscores}.get("tonal"),
        }
    return out


def main():
    import sys
    deep = "--fast" not in sys.argv
    print(f"MODE: {'deep' if deep else 'fast'}")
    new = score_all(deep)

    # --- monkey-patch the 3 new behaviours OFF for a clean baseline -----------
    saved = (
        Q.HARSH_GOOD_RATIO, Q.HARSH_FAIL_RATIO,
        Q.ST_W_CORR, Q.ST_W_WIDTH, Q.ST_W_BASS_CORR, Q.ST_W_DC,
        Q.CMP_MAX,
    )
    Q.HARSH_GOOD_RATIO, Q.HARSH_FAIL_RATIO = 1e9, 1e9 + 1.0  # harsh always full
    Q.ST_W_CORR, Q.ST_W_WIDTH, Q.ST_W_BASS_CORR, Q.ST_W_DC = 0.5, 0.35, 0.0, 0.15
    Q.CMP_MAX = 0.0  # compound penalty disabled
    base = score_all(deep)
    (Q.HARSH_GOOD_RATIO, Q.HARSH_FAIL_RATIO,
     Q.ST_W_CORR, Q.ST_W_WIDTH, Q.ST_W_BASS_CORR, Q.ST_W_DC, Q.CMP_MAX) = saved

    print("=" * 104)
    print(f"{'kind':<6} {'before':>7} {'after':>7} {'Δ':>6}  {'cmp':>4} {'stereoΔ':>8} name")
    print("-" * 104)
    sunk = []
    moved = []
    for name, n in sorted(new.items(), key=lambda kv: kv[1]["score"]):
        b = base[name]
        d = n["score"] - b["score"]
        stereo_d = (n["stereo"] or 0) - (b["stereo"] or 0)
        tag = ""
        if b["score"] >= 83.0 and n["score"] < 83.0 and n["kind"] == "good":
            tag = "  <== NEWLY SUNK BELOW B"
            sunk.append(name)
        if abs(d) > 0.05:
            moved.append(name)
        print(f"{n['kind']:<6} {b['score']:7.1f} {n['score']:7.1f} {d:6.1f}  "
              f"{n['cmp']:4.1f} {stereo_d:8.1f} {name[:44]}{tag}")
        if n["cmp"] > 0:
            print(f"            flaws: {', '.join(n['flaws'])}")
    gb = sorted(v["score"] for v in base.values() if v["kind"] == "good")
    gn = sorted(v["score"] for v in new.values() if v["kind"] == "good")
    print("=" * 104)
    print(f"GOOD median  before={gb[len(gb)//2]:.1f}  after={gn[len(gn)//2]:.1f}"
          f"   min before={min(gb):.1f} after={min(gn):.1f}")
    print(f"NEWLY SUNK BELOW B: {len(sunk)} -> {sunk}")
    print(f"good tracks moved by >0.05: {len(moved)}")
    for name, n in new.items():
        if n["kind"] == "anchor":
            print(f"ANCHOR {name:<28} before={base[name]['score']:.1f} "
                  f"after={n['score']:.1f}  cmp={n['cmp']:.1f}  flaws={n['flaws']}")


if __name__ == "__main__":
    main()
