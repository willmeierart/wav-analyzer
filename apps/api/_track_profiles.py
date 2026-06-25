#!/usr/bin/env python
"""Emit a readable per-track profile (manifest + temporal) grouped by CLAP genre
to ground the anatomy-of-good write-up."""

from __future__ import annotations

import json
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
man = json.loads((API_DIR / "_corpus_manifest.json").read_text())
temporal = json.loads((API_DIR / "_corpus_temporal.json").read_text())


def row(t):
    f = t["fast"]
    d = t["deep"]
    tp = temporal.get(t["name"], {})
    ses = d.get("stemEnergyShares") or {}
    clap = {c["id"]: c.get("leaning") for c in (d.get("clapDescriptors") or [])}
    return {
        "name": t["name"],
        "kind": t["kind"],
        "genre": d.get("clapGenre"),
        "grade": d.get("deepGrade"),
        "score": d.get("deepOverallScore"),
        "lufs": f.get("integratedLufs"),
        "lra": f.get("loudnessRangeLu"),
        "dr": f.get("dynamicRangeDr"),
        "tilt": f.get("tiltDbPerOct"),
        "cent": f.get("spectralCentroidHz"),
        "mud": f.get("mudRatio"),
        "punch": f.get("punch"),
        "lpm": tp.get("loudPunchMean"),
        "pcrest": tp.get("peakCrestDb"),
        "econ": tp.get("energyContrastDb"),
        "nsec": tp.get("nSections"),
        "subbass": round((f.get("bandShares") or {}).get("sub", 0) + (f.get("bandShares") or {}).get("bass", 0), 2),
        "drums": ses.get("drums"),
        "bass": ses.get("bass"),
        "other": ses.get("other"),
        "clarity": clap.get("clarity"),
        "warmth": clap.get("warmth"),
    }


rows = [row(t) for t in man["tracks"]]
by_genre = {}
for r in rows:
    by_genre.setdefault(r["genre"], []).append(r)

hdr = (f"{'name':<44}{'grd':>4}{'scr':>6}{'lufs':>7}{'lra':>5}{'dr':>5}{'tilt':>6}"
       f"{'cent':>6}{'mud':>5}{'pnch':>5}{'lpm':>5}{'pcr':>6}{'econ':>6}{'ns':>3}"
       f"{'lo':>5}{'dr%':>4}{'clarity':>10}")
for g in ["peak_techno", "melodic", "lofi", None]:
    rs = by_genre.get(g, [])
    if not rs:
        continue
    print("\n" + "=" * 150)
    print(f"CLAP GENRE: {g}  (n={len(rs)})")
    print(hdr)
    for r in sorted(rs, key=lambda x: -(x["score"] or 0)):
        mark = " <<ANCHOR" if r["kind"] == "anchor" else ""
        print(f"{r['name'][:43]:<44}{r['grade'] or '':>4}{r['score'] or 0:>6.1f}"
              f"{r['lufs'] or 0:>7.1f}{r['lra'] or 0:>5.1f}{r['dr'] or 0:>5.1f}"
              f"{r['tilt'] or 0:>6.1f}{r['cent'] or 0:>6.0f}{r['mud'] or 0:>5.2f}"
              f"{r['punch'] or 0:>5.2f}{r['lpm'] or 0:>5.2f}{r['pcrest'] or 0:>6.1f}"
              f"{r['econ'] or 0:>6.1f}{r['nsec'] or 0:>3}{r['subbass']:>5.2f}"
              f"{r['drums'] or 0:>4.0f}{str(r['clarity'])[:10]:>10}{mark}")
