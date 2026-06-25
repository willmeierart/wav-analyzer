"""Ad-hoc fast-path grade probe for the temporal-mud calibration.

Runs the REAL fast analyzer (guide mode, no LLM) on a chosen subset of the
corpus + anchors and prints overall/grade/tonal + the whole-track and (when
present) loud-body low-mid mud, so before->after deltas from the per-section
mud change are visible. Not a pytest (no ``test_`` prefix); run directly:

    uv run python tests/grade_probe.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("WAV_ANALYZER_LLM_ENABLED", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.analysis.analyzer import analyze_file  # noqa: E402

ANCHORS = {"castaway", "for my dead dogs v2", "the blue of distance v2"}
# Pass "all" to sweep the full corpus; default is a representative slice.
SLICE = [
    "castaway",
    "for my dead dogs v2",
    "the blue of distance v2",
    "James Shinra - Pinwheel",
    # good tracks that the loud-body-as-grade experiment had sunk to B/B-:
    "04_three days of entropy",
    "06-dmx_krew-bad_boy",
    "Ilyes, A.G, Kompo - I Met a Cosmic Girl [www.slider.kz]",
    "Malin Genie - 808TX & 909TX - 02 909TX (Original Edit)",
    "Raxon - Acid Call (Original Mix) 131",
    "01 Love Transients",
    "05-jimmy_batt-the_overture-75e8d5f0",
    "04 - Son",
    "01 - Co3mo3",
]


def _tracks() -> list[dict]:
    man = json.loads((ROOT / "_corpus_manifest.json").read_text())
    return man["tracks"]


def _mud_inputs(quality) -> tuple[str, str]:
    whole = loud = "-"
    for sub in quality.subscores:
        if sub.id != "tonal":
            continue
        for inp in sub.inputs:
            if inp.label == "Low-mid mud (250-500 Hz vs mids)":
                whole = inp.value
            elif inp.label.startswith("Low-mid mud (loud body"):
                loud = inp.value
    return whole, loud


def main() -> None:
    want_all = len(sys.argv) > 1 and sys.argv[1] == "all"
    by_name = {t["name"]: t for t in _tracks()}
    names = [t["name"] for t in _tracks()] if want_all else SLICE

    print(f"{'track':40} {'kind':>6} {'overall':>8} {'grade':>5} {'tonal':>6} "
          f"{'mud(whole)':>11} {'mud(loud)':>10}")
    print("-" * 92)
    good_scores: list[float] = []
    anchor_scores: dict[str, float] = {}
    loud_muds_good: list[float] = []
    for name in names:
        t = by_name.get(name)
        p = t["audioFile"] if t else None
        kind = t["kind"] if t else "?"
        if not p or not Path(p).exists():
            print(f"{name:40} MISSING ({p})")
            continue
        try:
            rep = analyze_file(p, display_name=name, use_llm=False)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:40} ERROR {exc}")
            continue
        q = rep.quality
        tonal = next((s.score for s in q.subscores if s.id == "tonal"), float("nan"))
        whole, loud = _mud_inputs(q)
        flag = ""
        if kind == "good":
            good_scores.append(q.overallScore)
            if loud != "-":
                loud_muds_good.append(float(loud.rstrip("x")))
        elif kind == "anchor":
            anchor_scores[name] = q.overallScore
        print(
            f"{name:40} {kind:>6} {q.overallScore:8.1f} {q.grade:>5} {tonal:6.1f} "
            f"{whole:>11} {loud:>10}{flag}",
            flush=True,
        )

    if good_scores:
        g = np.array(good_scores)
        print("\n--- summary ---")
        print(f"good n={g.size}  median={np.median(g):.1f}  min={g.min():.1f}  max={g.max():.1f}")
        print(f"good in B/B-/C/D/F (<87): {int((g < 87).sum())}")
        if loud_muds_good:
            lm = np.array(loud_muds_good)
            print(f"good loud-body mud: median={np.median(lm):.2f} p90={np.percentile(lm,90):.2f} "
                  f"max={lm.max():.2f}  (>1.6: {int((lm>1.6).sum())})")
        med = float(np.median(g))
        for n, s in anchor_scores.items():
            rel = "below" if s < med else "ABOVE"
            print(f"anchor {n!r}: {s:.1f}  ({rel} good median {med:.1f})")


if __name__ == "__main__":
    main()
