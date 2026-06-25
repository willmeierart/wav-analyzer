"""Validate harness == production: run the REAL deep pass (force, reusing cached
stems) on a few tracks and print the refined quality grade + archetype."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.analysis.deep_analysis import run_deep_analysis  # noqa: E402

TRACKS = [
    ("anchor", "castaway", "/Users/wm/Downloads/castaway.wav"),
    ("anchor", "for my dead dogs v2", "/Users/wm/Downloads/for my dead dogs v2.wav"),
    ("anchor", "the blue of distance v2", "/Users/wm/Downloads/the blue of distance v2.wav"),
    ("good", "04 No Rat", "reference_library/audio/4345651dca.wav"),
]

for kind, name, path in TRACKS:
    rep = run_deep_analysis(path, display_name=name, use_llm=False, force=True)
    q = rep.quality
    if q is None:
        print(f"{kind:7} {name:24} -> NO refined quality")
        continue
    print(
        f"{kind:7} {name:26} score={q.overallScore:5.1f} {q.grade:>3}  "
        f"arch=[{q.matchedArchetype}] conf={q.archetypeConfidence}"
    )
    tn = next((s for s in q.subscores if s.id == "tonal"), None)
    dy = next((s for s in q.subscores if s.id == "dynamics"), None)
    print(f"         tonal={tn.score if tn else '?'}  dynamics={dy.score if dy else '?'}")
