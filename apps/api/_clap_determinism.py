"""Is the CLAP clarity margin + genre deterministic across runs?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.analysis.embeddings import analyze_embedding  # noqa: E402
from app.analysis.loader import load_audio  # noqa: E402

TRACKS = [
    ("castaway", "/Users/wm/Downloads/castaway.wav"),
    ("04 No Rat", "reference_library/audio/4345651dca.wav"),
]

for name, path in TRACKS:
    audio = load_audio(path)
    for run in range(2):
        emb = analyze_embedding(audio)
        ds = {d["id"]: round(d.get("score", 0.0), 4) for d in emb.get("descriptors") or []}
        genre = (emb.get("genre") or {}).get("suggestedTargetId")
        print(f"{name:14} run{run} genre={genre:12} clarity={ds.get('clarity')}")
