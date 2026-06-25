"""Re-extract CLAP clarity margin + leaning + genre FRESH for all 49 corpus
tracks, TWICE each, to measure the run-to-run noise (CLAP feature-fusion samples
random chunks for long audio, so the margin/genre are non-deterministic). Emits
_corpus_clap_fresh.json so the calibration harness can use production-like values
and so thresholds can be made robust to the observed noise.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.analysis.embeddings import analyze_embedding  # noqa: E402
from app.analysis.loader import load_audio  # noqa: E402

API_DIR = Path(__file__).resolve().parent
man = json.loads((API_DIR / "_corpus_manifest.json").read_text())
N_RUNS = 2
out = {}

for t in man["tracks"]:
    path = t.get("audioFile")
    if not path or not Path(path).exists():
        print("MISSING audio:", t["name"], path)
        continue
    audio = load_audio(path)
    clar = []
    leanings = []
    genres = []
    for _ in range(N_RUNS):
        emb = analyze_embedding(audio)
        ds = {d["id"]: d for d in emb.get("descriptors") or []}
        c = ds.get("clarity") or {}
        clar.append(round(float(c.get("score", 0.0)), 4))
        leanings.append(c.get("leaning", ""))
        genres.append((emb.get("genre") or {}).get("suggestedTargetId"))
    out[t["name"]] = {
        "kind": t["kind"],
        "clarityRuns": clar,
        "clarityMin": min(clar),
        "clarityMax": max(clar),
        "clarityMean": round(sum(clar) / len(clar), 4),
        "leanings": leanings,
        "genres": genres,
        "manifestClarity": next(
            (d.get("score") for d in t["deep"].get("clapDescriptors") or []
             if d.get("id") == "clarity"), None),
    }
    print(f"{t['kind']:6} {t['name'][:34]:35} clar={clar} genres={genres}")

(API_DIR / "_corpus_clap_fresh.json").write_text(json.dumps(out, indent=2))
print("\nWROTE _corpus_clap_fresh.json  (n=%d)" % len(out))
