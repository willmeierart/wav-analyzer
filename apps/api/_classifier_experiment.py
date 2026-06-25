#!/usr/bin/env python
"""OFFLINE deterministic second-opinion classifier EXPERIMENT.

NOT wired into the product. This is a pure offline study: it fits a regularized
logistic regression over the STABLE, DETERMINISTIC feature vector (the measured
inputs from loudness / spectral / stereo / rhythm — explicitly EXCLUDING the
non-deterministic CLAP clarity margin) to ask three questions the transparent
threshold grader can't answer on its own:

  1. Is there a deterministic linear combination of measured features that
     separates the user's GOOD masters from negatives, and which features carry
     the weight? (-> candidate thresholds / weights to revisit in quality.py.)
  2. Calibrated GOOD-probability per track, evaluated leave-one-out, with the
     boundary treated as SOFT: the user's real negatives will be a competent
     mixer's SUBTLE, borderline mixes, so perfect separation is neither expected
     nor desirable. We train on the CLEAR negatives (anchors + strong/extreme
     synthetic ablations), then score the held-out SUBTLE ablations to measure
     the overlap region and how (un)confident the model is near the boundary.
  3. Where does the model DISAGREE with the heuristic grade? Those tracks are
     exactly where a threshold may be mis-placed.

Tiny-n / high-variance caveat is loud and repeated: with ~46 good + 3 real
negatives (+ synthetic negatives derived FROM the good set by perturbing one
axis), the model can trivially "learn" the perturbed axis, so feature weights
read as *which axis a flaw lives on*, not a generalizable good/bad law. Treat
every number as directional evidence for threshold placement, not a verdict.

Inputs: ``_corpus_manifest.json`` (good + anchors) and
``_negative_analysis_cache.json`` (synthetic ablations, written by
``_negative_validation.py`` — run that first). Emits a printed report and
``_classifier_experiment_results.json``.

Throwaway / offline: prefix ``_``; safe to delete.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

API_DIR = Path(__file__).resolve().parent
MANIFEST = API_DIR / "_corpus_manifest.json"
ABL_CACHE = API_DIR / "_negative_analysis_cache.json"
RESULTS = API_DIR / "_classifier_experiment_results.json"

# Deterministic feature vector. Every entry is a measured input that is stable
# run-to-run (NO CLAP clarity, which the calibration log flags as noisy). Names
# match the corpus manifest ``fast`` keys; ``highMidShare`` is pulled from the
# fast ``bandShares.high_mid``.
FEATURES = [
    "integratedLufs",
    "loudnessRangeLu",
    "plrDb",
    "psrDb",
    "crestFactorDb",
    "dynamicRangeDr",
    "truePeakDbtp",
    "tiltDbPerOct",
    "spectralCentroidHz",
    "subRumbleDb",
    "targetDeviationDb",
    "mudRatio",
    "highMidShare",
    "stereoCorrelation",
    "widthIndex",
    "bassCorrelation",
    "punch",
    "transientCrestDb",
]

# Reproducible solver behaviour; modest L2 so weights stay tame on tiny n.
_LR_KW = dict(C=0.5, max_iter=5000, class_weight="balanced", random_state=0)


def _feat_from_manifest_fast(fast: dict) -> list[float]:
    bands = fast.get("bandShares") or {}
    row = []
    for f in FEATURES:
        if f == "highMidShare":
            row.append(float(bands.get("high_mid") or 0.0))
        else:
            row.append(float(fast.get(f) or 0.0))
    return row


def _feat_from_ablation(raw: dict) -> list[float]:
    return [float(raw.get(f) or 0.0) for f in FEATURES]


def load_data():
    man = json.loads(MANIFEST.read_text())
    rows = []  # (name, group, tier, label, overall, grade, features)
    for t in man["tracks"]:
        fast = t["fast"]
        overall = (t.get("deep") or {}).get("deepOverallScore") or fast.get("fastOverallScore")
        if t["kind"] == "good":
            rows.append((t["name"], "good", "good", 1, overall, _feat_from_manifest_fast(fast)))
        elif t["kind"] == "anchor":
            rows.append((t["name"], "anchor", "anchor", 0, overall,
                         _feat_from_manifest_fast(fast)))

    abl = json.loads(ABL_CACHE.read_text())
    for key, res in abl.items():
        tier = res.get("tier", res.get("severity", "strong"))
        rows.append((key, f"ablation_{res['flaw']}", tier, 0, res["overall"],
                     _feat_from_ablation(res["raw"])))
    return rows


def main() -> None:
    rows = load_data()
    names = [r[0] for r in rows]
    groups = [r[1] for r in rows]
    tiers = [r[2] for r in rows]
    labels = np.array([r[3] for r in rows])
    overalls = np.array([float(r[4]) for r in rows])
    X = np.array([r[5] for r in rows], dtype=float)

    is_good = np.array([t == "good" for t in tiers])
    is_anchor = np.array([t == "anchor" for t in tiers])
    is_subtle = np.array([t == "subtle" for t in tiers])
    is_strong = np.array([t in ("strong", "extreme") for t in tiers])

    n_good, n_anchor = int(is_good.sum()), int(is_anchor.sum())
    n_subtle, n_strong = int(is_subtle.sum()), int(is_strong.sum())
    print("=" * 100)
    print("OFFLINE second-opinion logistic-regression EXPERIMENT (deterministic features only)")
    print(f"  good={n_good}  real-anchors={n_anchor}  synthetic strong/extreme={n_strong}  "
          f"synthetic subtle={n_subtle}")
    print(f"  features ({len(FEATURES)}): {', '.join(FEATURES)}")
    print("  CLAP clarity EXCLUDED (non-deterministic). Tiny-n: read as directional only.")
    print("=" * 100)

    # ---- CLEAR model: good(1) vs anchors+strong+extreme(0); SUBTLE held out. ----
    clear_mask = is_good | is_anchor | is_strong
    Xc, yc = X[clear_mask], labels[clear_mask]
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(**_LR_KW))])

    loo = LeaveOneOut()
    proba = cross_val_predict(pipe, Xc, yc, cv=loo, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = float((pred == yc).mean())
    try:
        auc = float(roc_auc_score(yc, proba))
    except ValueError:
        auc = float("nan")
    print(f"\nLEAVE-ONE-OUT on the CLEAR set (n={len(yc)}): "
          f"accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
    clear_names = [n for n, m in zip(names, clear_mask, strict=False) if m]
    clear_tiers = [t for t, m in zip(tiers, clear_mask, strict=False) if m]
    clear_good = yc == 1
    print(f"  good      LOO P(good): mean={proba[clear_good].mean():.2f} "
          f"min={proba[clear_good].min():.2f}  (want high)")
    print(f"  negatives LOO P(good): mean={proba[~clear_good].mean():.2f} "
          f"max={proba[~clear_good].max():.2f}  (want low)")

    # Misclassified clear cases (LOO) — disagreements with the obvious label.
    print("\n  LOO misclassifications on the clear set (model vs true label):")
    any_mis = False
    for nm, tr, yy, pp in zip(clear_names, clear_tiers, yc, proba, strict=False):
        if (pp >= 0.5) != bool(yy):
            any_mis = True
            print(f"    {nm[:46]:<46} tier={tr:<7} true={'good' if yy else 'neg'} "
                  f"P(good)={pp:.2f}")
    if not any_mis:
        print("    (none — clear set is linearly separable in these features)")

    # ---- Final model on all clear data; inspect standardized weights. ----
    pipe.fit(Xc, yc)
    coef = pipe.named_steps["lr"].coef_[0]
    order = np.argsort(-np.abs(coef))
    print("\nStandardized feature weights (final clear-set fit; + => pushes toward GOOD):")
    for i in order:
        print(f"    {FEATURES[i]:<20} {coef[i]:+.2f}")

    # ---- Score the held-out SUBTLE ablations (the soft-boundary test). ----
    Xs = X[is_subtle]
    subtle_names = [n for n, m in zip(names, is_subtle, strict=False) if m]
    subtle_flaw = [g.replace("ablation_", "") for g, m in zip(groups, is_subtle, strict=False) if m]
    proba_subtle = pipe.predict_proba(Xs)[:, 1]
    # Good-set self-probabilities (in-sample) for the overlap reference.
    proba_good = pipe.predict_proba(X[is_good])[:, 1]

    print("\n" + "-" * 100)
    print("SOFT-BOUNDARY TEST — held-out SUBTLE ablations (a competent mixer's borderline mixes)")
    print(f"  good in-sample P(good): p10={np.percentile(proba_good,10):.2f} "
          f"median={np.median(proba_good):.2f} min={proba_good.min():.2f}")
    print(f"  subtle      P(good):    median={np.median(proba_subtle):.2f} "
          f"min={proba_subtle.min():.2f} max={proba_subtle.max():.2f}")
    overlap = int((proba_subtle >= np.percentile(proba_good, 10)).sum())
    print(f"  subtle ablations scoring >= good p10 P(good) (i.e. INSIDE the good cloud): "
          f"{overlap}/{n_subtle}")
    print("  per subtle ablation (sorted by P(good), lowest = most separable):")
    _subtle = sorted(zip(subtle_names, subtle_flaw, proba_subtle, strict=False), key=lambda z: z[2])
    for nm, fl, pp in _subtle:
        flag = "uncertain" if 0.35 <= pp <= 0.65 else ("reads-good" if pp > 0.65 else "reads-neg")
        print(f"    {fl:<11} {nm[:40]:<40} P(good)={pp:.2f}  [{flag}]")

    # ---- Per-flaw subtle separability (which axes carry signal when subtle). ----
    print("\n  subtle separability by flaw (mean P(good); lower = the grader-feature"
          " set still sees it):")
    flaws = sorted(set(subtle_flaw))
    flaw_means = {}
    for fl in flaws:
        vals = [p for f, p in zip(subtle_flaw, proba_subtle, strict=False) if f == fl]
        flaw_means[fl] = float(np.mean(vals))
    for fl in sorted(flaw_means, key=lambda k: flaw_means[k]):
        print(f"    {fl:<12} mean P(good)={flaw_means[fl]:.2f}")

    # ---- Disagreement with the heuristic grade. ----
    print("\n" + "-" * 100)
    print("MODEL vs HEURISTIC disagreements (candidates for threshold review):")
    # good tracks the model is least sure about (low P(good)) despite a good grade.
    gp = sorted(zip([n for n, m in zip(names, is_good, strict=False) if m], proba_good,
                    overalls[is_good], strict=False), key=lambda z: z[1])
    print("  GOOD tracks with the LOWEST model confidence (heuristic says good):")
    for nm, pp, ov in gp[:5]:
        print(f"    {nm[:46]:<46} P(good)={pp:.2f}  heuristic={ov:.1f}")
    # strong ablations the model still rates highly (heuristic also barely moved).
    strong_names = [n for n, m in zip(names, is_strong, strict=False) if m]
    proba_strong = pipe.predict_proba(X[is_strong])[:, 1]
    sp = sorted(zip(strong_names, proba_strong, overalls[is_strong], strict=False),
                key=lambda z: -z[1])
    print("  STRONG ablations the model still rates most GOOD (a flaw it underweights):")
    for nm, pp, ov in sp[:5]:
        print(f"    {nm[:46]:<46} P(good)={pp:.2f}  heuristic={ov:.1f}")

    RESULTS.write_text(json.dumps({
        "n": {"good": n_good, "anchor": n_anchor, "strong": n_strong, "subtle": n_subtle},
        "loo_accuracy": acc, "loo_auc": auc,
        "weights": {FEATURES[i]: float(coef[i]) for i in range(len(FEATURES))},
        "subtle_mean_pgood_by_flaw": flaw_means,
        "subtle_overlap_inside_good": overlap,
        "good_pgood": {"p10": float(np.percentile(proba_good, 10)),
                       "median": float(np.median(proba_good)), "min": float(proba_good.min())},
        "subtle_pgood": {"median": float(np.median(proba_subtle)),
                         "min": float(proba_subtle.min()), "max": float(proba_subtle.max())},
    }, indent=2))
    print("\nWrote", RESULTS)


if __name__ == "__main__":
    main()
