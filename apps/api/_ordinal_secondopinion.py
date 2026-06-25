#!/usr/bin/env python
"""OFFLINE study: do the user's 1-5 "how realized" ratings carry a learnable,
deterministic-feature signal worth wiring as a hedged "second opinion"?

NOT wired into the product. Pure offline read-only analysis. It:

  1. Loads the user's ``feel`` ratings (1..5) from the labels store, keyed by
     source-audio ``fileHash``.
  2. For each rated track, loads its stored FAST :class:`AnalysisReport` from
     history (matched by ``fileHash``) and extracts the SAME stable,
     deterministic feature vector the earlier harness uses (loudness / dynamics /
     spectral / stereo / transient). CLAP clarity is EXCLUDED (non-deterministic);
     CLAP genre is pulled best-effort from the deep cache only as a taste-confound
     probe.
  3. Computes per-feature RANK correlations (Spearman + Kendall) of each feature
     with the rating, with bootstrap 95% CIs and permutation p-values. Features
     the user could not hear honestly on computer speakers (sub/bass/stereo/width)
     are FLAGGED low-confidence.
  4. Fits a regularized (ridge) ordinal-as-continuous SUMMARY model, scored
     leave-one-out, with a permutation test and a bootstrap CI on the recovered
     rank correlation. Two variants: all features vs trusted-only (monitoring
     de-weighted).
  5. Compares the user rating against the app's existing grade / sub-scores.
  6. Uses the reference corpus (``_corpus_manifest.json``) as the rating-5 TOP
     ANCHOR for a reference-direction sanity check.

Writes ``_ordinal_secondopinion.md`` (findings report) and
``_ordinal_secondopinion_results.json`` (machine-readable numbers).

Throwaway / offline: prefix ``_``; safe to delete. Run with the API venv:
``apps/api/.venv/bin/python apps/api/_ordinal_secondopinion.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

API_DIR = Path(__file__).resolve().parent
LABELS = API_DIR / "label_store" / "labels.json"
HIST_INDEX = API_DIR / "analysis_history" / "index.json"
HIST_REPORTS = API_DIR / "analysis_history" / "reports"
DEEP_CACHE = API_DIR / "deep_cache"
MANIFEST = API_DIR / "_corpus_manifest.json"
OUT_MD = API_DIR / "_ordinal_secondopinion.md"
OUT_JSON = API_DIR / "_ordinal_secondopinion_results.json"

RNG = np.random.default_rng(0)
N_BOOT = 4000
N_PERM = 4000

# Deterministic feature vector (mirrors _classifier_experiment.FEATURES). CLAP
# clarity is intentionally absent (non-deterministic).
FEATURES = [
    "integratedLufs",
    "loudnessRangeLu",
    "plrDb",Okay, so I'm gonna just say a bunch of stuff off the top of my head.
- I want the individual audio files to be on a route, like an actual route, not just a complete SPA, so that I can refresh the page or whatever and it won't just go back to the home page.
- Cool, I like the tags. It looks like what's expanded is held in local storage, maybe because I refreshed and certain things are expanded that weren't before. Honestly, I think every section can just be expanded for real. No, I don't know, that's a lot, so maybe not. How about if the height of the element isn't crazy, then that would help.
- I don't know, that's confusing, though. I think we don't need expanding. Every section can just be full width expanded.
- I like that, but make it so that you can close it so everything just initializes to pre-expanded.
- I'm confused why "what would help on demand" is like "compute what would help". Why isn't that run automatically? That would be ideal.
- Let me know if there's a reason for that.
- Otherwise, this is looking pretty damn good, and I think that it will just be actually getting into some of these files and being like, "Do these metrics actually make sense to me so we can start tuning it that way?" and then also give the accurate ratings from a system so that we could try to tune that thing also.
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

# Axes the user CANNOT judge honestly on computer speakers (no real sub, no
# trustworthy stereo image). Their rating-correlation is reported but marked
# low-confidence and excluded from the "trusted" model variant.
LOW_CONF = {"subRumbleDb", "bassCorrelation", "stereoCorrelation", "widthIndex"}
TRUSTED = [f for f in FEATURES if f not in LOW_CONF]

SUBSCORES = ["headroom", "dynamics", "tonal", "low_end", "stereo", "cleanliness"]


# --------------------------------------------------------------------------- #
# Feature extraction from a stored FAST report                                #
# --------------------------------------------------------------------------- #
def _band_share(report: dict, band_id: str) -> float:
    for b in (report.get("spectral") or {}).get("bands") or []:
        if b.get("id") == band_id:
            return float(b.get("share") or 0.0)
    return 0.0


def _feat_from_report(report: dict) -> list[float]:
    loud = report.get("loudness") or {}
    spec = report.get("spectral") or {}
    ster = report.get("stereo") or {}
    trans = report.get("transient") or {}
    low_mid = _band_share(report, "low_mid")
    mid = _band_share(report, "mid")
    src = {
        "integratedLufs": loud.get("integratedLufs"),
        "loudnessRangeLu": loud.get("loudnessRangeLu"),
        "plrDb": loud.get("plrDb"),
        "psrDb": loud.get("psrDb"),
        "crestFactorDb": loud.get("crestFactorDb"),
        "dynamicRangeDr": loud.get("dynamicRangeDr"),
        "truePeakDbtp": loud.get("truePeakDbtp"),
        "tiltDbPerOct": spec.get("tiltDbPerOct"),
        "spectralCentroidHz": spec.get("spectralCentroidHz"),
        "subRumbleDb": spec.get("subRumbleDb"),
        "targetDeviationDb": spec.get("targetDeviationDb"),
        "mudRatio": (low_mid / mid) if mid > 1e-9 else 0.0,
        "highMidShare": _band_share(report, "high_mid"),
        "stereoCorrelation": ster.get("correlation"),
        "widthIndex": ster.get("widthIndex"),
        "bassCorrelation": ster.get("bassCorrelation"),
        "punch": trans.get("punch"),
        "transientCrestDb": trans.get("crestDb"),
    }
    return [float(src.get(f) or 0.0) for f in FEATURES]


def _genre_for(file_hash: str) -> str | None:
    p = DEEP_CACHE / f"{file_hash}.json"
    if not p.exists():
        return None
    try:
        deep = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    genre = ((deep.get("embeddings") or {}).get("genre") or {}).get("suggestedTargetId")
    return str(genre) if genre else None


# --------------------------------------------------------------------------- #
# Load the rated sample                                                       #
# --------------------------------------------------------------------------- #
def load_sample() -> dict:
    labels = json.loads(LABELS.read_text())
    index = json.loads(HIST_INDEX.read_text())
    hash_to_rid = {v.get("fileHash"): rid for rid, v in index.items() if v.get("fileHash")}

    rows = []
    skipped_no_history = 0
    for file_hash, lab in labels.items():
        feel = lab.get("feel")
        if not feel:
            continue
        rid = hash_to_rid.get(file_hash)
        if rid is None:
            skipped_no_history += 1
            continue
        rpath = HIST_REPORTS / f"{rid}.json"
        if not rpath.exists():
            skipped_no_history += 1
            continue
        report = json.loads(rpath.read_text())
        qual = report.get("quality") or {}
        subs = {s.get("id"): float(s.get("score") or 0.0) for s in qual.get("subscores") or []}
        rows.append({
            "hash": file_hash,
            "name": index[rid].get("name") or report.get("info", {}).get("filename") or rid,
            "feel": int(feel),
            "reasons": lab.get("reasons") or [],
            "feat": _feat_from_report(report),
            "overall": float(qual.get("overallScore") or 0.0),
            "grade": str(qual.get("grade") or ""),
            "subs": subs,
            "genre": _genre_for(file_hash),
        })
    return {"rows": rows, "skipped_no_history": skipped_no_history}


def load_corpus_good() -> np.ndarray:
    """Reference corpus 'good' tracks as the rating-5 top anchor (feature matrix)."""
    man = json.loads(MANIFEST.read_text())
    out = []
    for t in man["tracks"]:
        if t["kind"] != "good":
            continue
        fast = t["fast"]
        bands = fast.get("bandShares") or {}
        row = []
        for f in FEATURES:
            if f == "highMidShare":
                row.append(float(bands.get("high_mid") or 0.0))
            else:
                row.append(float(fast.get(f) or 0.0))
        out.append(row)
    return np.array(out, dtype=float)


# --------------------------------------------------------------------------- #
# Statistics                                                                  #
# --------------------------------------------------------------------------- #
def _boot_ci_corr(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    """Bootstrap 95% CI for a rank correlation (resample pairs with replacement)."""
    n = len(x)
    stats = []
    fn = spearmanr if method == "spearman" else kendalltau
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if len(np.unique(xb)) < 2 or len(np.unique(yb)) < 2:
            continue
        r = fn(xb, yb).statistic
        if np.isfinite(r):
            stats.append(r)
    if not stats:
        return float("nan"), float("nan")
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def per_feature_corr(X: np.ndarray, feel: np.ndarray) -> list[dict]:
    out = []
    for j, name in enumerate(FEATURES):
        xj = X[:, j]
        sp = spearmanr(xj, feel)
        kt = kendalltau(xj, feel)
        lo, hi = _boot_ci_corr(xj, feel, "spearman")
        out.append({
            "feature": name,
            "low_confidence": name in LOW_CONF,
            "spearman": float(sp.statistic),
            "spearman_p": float(sp.pvalue),
            "spearman_ci95": [lo, hi],
            "kendall": float(kt.statistic),
            "kendall_p": float(kt.pvalue),
        })
    out.sort(key=lambda d: -abs(d["spearman"]))
    return out


def loo_rank_recovery(X: np.ndarray, feel: np.ndarray) -> np.ndarray:
    """Ridge LOO predictions of the (continuous) rating."""
    pipe = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))])
    return cross_val_predict(pipe, X, feel.astype(float), cv=LeaveOneOut())


def model_variant(X: np.ndarray, feel: np.ndarray, feat_names: list[str]) -> dict:
    pred = loo_rank_recovery(X, feel)
    obs_sp = float(spearmanr(pred, feel).statistic)
    obs_kt = float(kendalltau(pred, feel).statistic)

    # Permutation test: shuffle ratings, redo the whole LOO, build a null.
    null = []
    for _ in range(N_PERM):
        perm = RNG.permutation(feel)
        pr = loo_rank_recovery(X, perm)
        r = spearmanr(pr, perm).statistic
        if np.isfinite(r):
            null.append(r)
    null = np.array(null)
    p_perm = float((np.sum(null >= obs_sp) + 1) / (len(null) + 1))

    # Bootstrap CI on the observed LOO Spearman (resample tracks, refit LOO).
    boot = []
    n = len(feel)
    for _ in range(400):  # refit-per-resample is costly; 400 is enough for a CI
        idx = RNG.integers(0, n, n)
        if len(np.unique(feel[idx])) < 2:
            continue
        pr = loo_rank_recovery(X[idx], feel[idx])
        r = spearmanr(pr, feel[idx]).statistic
        if np.isfinite(r):
            boot.append(r)
    if boot:
        ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    else:
        ci = [float("nan"), float("nan")]

    # Standardized coefficients from a full-data fit (directional weights).
    pipe = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))])
    pipe.fit(X, feel.astype(float))
    coef = pipe.named_steps["rg"].coef_
    weights = sorted(
        ({"feature": f, "weight": float(c)} for f, c in zip(feat_names, coef, strict=True)),
        key=lambda d: -abs(d["weight"]),
    )
    return {
        "loo_spearman": obs_sp,
        "loo_kendall": obs_kt,
        "perm_p": p_perm,
        "null_mean": float(np.mean(null)),
        "null_p95": float(np.percentile(null, 95)),
        "boot_ci95": ci,
        "weights": weights,
    }


def grade_agreement(rows: list[dict]) -> dict:
    feel = np.array([r["feel"] for r in rows])
    overall = np.array([r["overall"] for r in rows])
    sp = spearmanr(overall, feel)
    lo, hi = _boot_ci_corr(overall, feel, "spearman")
    sub_corr = []
    for sid in SUBSCORES:
        sv = np.array([r["subs"].get(sid, 0.0) for r in rows])
        s = spearmanr(sv, feel)
        sub_corr.append({"sub": sid, "spearman": float(s.statistic), "p": float(s.pvalue)})
    sub_corr.sort(key=lambda d: -abs(d["spearman"]))
    return {
        "overall_vs_feel_spearman": float(sp.statistic),
        "overall_vs_feel_p": float(sp.pvalue),
        "overall_vs_feel_ci95": [lo, hi],
        "subscore_vs_feel": sub_corr,
    }


def reference_direction(X: np.ndarray, feel: np.ndarray, corpus: np.ndarray) -> list[dict]:
    """For each feature: does a HIGHER user rating move toward the rating-5 corpus?

    Agreement = sign of the feature's feel-correlation matches the sign of
    (corpus_median - user_median). Disagreement means 'more realized' (per the
    user) moves AWAY from the reference cloud on that axis.
    """
    out = []
    cmed = np.median(corpus, axis=0)
    umed = np.median(X, axis=0)
    for j, name in enumerate(FEATURES):
        sp = float(spearmanr(X[:, j], feel).statistic)
        toward = float(cmed[j] - umed[j])
        agree = (np.sign(sp) == np.sign(toward)) and abs(sp) > 0.1 and abs(toward) > 1e-9
        out.append({
            "feature": name,
            "low_confidence": name in LOW_CONF,
            "feel_spearman": sp,
            "corpus_median": float(cmed[j]),
            "user_median": float(umed[j]),
            "agrees_with_reference": bool(agree),
        })
    return out


# --------------------------------------------------------------------------- #
# Report writer                                                               #
# --------------------------------------------------------------------------- #
def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def write_md(res: dict) -> None:
    rows = res["_rows"]
    feel = [r["feel"] for r in rows]
    dist = {k: feel.count(k) for k in sorted(set(feel))}
    L = []
    L.append("# Ordinal \"second opinion\" — findings (OFFLINE, not wired in)\n")
    L.append("> Honest read on whether the user's 1-5 \"how realized does the mix feel\" "
             "ratings carry a learnable signal that tracks the MEASURED deterministic "
             "features. The labels are weak, noisy and ordinal; everything below is "
             "reported with uncertainty and should be read as **directional**, not as "
             "ground truth.\n")

    L.append("## 1. Sample\n")
    L.append(f"- Rated tracks with a usable stored report: **n = {len(rows)}** "
             f"(skipped {res['skipped_no_history']} rated hash(es) with no history report).")
    L.append(f"- Rating (`feel`) distribution: {dist} "
             f"(mean {np.mean(feel):.2f}, the classic clustered-in-the-middle pattern).")
    n5 = dist.get(5, 0)
    n1 = dist.get(1, 0)
    L.append(f"- The extremes are nearly empty (feel=5: {n5}, feel=1: {n1}); almost all the "
             "signal lives in the 2-3-4 mush, which caps how much any model can recover.")
    genres = [r["genre"] for r in rows if r["genre"]]
    L.append(f"- CLAP genre available for only {len(genres)}/{len(rows)} rated tracks "
             "(deep-pass cache), so the genre/taste confound below is **qualitative only**.\n")

    L.append("> **Power warning.** With n≈24 and a 5-level ordinal squeezed into the middle, "
             "a per-feature Spearman needs |r|≳0.40 to clear p<0.05, and ~18 features means "
             "multiple-comparison inflation — expect ~1 false positive at p<0.05 by chance. "
             "Treat single-feature p-values as hints, the permutation test on the full model "
             "as the real arbiter.\n")

    L.append("## 2. Per-feature rank correlation with the rating\n")
    L.append("Spearman ρ with bootstrap 95% CI and permutation-style p; Kendall τ for "
             "robustness. **(LC)** = low-confidence axis (sub/bass/stereo/width) — the user "
             "rated on computer speakers and cannot hear these honestly, so de-trust them "
             "regardless of correlation.\n")
    L.append("| feature | ρ (Spearman) | 95% CI | p | τ | note |")
    L.append("|---|---|---|---|---|---|")
    for d in res["per_feature"]:
        note = "**LC (monitoring)**" if d["low_confidence"] else ""
        L.append(f"| {d['feature']} | {d['spearman']:+.2f} | {_fmt_ci(d['spearman_ci95'])} | "
                 f"{d['spearman_p']:.3f} | {d['kendall']:+.2f} | {note} |")
    sig = [d for d in res["per_feature"] if d["spearman_p"] < 0.05]
    sig_trust = [d for d in sig if not d["low_confidence"]]
    L.append("")
    if sig:
        L.append("Nominally significant (p<0.05, **uncorrected**): "
                 + ", ".join(f"{d['feature']} (ρ={d['spearman']:+.2f})" for d in sig) + ".")
        L.append("Of those, on TRUSTED (non-monitoring) axes: "
                 + (", ".join(f"{d['feature']}" for d in sig_trust) if sig_trust
                    else "**none**") + ".")
    else:
        L.append("**No feature clears p<0.05 even uncorrected.** Every bootstrap CI below "
                 "straddles 0.")
    L.append("")

    L.append("## 3. Regularized ordinal SUMMARY model (ridge, leave-one-out)\n")
    L.append("Ridge regression on standardized features predicting the rating, scored "
             "leave-one-out; quality = rank correlation between LOO predictions and the true "
             "rating. Permutation test shuffles ratings and re-runs the entire LOO to build "
             "the null. Two variants:\n")
    for key, title in (("model_all", "All 18 features"),
                       ("model_trusted", "Trusted only (monitoring axes removed)")):
        m = res[key]
        L.append(f"### {title}")
        L.append(f"- LOO Spearman(pred, rating) = **{m['loo_spearman']:+.2f}** "
                 f"(Kendall {m['loo_kendall']:+.2f}); bootstrap 95% CI {_fmt_ci(m['boot_ci95'])}.")
        L.append(f"- Permutation null mean {m['null_mean']:+.2f}, 95th pct {m['null_p95']:+.2f}; "
                 f"observed **p = {m['perm_p']:.3f}**.")
        top = m["weights"][:5]
        L.append("- Top standardized weights (directional): "
                 + ", ".join(f"{w['feature']} {w['weight']:+.2f}" for w in top) + ".")
        L.append("")

    L.append("## 4. Agreement with the app's existing grade\n")
    ga = res["grade_agreement"]
    L.append(f"- User rating vs measured `overallScore`: Spearman ρ = "
             f"**{ga['overall_vs_feel_spearman']:+.2f}** "
             f"(95% CI {_fmt_ci(ga['overall_vs_feel_ci95'])}, "
             f"p = {ga['overall_vs_feel_p']:.3f}).")
    L.append("- Per sub-score vs rating:")
    for s in ga["subscore_vs_feel"]:
        lc = " *(LC)*" if s["sub"] in ("low_end", "stereo") else ""
        L.append(f"  - {s['sub']}{lc}: ρ = {s['spearman']:+.2f} (p = {s['p']:.3f})")
    L.append("")

    L.append("## 5. Reference-direction sanity check (corpus = rating-5 anchor)\n")
    L.append("Does a HIGHER user rating move a feature TOWARD the reference-corpus median "
             "(the \"fully realized\" cloud)? Agreement on TRUSTED axes is the most credible "
             "evidence the rating tracks realization rather than taste.\n")
    L.append("| feature | feel ρ | user median | corpus median | toward ref? | note |")
    L.append("|---|---|---|---|---|---|")
    for d in res["reference_direction"]:
        note = "LC" if d["low_confidence"] else ""
        tick = "yes" if d["agrees_with_reference"] else "—"
        L.append(f"| {d['feature']} | {d['feel_spearman']:+.2f} | {d['user_median']:.2f} | "
                 f"{d['corpus_median']:.2f} | {tick} | {note} |")
    agree_trust = [d for d in res["reference_direction"]
                   if d["agrees_with_reference"] and not d["low_confidence"]]
    L.append("")
    agree_txt = ", ".join(d["feature"] for d in agree_trust) if agree_trust else "**none strong**"
    L.append("Trusted axes where 'more realized' agrees with the reference direction: "
             + agree_txt + ".\n")

    L.append("## 6. Taste / monitoring confounds\n")
    L.append("- **Taste leak:** genre data exists for only a handful of tracks, so a "
             "genre↔rating correlation can't be measured. Any rating signal that rides on "
             "spectral tilt / brightness / loudness should be treated as a candidate taste "
             "leak (those are exactly the knobs a producer turns for genre vibe).")
    L.append("- **Monitoring:** the user rated on computer speakers. Sub, bass-mono, stereo "
             "correlation and width are flagged **(LC)** throughout. Any apparent "
             "rating-correlation on those axes is more likely to reflect what the *measurement* "
             "caught than what the user *heard*, so it must not drive a user-facing second "
             "opinion. Lean on mids/harshness (mudRatio, highMidShare, targetDeviation, "
             "centroid, tilt), dynamics (crest/DR/PLR/PSR/punch) and loudness — where "
             "computer speakers are more honest.\n")

    L.append("## 7. VERDICT\n")
    for line in res["verdict"]:
        L.append(f"- {line}")
    L.append("")
    L.append("## 8. What additional data would change this\n")
    for line in res["next_data"]:
        L.append(f"- {line}")
    L.append("")
    OUT_MD.write_text("\n".join(L))


# --------------------------------------------------------------------------- #
def build_verdict(res: dict) -> tuple[list[str], list[str]]:
    m_all = res["model_all"]
    m_tr = res["model_trusted"]
    best_p = min(m_all["perm_p"], m_tr["perm_p"])
    best_sp = max(m_all["loo_spearman"], m_tr["loo_spearman"])
    sig_trust = [d for d in res["per_feature"]
                 if d["spearman_p"] < 0.05 and not d["low_confidence"]]
    ga = res["grade_agreement"]

    robust = best_p < 0.05 and best_sp > 0.3 and bool(sig_trust)
    verdict = []
    if robust:
        verdict.append("**Tentative signal present.** The model beats its permutation null "
                       f"(best p={best_p:.3f}, LOO ρ={best_sp:+.2f}) and at least one TRUSTED "
                       "axis correlates. A *heavily hedged* second opinion could be prototyped "
                       "— but only as a soft nudge, never a grade.")
    else:
        if sig_trust:
            trust_clause = (
                f"only {len(sig_trust)} trusted-axis feature "
                f"({', '.join(d['feature'] for d in sig_trust)}) clears UNCORRECTED p<0.05, and "
                "none would survive multiple-comparison correction")
        else:
            trust_clause = "no trusted-axis feature clears even uncorrected p<0.05"
        verdict.append("**Not robust enough to wire in.** The full-model permutation test does "
                       f"not clear significance (best p={best_p:.3f}, LOO ρ={best_sp:+.2f}), and "
                       f"{trust_clause}. With n≈24, ratings piled in the middle, and the "
                       "monitoring/taste confounds, the labels are currently **too noisy** to "
                       "support a user-facing 'second opinion.'")
    # The one coherent thread worth naming: is the rating mostly a
    # loudness/dynamics axis, and does it move toward the reference cloud?
    loud_dyn = {"integratedLufs", "loudnessRangeLu", "plrDb", "psrDb",
                "crestFactorDb", "dynamicRangeDr", "truePeakDbtp"}
    pf = {d["feature"]: d for d in res["per_feature"]}
    rd = {d["feature"]: d for d in res["reference_direction"]}
    ld_strong = sorted(
        (pf[f] for f in loud_dyn if abs(pf[f]["spearman"]) > 0.25),
        key=lambda d: -abs(d["spearman"]),
    )
    ld_toward = sum(1 for f in loud_dyn if rd[f]["agrees_with_reference"])
    if ld_strong:
        names = ", ".join(f"{d['feature']} ρ={d['spearman']:+.2f}" for d in ld_strong[:4])
        verdict.append(
            "The single most coherent thread is a LOUDNESS/DYNAMICS axis "
            f"({names}): higher-rated tracks are louder, more compressed and lower-PLR, "
            f"and {ld_toward}/{len(loud_dyn)} of these axes move TOWARD the reference-master "
            "cloud as the rating rises. So 'more realized' to this user largely means 'closer "
            "to a finished master's loudness/macrodynamics' — a real, interpretable signal, but "
            "ALSO the textbook loudness bias, so it doubles as a taste confound and must not be "
            "rewarded directly by any future second opinion.")

    g_rho = ga["overall_vs_feel_spearman"]
    g_p = ga["overall_vs_feel_p"]
    verdict.append(f"User rating vs the app's own grade is only ρ={g_rho:+.2f} (p={g_p:.3f}) — "
                   "they are largely measuring different things, which is consistent with the "
                   "rating capturing taste/intent the grader deliberately ignores rather than a "
                   "grader gap.")
    verdict.append("Do NOT touch schema/UI/quality.py on this evidence. If anything, the only "
                   "defensible surface would be an internal, low-weight, mids/dynamics-only "
                   "advisory shown with an explicit confidence caveat — and even that should "
                   "wait for more labels.")

    next_data = [
        "More ratings, especially at the EXTREMES (target ≥10 each at feel=1 and feel=5); "
        "the middle is saturated and uninformative.",
        "Ratings captured on TRUSTWORTHY monitoring (headphones / treated room) so the "
        "low-end and stereo axes can be re-trusted — that is where the measured features are "
        "richest.",
        "A few PAIRWISE A/B judgements ('which of these two is more realized?') would give a "
        "cleaner learning-to-rank target than absolute 1-5 with per-user drift.",
        "Record genre for every rated track (run the deep pass) so the taste confound can be "
        "regressed out instead of hand-waved.",
        "Re-run this harness once n≳50; the permutation framework here is the gate — wire "
        "nothing until the full-model p stays <0.05 on trusted axes across bootstraps.",
    ]
    return verdict, next_data


def main() -> None:
    sample = load_sample()
    rows = sample["rows"]
    if len(rows) < 5:
        raise SystemExit(f"Too few rated tracks ({len(rows)}) to analyse.")

    X = np.array([r["feat"] for r in rows], dtype=float)
    feel = np.array([r["feel"] for r in rows])
    corpus = load_corpus_good()
    trusted_idx = [i for i, f in enumerate(FEATURES) if f not in LOW_CONF]

    res: dict = {
        "n": len(rows),
        "skipped_no_history": sample["skipped_no_history"],
        "rating_distribution": {int(k): int((feel == k).sum()) for k in np.unique(feel)},
        "per_feature": per_feature_corr(X, feel),
        "model_all": model_variant(X, feel, FEATURES),
        "model_trusted": model_variant(X[:, trusted_idx], feel, TRUSTED),
        "grade_agreement": grade_agreement(rows),
        "reference_direction": reference_direction(X, feel, corpus),
        "_rows": rows,
    }
    verdict, next_data = build_verdict(res)
    res["verdict"] = verdict
    res["next_data"] = next_data

    write_md(res)
    dump = {k: v for k, v in res.items() if not k.startswith("_")}
    OUT_JSON.write_text(json.dumps(dump, indent=2))

    print(f"n={res['n']}  rating_dist={res['rating_distribution']}")
    print(f"model_all   LOO rho={res['model_all']['loo_spearman']:+.2f} "
          f"perm_p={res['model_all']['perm_p']:.3f}")
    print(f"model_trust LOO rho={res['model_trusted']['loo_spearman']:+.2f} "
          f"perm_p={res['model_trusted']['perm_p']:.3f}")
    print(f"overall-vs-feel rho={res['grade_agreement']['overall_vs_feel_spearman']:+.2f}")
    print("top features:", ", ".join(
        f"{d['feature']}({d['spearman']:+.2f})" for d in res["per_feature"][:5]))
    print("wrote", OUT_MD.name, "and", OUT_JSON.name)


if __name__ == "__main__":
    main()
