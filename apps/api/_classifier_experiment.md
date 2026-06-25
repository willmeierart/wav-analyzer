# Offline second-opinion classifier — findings

_Produced by `_classifier_experiment.py` (regenerate any time; raw numbers in
`_classifier_experiment_results.json`). **This is an OFFLINE experiment only — it
is NOT wired into the live report, schema, or grade.** It exists to (a) sanity-check
whether a deterministic linear combination of measured features separates the
user's good masters from negatives, (b) study the SOFT boundary the user's real
(competent-mixer, subtle) negatives will create, and (c) surface where a learned
model DISAGREES with the heuristic grade — those are candidate thresholds to
revisit in `quality.py`._

## Setup

- **Features (18, all deterministic):** integratedLufs, loudnessRangeLu, plrDb,
  psrDb, crestFactorDb, dynamicRangeDr, truePeakDbtp, tiltDbPerOct,
  spectralCentroidHz, subRumbleDb, targetDeviationDb, mudRatio, highMidShare,
  stereoCorrelation, widthIndex, bassCorrelation, punch, transientCrestDb.
  **CLAP clarity is EXCLUDED** — the calibration log documents it as noisy
  run-to-run, so it has no place in a deterministic second opinion.
- **Model:** standardized logistic regression (L2, `C=0.5`, balanced classes) in
  a scaler→LR pipeline so scaling happens inside each CV fold.
- **Soft-boundary design:** train + leave-one-out on the **clear** set
  (46 good = 1; 3 anchors + 36 strong/extreme synthetic = 0). The **30 subtle**
  ablations are **held out** and scored, so their probabilities measure the
  overlap region honestly.

## ⚠️ Tiny-n / circularity caveat (read first)

n ≈ 46 good + 3 real negatives. The synthetic negatives are derived FROM the good
set by perturbing **one axis**, so the model can partly "learn the perturbed axis"
rather than a general good/bad law. **Perfect separation is neither achievable nor
desirable** with a competent mixer's subtle negatives. Every number below is
**directional evidence for threshold placement**, not a verdict, and nothing here
should gate a real grade.

## Headline results

- **Leave-one-out on the clear set (n=85): accuracy 0.74, ROC-AUC 0.82.** Modest
  and honest — there is real but imperfect deterministic signal. Good tracks'
  mean LOO P(good)=0.66 (min 0.00); negatives' mean 0.34 (max 0.86). The overlap
  is exactly the rough/loved good tracks vs the width/over-comp ablations.
- **Standardized feature weights (+ ⇒ pushes toward GOOD):**

  | feature | weight | | feature | weight |
  |---|---|---|---|---|
  | bassCorrelation | **+0.84** | | subRumbleDb | −0.42 |
  | tiltDbPerOct | **+0.75** | | spectralCentroidHz | −0.41 |
  | highMidShare | **−0.68** | | plrDb | +0.36 |
  | targetDeviationDb | +0.68 | | mudRatio | −0.26 |
  | integratedLufs | +0.50 | | widthIndex | +0.28 |
  | stereoCorrelation | +0.47 | | crest/DR/punch | ≈0 |

  The discriminative axes are **bass correlation, spectral tilt, 2–4 kHz share,
  sub-rumble, loudness** — i.e. the model independently rediscovers the axes the
  ablations perturb. Notably **`highMidShare` carries strong weight (−0.68)** even
  though the heuristic's harsh threshold never fires (§Plan finding #1): the
  feature has signal the current `HARSH_GOOD_SHARE=0.18` edge throws away.
  Macro-dynamics (crest/DR/punch ≈ 0 weight) carry almost nothing — consistent
  with the calibration decision to make them a wide floor, not a discriminator.

## Soft-boundary test (held-out subtle ablations)

- Good in-sample P(good): p10 **0.40**, median **0.75**. Subtle ablations:
  median **0.32**, range **0.04–0.80**. **12/30 subtle ablations land inside the
  good cloud** (P(good) ≥ good p10) — a quantified false-negative overlap, exactly
  the realistic regime.
- **Subtle separability by flaw** (mean P(good), lower = still visible to the
  deterministic features):

  | flaw | mean P(good) | reads as |
  |---|---|---|
  | bass_phase | **0.15** | clearly negative even when subtle |
  | rumble | **0.25** | clearly negative |
  | harsh | 0.38 | mixed / uncertain |
  | mud | 0.42 | mixed / uncertain |
  | crushed | 0.54 | ~coin-flip — inside the good cloud |
  | narrow | 0.58 | ~coin-flip — inside the good cloud |

  So even a learned model only reliably catches **subtle bass-phase and rumble**;
  **subtle over-compression and narrowing are not separable** from good on these
  features — matching the heuristic's subtle catch-rate (2/5 and 1/5). This is the
  central, candid result: **for a competent mixer's single-axis subtle negatives,
  a sensible model is uncertain, and that uncertainty is correct.** The aim is
  well-calibrated confidence, not separation.

## Disagreements with the heuristic (candidates for threshold review)

- **Beloved good tracks the model distrusts** (heuristic grades them high): I Sit
  On Acid P=0.16 (heuristic 55), Do Something to Forget 0.22 (96.6),
  Questionmark 1 0.26 (76.8), Natural Language–Izar 0.30 (81.3),
  **Pinwheel 0.37 (98.7)**. These are the warm/dark/scooped/raw loved mixes — the
  model penalizes the very traits the calibration deliberately tolerates. This is
  a **caveat, not an action**: it confirms "good is a continuum" and that synthetic
  negatives bias a learned model against legitimate stylistic choices. It is the
  strongest argument for **real** negatives over more synthetic ones.
- **Strong ablations the model still rates GOOD** (a flaw the feature set
  underweights): strong **narrow** (P≈0.78–0.79) and strong **crushed**
  (P≈0.53–0.77). The heuristic agrees it barely moves these (overall 86–95).
  → If width/over-compression should matter more to the user, that is a
  weight/threshold decision (stereo weight 0.11; macro floor intentionally wide),
  to be made on real data, not asserted here.

## Recommendation

Do **not** ship this model. Use it as a calibration lens: it independently flags
**(1) the harsh metric as the biggest blind spot** (high feature weight, dead
heuristic threshold), and **(2) over-compression + narrowing as weakly
discriminative** at subtle severity. The single most valuable next input is
**real premaster↔master pairs** (see `_negative_data_plan.md` §4): they break the
synthetic circularity, hold content constant, and populate the soft boundary with
*multi-axis* subtle negatives — the only regime where the composite (and any
second-opinion model) can meaningfully discriminate.
