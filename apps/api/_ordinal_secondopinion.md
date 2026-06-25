# Ordinal "second opinion" — findings (OFFLINE, not wired in)

> Honest read on whether the user's 1-5 "how realized does the mix feel" ratings carry a learnable signal that tracks the MEASURED deterministic features. The labels are weak, noisy and ordinal; everything below is reported with uncertainty and should be read as **directional**, not as ground truth.

## 1. Sample

- Rated tracks with a usable stored report: **n = 24** (skipped 1 rated hash(es) with no history report).
- Rating (`feel`) distribution: {1: 2, 2: 9, 3: 6, 4: 6, 5: 1} (mean 2.79, the classic clustered-in-the-middle pattern).
- The extremes are nearly empty (feel=5: 1, feel=1: 2); almost all the signal lives in the 2-3-4 mush, which caps how much any model can recover.
- CLAP genre available for only 3/24 rated tracks (deep-pass cache), so the genre/taste confound below is **qualitative only**.

> **Power warning.** With n≈24 and a 5-level ordinal squeezed into the middle, a per-feature Spearman needs |r|≳0.40 to clear p<0.05, and ~18 features means multiple-comparison inflation — expect ~1 false positive at p<0.05 by chance. Treat single-feature p-values as hints, the permutation test on the full model as the real arbiter.

## 2. Per-feature rank correlation with the rating

Spearman ρ with bootstrap 95% CI and permutation-style p; Kendall τ for robustness. **(LC)** = low-confidence axis (sub/bass/stereo/width) — the user rated on computer speakers and cannot hear these honestly, so de-trust them regardless of correlation.

| feature | ρ (Spearman) | 95% CI | p | τ | note |
|---|---|---|---|---|---|
| loudnessRangeLu | -0.42 | [-0.73, +0.01] | 0.043 | -0.33 |  |
| plrDb | -0.38 | [-0.71, +0.03] | 0.068 | -0.30 |  |
| mudRatio | +0.31 | [-0.12, +0.67] | 0.137 | +0.25 |  |
| integratedLufs | +0.30 | [-0.17, +0.64] | 0.161 | +0.21 |  |
| targetDeviationDb | -0.29 | [-0.67, +0.21] | 0.172 | -0.21 |  |
| crestFactorDb | -0.28 | [-0.69, +0.17] | 0.180 | -0.23 |  |
| truePeakDbtp | +0.26 | [-0.20, +0.60] | 0.219 | +0.15 |  |
| psrDb | -0.18 | [-0.55, +0.26] | 0.401 | -0.13 |  |
| tiltDbPerOct | -0.17 | [-0.61, +0.29] | 0.419 | -0.13 |  |
| dynamicRangeDr | -0.17 | [-0.60, +0.31] | 0.428 | -0.16 |  |
| transientCrestDb | +0.07 | [-0.40, +0.48] | 0.753 | +0.05 |  |
| spectralCentroidHz | +0.07 | [-0.40, +0.51] | 0.760 | +0.05 |  |
| highMidShare | -0.06 | [-0.50, +0.41] | 0.791 | -0.04 |  |
| subRumbleDb | -0.05 | [-0.51, +0.36] | 0.809 | -0.07 | **LC (monitoring)** |
| stereoCorrelation | -0.03 | [-0.39, +0.35] | 0.875 | -0.02 | **LC (monitoring)** |
| widthIndex | +0.03 | [-0.35, +0.39] | 0.875 | +0.02 | **LC (monitoring)** |
| punch | +0.01 | [-0.47, +0.44] | 0.971 | +0.00 |  |
| bassCorrelation | -0.00 | [-0.38, +0.35] | 0.984 | -0.02 | **LC (monitoring)** |

Nominally significant (p<0.05, **uncorrected**): loudnessRangeLu (ρ=-0.42).
Of those, on TRUSTED (non-monitoring) axes: loudnessRangeLu.

## 3. Regularized ordinal SUMMARY model (ridge, leave-one-out)

Ridge regression on standardized features predicting the rating, scored leave-one-out; quality = rank correlation between LOO predictions and the true rating. Permutation test shuffles ratings and re-runs the entire LOO to build the null. Two variants:

### All 18 features
- LOO Spearman(pred, rating) = **+0.31** (Kendall +0.23); bootstrap 95% CI [+0.14, +0.86].
- Permutation null mean -0.08, 95th pct +0.39; observed **p = 0.089**.
- Top standardized weights (directional): targetDeviationDb -0.30, mudRatio +0.26, loudnessRangeLu -0.23, highMidShare -0.21, subRumbleDb -0.15.

### Trusted only (monitoring axes removed)
- LOO Spearman(pred, rating) = **+0.29** (Kendall +0.22); bootstrap 95% CI [+0.06, +0.83].
- Permutation null mean -0.11, 95th pct +0.38; observed **p = 0.097**.
- Top standardized weights (directional): mudRatio +0.23, loudnessRangeLu -0.23, targetDeviationDb -0.22, highMidShare -0.21, integratedLufs +0.14.

## 4. Agreement with the app's existing grade

- User rating vs measured `overallScore`: Spearman ρ = **+0.09** (95% CI [-0.29, +0.46], p = 0.687).
- Per sub-score vs rating:
  - headroom: ρ = -0.29 (p = 0.168)
  - dynamics: ρ = +0.12 (p = 0.575)
  - low_end *(LC)*: ρ = +0.06 (p = 0.792)
  - cleanliness: ρ = +0.04 (p = 0.845)
  - tonal: ρ = +0.03 (p = 0.879)
  - stereo *(LC)*: ρ = +0.02 (p = 0.913)

## 5. Reference-direction sanity check (corpus = rating-5 anchor)

Does a HIGHER user rating move a feature TOWARD the reference-corpus median (the "fully realized" cloud)? Agreement on TRUSTED axes is the most credible evidence the rating tracks realization rather than taste.

| feature | feel ρ | user median | corpus median | toward ref? | note |
|---|---|---|---|---|---|
| integratedLufs | +0.30 | -15.51 | -10.29 | yes |  |
| loudnessRangeLu | -0.42 | 5.94 | 5.18 | yes |  |
| plrDb | -0.38 | 14.53 | 10.44 | yes |  |
| psrDb | -0.18 | 11.90 | 8.82 | yes |  |
| crestFactorDb | -0.28 | 16.16 | 11.96 | yes |  |
| dynamicRangeDr | -0.17 | 13.65 | 10.00 | yes |  |
| truePeakDbtp | +0.26 | -0.17 | 0.38 | yes |  |
| tiltDbPerOct | -0.17 | -6.29 | -5.30 | — |  |
| spectralCentroidHz | +0.07 | 335.30 | 402.45 | — |  |
| subRumbleDb | -0.05 | -19.05 | -26.88 | — | LC |
| targetDeviationDb | -0.29 | 4.78 | 5.45 | — |  |
| mudRatio | +0.31 | 1.05 | 0.95 | — |  |
| highMidShare | -0.06 | 0.02 | 0.02 | — |  |
| stereoCorrelation | -0.03 | 0.95 | 0.94 | — | LC |
| widthIndex | +0.03 | 0.15 | 0.18 | — | LC |
| bassCorrelation | -0.00 | 0.99 | 0.99 | — | LC |
| punch | +0.01 | 0.50 | 0.53 | — |  |
| transientCrestDb | +0.07 | 17.44 | 18.30 | — |  |

Trusted axes where 'more realized' agrees with the reference direction: integratedLufs, loudnessRangeLu, plrDb, psrDb, crestFactorDb, dynamicRangeDr, truePeakDbtp.

## 6. Taste / monitoring confounds

- **Taste leak:** genre data exists for only a handful of tracks, so a genre↔rating correlation can't be measured. Any rating signal that rides on spectral tilt / brightness / loudness should be treated as a candidate taste leak (those are exactly the knobs a producer turns for genre vibe).
- **Monitoring:** the user rated on computer speakers. Sub, bass-mono, stereo correlation and width are flagged **(LC)** throughout. Any apparent rating-correlation on those axes is more likely to reflect what the *measurement* caught than what the user *heard*, so it must not drive a user-facing second opinion. Lean on mids/harshness (mudRatio, highMidShare, targetDeviation, centroid, tilt), dynamics (crest/DR/PLR/PSR/punch) and loudness — where computer speakers are more honest.

## 7. VERDICT

- **Not robust enough to wire in.** The full-model permutation test does not clear significance (best p=0.089, LOO ρ=+0.31), and only 1 trusted-axis feature (loudnessRangeLu) clears UNCORRECTED p<0.05, and none would survive multiple-comparison correction. With n≈24, ratings piled in the middle, and the monitoring/taste confounds, the labels are currently **too noisy** to support a user-facing 'second opinion.'
- The single most coherent thread is a LOUDNESS/DYNAMICS axis (loudnessRangeLu ρ=-0.42, plrDb ρ=-0.38, integratedLufs ρ=+0.30, crestFactorDb ρ=-0.28): higher-rated tracks are louder, more compressed and lower-PLR, and 7/7 of these axes move TOWARD the reference-master cloud as the rating rises. So 'more realized' to this user largely means 'closer to a finished master's loudness/macrodynamics' — a real, interpretable signal, but ALSO the textbook loudness bias, so it doubles as a taste confound and must not be rewarded directly by any future second opinion.
- User rating vs the app's own grade is only ρ=+0.09 (p=0.687) — they are largely measuring different things, which is consistent with the rating capturing taste/intent the grader deliberately ignores rather than a grader gap.
- Do NOT touch schema/UI/quality.py on this evidence. If anything, the only defensible surface would be an internal, low-weight, mids/dynamics-only advisory shown with an explicit confidence caveat — and even that should wait for more labels.

## 8. What additional data would change this

- More ratings, especially at the EXTREMES (target ≥10 each at feel=1 and feel=5); the middle is saturated and uninformative.
- Ratings captured on TRUSTWORTHY monitoring (headphones / treated room) so the low-end and stereo axes can be re-trusted — that is where the measured features are richest.
- A few PAIRWISE A/B judgements ('which of these two is more realized?') would give a cleaner learning-to-rank target than absolute 1-5 with per-user drift.
- Record genre for every rated track (run the deep pass) so the taste confound can be regressed out instead of hand-waved.
- Re-run this harness once n≳50; the permutation framework here is the gate — wire nothing until the full-model p stays <0.05 on trusted axes across bootstraps.
