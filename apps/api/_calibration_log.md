# Calibration log — Phase-2 overnight scoring re-calibration

Goal: the 46 loved mixes read as GOOD (vast majority B+/A-/A/A+, none in D/F
unless justified), the 3 flawed anchors sit clearly BELOW the good median, with
NO loudness/clipping/true-peak cliff — and the result must be ROBUST (it must not
flicker between runs) and HONEST (report anchors that are metrically close).

Tooling: `_calibration_harness.py` calls the REAL `analyze_quality` on each
corpus track's cached inputs (validated against a true production deep run — see
§6), so iterations are fast and faithful. Temporal features from
`_temporal_features.py`; stable-separator analysis from `_separator_scan.py`;
CLAP noise measured by `_clap_refresh.py`.

---

## BEFORE (ANALYSIS_VERSION 7 / DEEP_ANALYSIS_VERSION 4) — the inverted ranking

GOOD (n=46): median **81.9**, min 55.0, max 98.7
```
F:5  D+:1  D:4   (= 10 good tracks in D/F)
C-:1 C:3  C+:4  B-:6  B:5  B+:3  A-:2  A:10  A+:2
```
ANCHORS:  castaway **B (85.1)**, for my dead dogs v2 **B- (81.8)**, blue **C+ (78.8)**

**Inversion:** castaway (85.1) scored ABOVE the good median (81.9) and above ~half
the good set; 10 loved mixes sat in D/F. Root causes (confirmed in the harness):
1. **Clip safety-cap + cleanliness clip/TP-over penalties** slammed 5 loud good
   masters to the F floor (55) — the good masters clip and go over 0 dBTP; the
   anchors don't.
2. **Dynamics rewarded "more DR/PLR"** — the quiet anchors have the highest macro-
   dynamics in the corpus, so they were rewarded for being quiet.
3. **Mud band too tight (1.1/1.45)** punished warm/dark good mixes (mud up to 2.24)
   while the anchors (1.40/1.57/clean-0.52) slipped through.

---

## AFTER (ANALYSIS_VERSION 8 / DEEP_ANALYSIS_VERSION 5) — final

GOOD (n=46): median **93.4**, min 83.2, max 98.6 — **0 in D/F**, **43/46 ≥ B+**
```
B:3  B+:6  A-:10  A:22  A+:5
```
ANCHORS (deep, guide mode):
  for my dead dogs v2 **B (84.5)** · the blue of distance v2 **B+ (87.1)** · castaway **B+ (89.7)**
  → all three below the good median (93.4); dead dogs/blue clearly low, castaway honestly borderline.

The 3 good mixes still in B are the deliberately-rough loved tracks
(`I Sit On Acid` 83.2, `dmx_krew` 85.3, `Malin 909TX` 85.6) — honest, not D/F.

**Robustness (the key safeguard).** Re-scoring with the most-muddy ("min") CLAP
draw for every track keeps the good set at median 93.0 / **min 82.8 / 0 in D/F**,
and `04 No Rat` stays A — i.e. a bad CLAP draw never craters a good mix. (An
earlier clarity-heavy attempt scored anchors lower but made `No Rat` flicker
A↔B between runs; rejected — see §4/§5.)

---

## Exact grading changes (per subsystem, with rationale)

### Weights (sum 1.0)
`headroom 0.03→0.02 · dynamics 0.19→0.28 · tonal 0.31→0.34 · low_end 0.17→0.13 ·
stereo 0.15→0.11 · cleanliness 0.15→0.12`. Weight moved onto the two subsystems
that carry the real, stable discrimination (dynamics-as-punch, tonal-as-clarity)
and off loudness/cleanliness (no longer quality signals here).

### Headroom — informational
Loud, clipping, over-0-dBTP masters are no longer penalized (weight 0.02). A loud
master does what every good master in this corpus does.

### Dynamics & punch — reframed (the temporal change)
- **Macro-dynamics is now a wide FLOOR** (DR good-edge 8→6, PLR 11→7, crest 10→8,
  LRA band widened to 1.5-13 LU). Every good (and every anchor) clears it; only a
  crushed master fades. It no longer rewards the over-dynamic quiet anchors.
- **Added TEMPORAL transient PUNCH** as the discriminative half: mean punch +
  peak transient crest measured on the LOUDEST sections (`transient.perSection`
  aligned to `structure.sections`, energy within 4 dB of the loudest). Gentle +
  floored (`PUNCH_FLOOR 45`, `PCREST_FLOOR 55`) so an intentionally smooth good
  mix (e.g. `No Rat`, lpm 0.40) is nudged, not tanked. Internal split: macro 0.58
  / punch 0.30 / peak-crest 0.12.
- Rationale: the loud-section body is where a mix should hit; it's the most
  consistent STABLE separator of the anchors (all 3 at 2-22 pctile) and judging it
  temporally protects storytelling mixes with quiet intros.

### Tonal — widened + clarity/rumble carry it (guide mode)
Guide weights: `dev 0.07→0.05 · tilt 0.13→0.10 · rumble 0.10→0.20 · mud 0.55→0.35
· harsh 0.15→0.10 · clarity (new) 0.20`.
- **Mud band widened** 1.1/1.45 → **1.6/2.6**: warm/bass-heavy good mixes (mud to
  2.24) pass; only an extreme low-mid pileup is docked. (The anchors' mud is
  mid-range, so the ratio alone can't carry them — by design.)
- **Sub-rumble tightened** -12/-3 → **-15/-5**: a stable, archetype-independent
  flaw that catches the egregious anchors (dead dogs -11.6, blue -14, top of
  corpus) with minimal good-set collateral.
- **CLARITY (CLAP clean↔muddy)** added but **low weight (0.20) + floored (25)**:
  the margin is noisy run-to-run, so it is a small bounded nudge that leans right
  on average, NOT a hard lever (see §4). Neutral (full) on the fast path; the
  weight redistributes so the fast tonal stays on the same 0-100 scale.

### Cleanliness — DC + rumble only
Clipping and true-peak overs are **no longer scored** (`CLN_W_CLIP 0.45→0`,
`CLN_W_TP_OVER 0.25→0`; DC/rumble 0.5/0.5). They remain surfaced as inputs +
recommendations so a real mastering hazard is still *flagged*, just not graded.

### Safety cap — inert except for destroyed audio
`_safety_cap` no longer binds on clipping/overs/loudness. It only fades a file
where >50% of frames clip (pathologically destroyed audio); the good corpus tops
out at ~3.3% clipped, so no real master is ever capped.

### Explainability (additive schema)
`QualityReport` gains optional `matchedArchetype`, `matchedArchetypeId`,
`archetypeConfidence`, `archetypeRationale` (added to `schema.py` + shared TS).
A soft, descriptive read of which good-archetype a track resembles + a
data-grounded "why it reads good" sentence. Does NOT change the grade. References
stay judgment-free.

---

## Iteration history (harness, deep guide mode)

| # | change | good median | good D/F | good ≥B+ | anchors (castaway / dead dogs / blue) |
|---|---|---|---|---|---|
| 0 | BEFORE (v7/v4) | 81.9 | 10 | 17/46 | **85.1 B / 81.8 B- / 78.8 C+ (INVERTED)** |
| 1 | kill clip cap+cleanliness clip/TP, dynamics→floor+punch, mud widened, clarity-heavy 0.45 | 93.4 | 0 | 42/46 | 85.1 B / 85.8 B / 86.9 B |
| 2 | clarity 0.45 + lean off raw mud | 93.6 | 0 | 44/46 | 82.6 B- / 82.8 B- / 85.1 B |
| ⚠ | **production spot-check exposed CLAP non-determinism** — anchors/`No Rat` grades flickered; clarity-heavy was overfit to one lucky CLAP draw | — | — | — | (rejected) |
| 3 | demote clarity to 0.13, add temporal punch weight, tighten sub-rumble | 93.6 | 0 | 43/46 | 90.5 A- / 86.0 B / 88.0 B+ |
| 4 | **final: clarity 0.20** (balance separation vs noise) | **93.4** | **0** | **43/46** | **89.7 B+ / 84.5 B / 87.1 B+** |

Robustness sweep at iteration 4 (clarity draw = mean / min / max):
good median 93.4 / 93.0 / 93.4, good min 83.2 / 82.8 / 83.2, **good D/F = 0 in all
three**; anchors stay below median in all three.

---

## §6. Production validation (harness == real deep pass)

A true `run_deep_analysis(force=True)` (re-running CLAP fresh, reusing cached
stems) on a single draw:

| track | production | harness (mean / min) |
|---|---|---|
| castaway | 88.3 B+ | 89.7 / 87.7 |
| for my dead dogs v2 | 87.4 B+ | 84.5 / 84.1 |
| the blue of distance v2 | 87.1 B+ | 87.1 / 85.8 |
| 04 No Rat (good) | 94.1 A | ~94 / ~93 |

All anchors land B+ below the good median; `No Rat` is a stable A. Differences vs
the harness mean are within the measured CLAP draw-to-draw noise. This also
confirmed (and fixed) the original CLAP-determinism trap that an earlier
clarity-heavy version had silently overfit to.

---

## Version bumps
- `ANALYSIS_VERSION` 7 → **8** (`analyzer.py`)
- `DEEP_ANALYSIS_VERSION` 4 → **5** (`deep_analysis.py`)

Both invalidate on-disk caches so grades + tonal/dynamics sub-scores recompute.
`ruff` clean on `app/`; `pnpm --filter web build` green (additive schema only);
`pytest` green.

---

## Remaining honest gaps
- **castaway is metrically borderline-good** — its only real flaw (perceived
  muddiness) is reliably visible only to the noisy CLAP signal, so it lands just
  below the good median rather than far below. Forcing it lower would require
  over-weighting an unstable metric and would destabilize good grades.
- **Per-section tonal/mud is not yet computed** (the cached reports only carry
  coarse per-section low/high bands). Punch is fully temporal; tonal mud remains
  whole-track. This is the main place to add temporal awareness next, via an
  audio recompute of per-section low-mid energy.

---

## §7. Temporal pass (v9 / deep v6) — per-section tonal, stereo-over-time, deterministic CLAP

Added per-section spectral fingerprints, per-band stereo-over-time, transition
step sizes, and made CLAP embeddings deterministic. **Schema is additive only**
(`schema.py` + `packages/shared/src/index.ts` in sync).

### What now computes per-section (cheap, in `structure._section_features`)
A Welch PSD on the section's existing audio slice yields `bandShares` (the full
band distribution), `mudRatio` (250–500 Hz vs 500–2000 Hz core mids), `centroidHz`
and `tiltDbPerOct`. These power the **flagship "Tonal balance over time" heatmap**
(time × frequency-band, with a cool→hot MUD lane, playhead-synced, hover band
breakdown) and are surfaced as additive `SectionFeatures` fields.

### KEY FINDING — loud-body mud is informational, NOT a grade lever
The plan was to grade mud on the **loud body** sections (mirroring
`_loud_section_punch`) so a clean intro can't hide a muddy drop. A full-corpus
fast-path sweep showed this is the **wrong** lever for this corpus:

| signal | castaway | dead dogs | blue | good-corpus loud-body mud |
|---|---|---|---|---|
| whole-track mud | 0.52x | 1.40x | 1.57x | median 0.91x |
| **loud-body mud** | **0.54x** | **0.94x** | **1.56x** | median **0.91x, p90 2.11x, max 4.22x** |

Two problems, both fatal to using loud-body mud as a grade lever:
1. **No anchor separation** — all three anchors have *clean* loud bodies
   (0.54 / 0.94 / 1.56x). The anchors sit below the good median for *other*
   (existing) reasons, not mud.
2. **It sinks good tracks** — loud bodies are uniformly bass-denser than the whole
   track, so grading them against the whole-track-calibrated band (good ≤1.6x,
   fail 2.6x) pushed **6 good corpus tracks to B/B-** (tonal crushed to 53–71):
   Ilyes/Cosmic Girl 4.22x → B- (tonal 53), `04_three days of entropy` 3.19x → B-,
   Raxon 2.50x → B-, Malin Genie 2.20x → B, dmx_krew 2.13x → B, Love Transients
   2.09x → B+. Recalibrating the band up far enough to protect the good corpus
   (good ≈2.2x) makes the signal inert *and* still doesn't separate the anchors.

**Decision:** the grade stays on the **robust, calibrated whole-track** mud ratio;
loud-body / per-section mud is surfaced as an **informational** input + detail and
powers the heatmap. This keeps the v7/v8 calibration intact (no good track sinks,
no cliff) while still giving the human the "where does it mud up" view.

Before→after on the affected tracks (reverting loud-body-as-grade):

| track | loud-body-as-grade (rejected) | whole-track grade (shipped) |
|---|---|---|
| Ilyes – Cosmic Girl | 82.0 B- (tonal 53) | **96.9 A** |
| Love Transients | 88.5 B+ (tonal 76) | **95.8 A** |
| Raxon – Acid Call | 81.0 B- (tonal 60) | **93.0 A** |
| 04_three days of entropy | 80.8 B- (tonal 56) | **88.8 B+** (whole-track 2.06x is genuinely high) |
| 01 – Co3mo3 | 94.5 A | **96.1 A** |
| dmx_krew / Malin Genie | 83.6 B / 86.5 B | 84.3 B / 85.9 B (unchanged — genuinely muddy whole-track 2.1/2.24x; pre-existing) |
| **anchors** castaway / dogs / blue | 92.6 A- / 88.3 B+ / 89.4 B+ | **92.5 A- / 88.3 B+ / 89.4 B+** (unchanged) |

### CLAP determinism (fixes the "CLAP clarity caveat")
`embeddings.embed_audio` now slices the track into **fixed, dense, non-overlapping
10 s windows** (the model's training length) and mean-pools their embeddings,
instead of letting HTSAT feature-fusion sample *random* chunks of long audio. Same
file → byte-identical embedding (and therefore clarity margin + genre) across runs.
Verified by `tests/test_temporal.py::test_clap_embedding_is_deterministic`
(`np.allclose(a, b, atol=0, rtol=0)` on a 25 s clip; ran against the real model in
the suite and passed).

### Additive informational signals (not grade levers)
- **Per-band stereo over time** — `stereo.bandCorrelationCurves` (low/mid/high
  correlation + width curves) and `lowCorrDipTimes` (bass correlation dips below
  0.5, a mono-safety flag).
- **Transition step** — `Transition.stepDb` (energy lift across each build/drop).

### Version bumps
- `ANALYSIS_VERSION` 8 → **9** (`analyzer.py`)
- `DEEP_ANALYSIS_VERSION` 5 → **6** (`deep_analysis.py`)

Both invalidate on-disk caches so the new per-section fields recompute (LLM-free,
no token cost on re-view). `ruff` clean on `app/` + `tests/`; `pnpm --filter web
build` green (additive schema only); `pytest` green (6/6, incl. the determinism
test).

---

## §8. Negative-validation pass (v10 / deep v7) — harshness, bass-phase stereo, compound multi-axis flaw

Driven by an offline ablation + classifier validation worker (`_ablations/` =
66 single-flaw ablations across subtle/strong/extreme tiers over the corpus,
`_negative_manifest.json`, `_classifier_experiment.md`, `_anatomy_of_good.md`).
The validation harness `_negative_validation.py` runs the LIVE analyzers
(read-only) over the 46 good + 3 anchors + 66 ablations in FAST mode and reports,
per flaw, whether the relevant sub-score drops below the good p25 and how many
good tracks are false positives. Three gaps it exposed are now fixed. Schema is
additive only (`compoundFlawPenalty`, `compoundFlaws` on `QualityReport`, in sync
in `schema.py` + `packages/shared/src/index.ts`).

### 1. Harshness was provably un-graded → ratio metric (`quality.py`)
The old `HARSH_GOOD_SHARE=0.18` edge sat ABOVE where any realistic 2-4 kHz boost
lands — even a +10 dB harsh ablation only reaches share ~0.18 — so the harsh term
NEVER fired, and the offline classifier found `highMidShare` (−0.68) a strong
discriminator the grader was throwing away. Fix: grade the **2-4 kHz vs 500-2 kHz
core-mid RATIO** (the mirror of the mud ratio), `HARSH_GOOD_RATIO=0.95 ..
HARSH_FAIL_RATIO=1.8`. This is robust to a broadly-bright-but-loved master: the
brightest good track (`I Sit On Acid`, share 0.119) has its 2-4 kHz sitting just
UNDER its core (ratio 0.94) so it is NOT a forward pile-up, while a real harsh
bell pushes the ratio well over 1.
- **Catch:** harsh now fires strong **2/5** + extreme **1/1** (was **0 ever**);
  extreme harsh moves overall **−5.0**, strong **−2 to −2.3**. The raw share is
  still surfaced as an auditable input.
- **Zero false positives:** good harsh-ratio median 0.216, max 0.973 (vs the 0.95
  edge); the single brightest good track loses **0.27** tonal points, every other
  good track scores full marks on harsh. (The harness's coarse composite-tonal
  "FP=5" is mud-driven, not the harsh component.)

### 2. Bass-phase stereo gap → bass-band correlation in the STEREO sub (`quality.py`)
A low-band polarity flip leaves the BROADBAND correlation positive (mids/highs
mask it), so it was only ever caught by `low_end`. The stereo sub now reads the
bass-band correlation directly: `STEREO_BASS_GOOD=0.65 .. STEREO_BASS_FAIL=0.2`,
weight `ST_W_BASS_CORR=0.30` (stereo weights now corr 0.30 / width 0.30 / bass
0.30 / DC 0.10). Edges are GENTLER than `low_end`'s strict mono-safety rule (it
polices gross phase breakdown, not strict mono-compat) and are a deliberate
false-positive guard: the loved wide/detuned-bass track `I Sit On Acid` (bass
corr ~0.70) is spared by the 0.65 edge.
- **Catch (validated on `bass_phase` ablations):** strong ablations now drop the
  STEREO sub from ~97-100 to **84.9-90.2** (bass corr 0.42-0.50), where before it
  did not move at all; `low_end` still drops harder (38-67). The subtle tier
  (corr 0.57-0.72) stays inside the gentler stereo edge and remains fully caught
  by `low_end` — by design.
- **Zero false positives:** good corpus bass corr ≥ 0.92 except `I Sit On Acid`
  (~0.70, spared); it is unchanged 84.0 → 84.0.

### 3. Compound multi-axis flaw penalty (the principled bridge) (`quality.py` §6b)
Both prior passes proved discrimination does NOT live on any single axis: a subtle
single-flaw ablation barely moves the composite and stays above the anchors;
separation lives in the COMBINATION of mild flaws (the anchors are mildly off on
several universals at once, "death by many small cuts"). New transparent, bounded
term: for each classifier-weighted axis (bassCorrelation, tilt, harsh ratio, mud
ratio, width, loud-section punch, sub-rumble) compute a [0,1] "mildness" ramp from
a CLEAN edge (inside the good distribution) to a CLEARLY-FLAWED edge; **cap each
axis at `CMP_AXIS_CAP=0.6`** so BREADTH (several axes mildly off) compounds, not
DEPTH (one deep stylistic deviation); sum, subtract a knee `CMP_KNEE=1.6` that
sits ABOVE the good corpus's own multi-axis load, deduct `CMP_SLOPE=6.0` pts/unit
capped at `CMP_MAX=10.0`. So a single mild flaw is harmless (no re-introduced
cliff) but several simultaneous mild flaws compound. Every contributing axis +
mildness is surfaced (`compoundFlaws`) and explained in the recommendations.
- **Catch (deep guide mode):** `the blue of distance v2` 87.1 → **81.3** (penalty
  **6.1**: narrow + soft + sub-rumble + dark + mud); `for my dead dogs v2`
  84.5 → 84.4 (penalty 0.2); `castaway` 89.7 → 90.0 (penalty 0, only 1 mild axis).
- **No good track sunk:** worst-hit good track `dmx_krew - bad boy` takes penalty
  1.2 (dark + mud + narrow) and lands 83.6 (fast) / unchanged in deep — still B.

### Before → after (the three fixes monkey-patched OFF vs production, `_probe_good.py`)

| | good median | good min | good < B | castaway | dead dogs | blue |
|---|---|---|---|---|---|---|
| **deep** before | 93.4 | 83.2 | 0 | 89.7 | 84.5 | 87.1 |
| **deep** after  | **93.7** | **83.2** | **0** | **90.0 A-** | **84.4 B** | **81.3 B-** |
| **fast** before | 94.1 | 84.0 | 0 | 92.5 | 88.3 | 89.4 |
| **fast** after  | **94.5** | **83.6** | **0** | **92.9 A-** | **88.3 B+** | **83.6 B** |

All 3 anchors stay BELOW the good median in both modes; the good median stays high
(A-/A); **0 good corpus tracks newly sunk below B**; the new stereo bass-weight
actually lifts most good tracks (they have coherent low ends), so the good set
nudges UP, not down.

### Per-flaw catch rates (FAST validation harness, fire = relevant sub < good p25)

| flaw | subtle | strong | extreme | good false-pos |
|---|---|---|---|---|
| mud        | 0/5 | 4/5 | 1/1 | 0 |
| **harsh**  | 0/5 | **2/5** | **1/1** | **0** (was 0 ever) |
| rumble     | 5/5 | 5/5 | 1/1 | 0 |
| crushed    | 2/5 | 5/5 | 1/1 | 0 |
| narrow     | 1/5 | 5/5 | 1/1 | 0 |
| **bass_phase** | 5/5 | 5/5 | 1/1 | 0 (now also drops the STEREO sub) |

Subtle single-flaw ablations correctly stay inside the good band on most axes
(they ARE realistic competent-mixer deviations) — the compound term is what now
catches their COMBINATION, exactly as the anchors demonstrate.

### Version bumps
- `ANALYSIS_VERSION` 9 → **10** (`analyzer.py`)
- `DEEP_ANALYSIS_VERSION` 6 → **7** (`deep_analysis.py`)

Both invalidate on-disk caches so the recalibrated harsh/stereo/compound grade
recomputes. `import app.main` OK; `ruff` clean on `app/` + `tests/`; `pytest`
green (6/6); `pnpm --filter web build` green (additive schema only).
