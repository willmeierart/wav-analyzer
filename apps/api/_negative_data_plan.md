# Negative-data + validation plan — maturing the threshold grader

_Companion to `_anatomy_of_good.md` / `_calibration_log.md`. The grader
(`app/analysis/quality.py`) is a **transparent, hand-tuned threshold system**, not
a trained model — so "more data" does not auto-improve grades. Data does two
things: it (a) gives **evidence for where to place a threshold**, and (b) **proves
a known flaw is actually caught**. The corpus has only **3 real negative anchors**,
far too few to estimate a false-negative rate or place thresholds with confidence.
This document defines the offline negative-data infrastructure that closes that
gap, and the concrete real-data collection plan._

All artifacts here are **offline, underscore-prefixed**, and never touch the live
analysis path:

| file | role |
|---|---|
| `_ablation_generator.py` | renders perfectly-labelled synthetic single-flaw negatives |
| `_ablations/` + `_ablations/_ablation_manifest.json` | the rendered WAVs + their labels |
| `_negative_manifest.json` | corpus-shaped manifest of negatives (+ `flawTags`/`flawSeverity`/`flawTier`), metrics back-filled by the validator |
| `_negative_validation.py` | runs the live analyzers read-only and reports per-flaw catch / false-positive / margin |
| `_classifier_experiment.py` (+ `_classifier_experiment.md`) | offline deterministic second-opinion study |

---

## 1. Why synthetic ablations first (cheapest, perfectly labelled)

We take ~5 known-good masters spanning the corpus archetypes and render versions
with **exactly one variable ruined**, offline (numpy/scipy/soundfile only). Because
one axis is changed from a known-good source, each output is:

- a **clean threshold-calibration probe** — we know the ground truth and can sweep
  severity to find where the threshold bites;
- a **deterministic regression fixture** — re-runnable forever, no audio to store
  beyond the cache;
- nearly **free** and **infinitely labellable**.

Sources (reference_library ids): `9b42d6cceb` racing_thoughts (peak/club),
`3e6f6db4a9` Co3mo3 (club), `b2ed8a3ca4` Pinwheel (melodic, the warm clean
reference), `4345651dca` No Rat (melodic, smooth/un-punchy A+), `07d59e0d1a`
Do Something to Forget (lo-fi/soft A+).

### Severity tiers (the key design choice)

The user is a **competent mixer**: their real "needs-work" tracks will be
**subtle/borderline**, not broken. So every source is rendered at two tiers
(plus an `extreme` rung on Pinwheel to bracket saturation):

- **`subtle`** — a borderline, "needs a touch" flaw (e.g. **+2.5 dB** mud, gentle
  over-compression to crest ~10, image only slightly narrowed). This is the
  **realistic test** of whether the grader separates good-but-imperfect from
  genuinely-good.
- **`strong`** — an obvious single-variable flaw (the clean calibration probe;
  these are *supposed* to fire).

---

## 2. Flaw → exact sub-score / threshold map (built from `quality.py`)

The renderer changes one axis; this table maps that axis to the **exact**
sub-score, internal component weight, and named threshold constant that is
supposed to catch it, and records the **measured catch behaviour** from
`_negative_validation.py` (good-set FAST-mode percentiles: dynamics p25 90.1,
tonal p25 92.8, stereo p25 78.7, low_end/cleanliness p25 100).

| flaw (renderer) | sub-score(s) | component & weight | threshold constants | strong catch | **subtle catch (realistic)** |
|---|---|---|---|---|---|
| **mud** (+dB bell @300 Hz) | `tonal` | `TON_GUIDE_W_MUD=0.35` (+ deep stem sharpen) | `MUD_GOOD_RATIO=1.6`, `MUD_FAIL_RATIO=2.6`, `MUD_HOLLOW_LO=0.7` | fires **4/5** (the cleanest peak source only reached ratio 1.60 = the edge) | **0/5 — invisible.** +2.5 dB lands mud ratio 0.97–1.58, all under 1.6 → tonal stays 96–99 |
| **harsh** (+dB bell @3 kHz) | `tonal` | `TON_GUIDE_W_HARSH=0.10` (+ tilt) | `HARSH_GOOD_SHARE=0.18`, `HARSH_FAIL_SHARE=0.30` | **0/5 — never fires**, even `extreme` (+10 dB) only reaches share 0.18 | **0/5 — invisible** (share 0.03–0.06) |
| **rumble** (inject <30 Hz) | `low_end` + `cleanliness` + `tonal` | `LOW_W_RUMBLE=0.25`, `CLN_W_RUMBLE=0.5`, `TON_GUIDE_W_RUMBLE=0.20` | `RUMBLE_GOOD_DB=-15`, `RUMBLE_FAIL_DB=-5` | fires **5/5** | **5/5 fires** (subtle −14 dB just past the −15 edge); overall barely moves (−0…−1.5) |
| **crushed** (soft-sat drive) | `dynamics` | macro floor `DYN_W_MACRO=0.58` + `DYN_W_PUNCH/PCREST` | `DR_GOOD=6`, `PLR_GOOD=7`, `CREST_GOOD=8`, `LRA_GOOD_*`, `PUNCH_LO=0.40` | fires **5/5** (crest 3.8–6.4) | **2/5** — gentle over-comp (crest ~10) mostly inside the wide floor |
| **narrow** (collapse sides) | `stereo` | `ST_W_WIDTH=0.35` | `WIDTH_GOOD_LO=0.3`, `WIDTH_FAIL_LO=0.05` | fires **5/5** but overall drops only ~2–4 (stereo weight 0.11, floors at 65) | **1/5** — width 0.6× stays near/inside the good width band |
| **bass_phase** (flip one ch. low) | `low_end` (+ `stereo`) | `LOW_W_BASS_CORR=0.55`, `LOW_W_BASS_SAFE=0.20` | `BASS_CORR_FAIL=0.3`, `BASS_CORR_GOOD=0.8`; stereo `CORR_GOOD=0.2` | fires **5/5** on `low_end`; **stereo unaffected** (broadband corr ignores a low-band flip) | **5/5 fires** on `low_end` (bass corr 0.57–0.72 ≪ good p10 0.918); overall barely moves |

### Three findings that matter for threshold placement

1. **Harshness is effectively un-graded.** `HARSH_GOOD_SHARE=0.18` sits far above
   where a realistic +5–10 dB 2–4 kHz boost lands (share 0.05–0.18). A genuinely
   harsh mix will not trip it, and 18/46 good tracks already sit at/below the
   harsh ablations' tonal score, so `tonal` cannot discriminate harshness.
   → The 2–4 kHz **share** metric is the wrong shape; consider a tilt-above-2 kHz
   or a narrower resonance/crest measure, and a lower edge.
2. **Single-axis flaws barely move the composite — by design.** Because weight is
   spread across six sub-scores and the macro/width/low-end floors are
   deliberately wide, a single subtle flaw moves the **overall** score by only
   ~0–4 points, so every subtle ablation still grades **A-/A (90–99)** — *above*
   the anchors (88–92). Discrimination of the user's good vs bad lives in the
   **combination** of flaws (the anchors fail several at once), not any one axis.
3. **Sensitivity ranking of the detectors in the subtle regime**
   (most→least sensitive): **bass-correlation ≈ sub-rumble** (fire even subtle) >
   **mud / over-compression** (need a clear flaw) > **width / harsh** (near-blind).
   The two most sensitive use tight thresholds relative to the good distribution;
   the two least sensitive have wide floors and/or low weight.

---

## 3. Real-negative collection plan (what to actually upload)

The synthetic set proves the **mechanics**. Real data is needed to (a) confirm the
flaw signatures look the same on real "needs-work" mixes, and (b) calibrate the
**subtle/borderline** region the synthetic set can only approximate. Two tiers:

### Tier 1 — single-flaw real examples (~5 per category, ~8 categories ≈ 40 files)

For each, upload the mix **and** tag the dominant flaw. Categories map onto the
same sub-scores as above so each directly tests one threshold:

| # | category | maps to (sub-score / constant) | what to send |
|---|---|---|---|
| 1 | **low-mid mud / boxy** | tonal `MUD_*` | mixes that read boxy at 250–500 Hz |
| 2 | **harsh / sibilant / forward 2–4 kHz** | tonal `HARSH_*` + tilt | the category the grader currently MISSES — high priority |
| 3 | **untamed sub / rumble** | low_end+cleanliness+tonal `RUMBLE_*` | no sub HPF, DC-ish <30 Hz energy |
| 4 | **over-compressed / crushed** | dynamics floor `DR/PLR/CREST/PUNCH` | brick-walled, lifeless transients |
| 5 | **narrow / mono / collapsed image** | stereo `WIDTH_*` | flat, no width |
| 6 | **out-of-phase / mono-incompatible low end** | low_end `BASS_CORR_*` | bass that thins/cancels in mono |
| 7 | **boomy / one-note / resonant bass** | tonal mud + low_end (new?) | a resonance the band-share proxy may miss |
| 8 | **dull / dark / no air** *or* **thin / no low end** | tonal tilt `TILT_GUIDE_*` | tilt extremes the guide band should flag |

Goal per category: enough examples (≈5) that the flaw's measured value forms a
small distribution we can compare against the good-set percentiles — i.e. confirm
the threshold sits between "good" and "this category".

### Tier 2 — premaster ↔ final-master PAIRS (the gold tier, ~6–10 pairs)

**Highest value.** Same musical content, two versions (in-progress/premaster vs
the finished master the user is happy with). Because content is held constant and
only quality varies, a pair is a **controlled experiment**: the grader must rank
the master ≥ the premaster, and the per-sub-score **delta** localizes exactly what
improved. Pairs are also the only realistic source of **multi-axis subtle**
negatives (a premaster is usually a little muddy *and* a little narrow *and* a
little hot at once) — which, per finding #2, is the regime the composite actually
needs to discriminate.

---

## 4. What real data would add the MOST value (ranked)

1. **Premaster↔master pairs (Tier 2).** Controlled, multi-axis, subtle — directly
   exercise the *composite*, which single-axis negatives cannot. Even 6–10 pairs
   would let us validate ranking + set a per-pair improvement delta.
2. **Real harsh / forward-2–4 kHz examples.** The one category the grader provably
   misses today; real data is needed to redesign the metric + place a new edge.
3. **Subtle real mud + over-compression.** The synthetic subtle tier shows these
   land inside the good band; real borderline examples calibrate how close is "too
   close".
4. (Lower) more narrow / bass-phase singles — already caught at the sub-score
   level by tight thresholds; mostly need confirmation, not calibration.

Once real negatives land, drop them into `_negative_manifest.json` with the same
`flawTags`/`flawSeverity` fields and re-run `_negative_validation.py` — the
per-flaw catch/margin report and the classifier experiment both pick them up with
no code change (real tracks just need a fast-metric block in the manifest shape).
