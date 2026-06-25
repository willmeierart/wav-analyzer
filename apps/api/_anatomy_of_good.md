# Anatomy of "Good" — WAV Analyzer corpus (46 loved mixes + 3 flawed anchors)

_Phase-2 overnight calibration. Source data: `_corpus_manifest.json` (per-track
fast + deep metrics), `_corpus_summary_stats.json` (robust corpus stats),
`_corpus_temporal.json` (per-section / over-time features derived from the cached
full reports), `_corpus_clap_fresh.json` (CLAP re-runs to measure noise)._

---

## 0. The headline finding

**"Good" is a continuum, not clusters, and the 3 anchors are metrically CLOSE to
the good set.** Almost every individual "flaw" an anchor has is *also* present in
a good mix the user loves:

- The good masters are **loud and routinely clip / go over 0 dBTP** (LUFS median
  -10.3, down to -4.9; true-peak median +0.4 dBTP). The anchors are **quieter and
  cleaner** (-13 to -15.6 LUFS). → Loudness / clipping / true-peak overs are the
  OPPOSITE of a "bad" signal here; penalizing them is exactly what inverted the
  old ranking (the quiet, clean anchors floated above 10 loud good masters that
  were slammed to D/F by the clip cap).
- The anchors have the **highest macro-dynamics** in the corpus (DR 13-14, PLR
  13-15) — because they're quiet, not because they're better. Rewarding "more
  dynamics" rewarded the anchors.
- Some good A/A+ mixes are **as muddy, as sub-rumbly, or as un-punchy** as the
  anchors on any single axis (e.g. `06-MNLTH-TIME` has more sub-rumble than
  castaway; `04 No Rat` (A+) has lower punch than every anchor; `01-the_hacker`
  (A-) reads as CLAP-muddy as the anchors).

So discrimination cannot come from any one metric. It comes from the **combination
of cross-archetype universals**: a good mix is rarely weak on punch *and* low-end
clarity *and* low-mid mud at the same time — the anchors are weak on several at
once. And we must be **honest: castaway is genuinely borderline-good.**

---

## 1. The archetypes of good (soft membership, wide tolerances)

The corpus self-organizes (by CLAP genre + metrics) into a few overlapping modes.
Membership is SOFT — many tracks sit between modes — so the tolerances below are
deliberately wide and overlapping. They describe *signatures*, not gates.

### A. Club / hard-hitting & Peak-time / driving techno
`racing_thoughts`, `Co3mo3`, `Spare Parts`, `Firebird`, `NOM2`, `turborave`,
`Stone Tape`, `Evidance`, `Questionmark 2`, `Deepening 991`, `Un-bOx`, `Somnus Ambulo`…
- **Loud** (-7 to -12 LUFS), tight macro-dynamics (LRA 2-6 LU), **strong, defined
  drums** (loud-section punch 0.50-0.59), controlled tilt (-5 to -6 dB/oct),
  deep but controlled low end.
- Temporally: **sustained controlled energy** across the body; contrast comes from
  short breakdowns, not big quiet stretches. Whole-track averages are *fair* here.

### B. Melodic / storytelling (the biggest, widest group)
`Pinwheel` (A+), `No Rat` (A+), `Galactic Neighbourhood`, `Love Transients`,
`Eternal Return`, `Lifeworld`, `Cosmic Girl`, `Ale By The Sea`, `aeon_04`…
- **Wide** on everything: LUFS -8 to -15, LRA 1.9-8.3 LU, centroid 230-810 Hz,
  mud 0.5-2.1. Good because of the *arrangement*, not a tonal target.
- Temporally: **wide macro-dynamics with intentional contrast** — genuine quiet
  intros/breakdowns that recontextualize a fuller body. **This is where a
  whole-track average lies most** (a quiet-intro + full-body track averages to a
  misleading "medium"). Judged on its body/drop, it reads strong.

### C. Lo-fi / hazy & soft
`Do Something to Forget` (A+), `Classless Act` (A+), `Highway Lights`, `It's Ok`,
`Marble Cross`, `Patrick Holland`, `Mikron`…
- **Darker** (tilt to -7.5, low air), warmer low-mids tolerated (mud up to ~1.8),
  gentle dynamics, often un-punchy by design — and that is FINE here.
- Temporally: **steady mood**; little contrast, and that's intentional.

### D. Raw / outsider (the deliberately rough loved tracks)
`05 I Sit On Acid` (loudest, scooped, raw), `dmx_krew - bad boy` (very dark/muddy),
`Malin Genie 909TX` (muddiest), `three days of entropy`.
- These are loved *despite* (or because of) rough edges — very loud + scooped, or
  very warm/muddy. They land at the bottom of the good band (B), which is honest:
  they're great tracks with audible trade-offs.

**Design choice:** because the corpus is a continuum, the grader does NOT hard-bin
a track and apply per-bin gates (brittle). It applies **union-wide tolerances** (so
every archetype passes) and detects the matched archetype only for **explainability**
(`matchedArchetype` + `archetypeRationale` on the report). See `_calibration_log.md`.

---

## 2. Cross-archetype universals (where good-vs-bad really lives)

Regardless of vibe, the loved mixes share:

1. **A body that hits.** In the LOUDEST (groove/drop) sections, the drums have
   transient definition (loud-section punch ≥ ~0.45-0.5, peak crest ≥ ~17-19 dB).
   This is judged *temporally* so a quiet intro doesn't count against it.
2. **A controlled, audible-not-rumbly low end.** Sub-30 Hz energy stays well below
   the bass band (median -27 dB; the loved mixes don't pile up inaudible sub).
3. **Low-mids that don't swallow the mix** *relative to its own balance* — warm is
   fine, boxy/concentrated-in-one-stem is not.
4. **No harsh 2-4 kHz masking pile-up.**

The anchors each fail SEVERAL of these at once; good mixes rarely fail more than one.

---

## 3. What actually separates the anchors (stable-signal analysis)

Ranked by how cleanly all 3 anchors sit on one side of the good distribution
(stable = non-CLAP, non-loudness). Percentiles are the anchors' rank in the good set:

| signal | side | castaway | dead dogs | blue | verdict |
|---|---|---|---|---|---|
| **loud-section punch** | LOW | 22% | 13% | 4% | strong, stable — all 3 soft-bodied |
| **peak transient crest (loud)** | LOW | 22% | 17% | 2% | strong, stable |
| **sub-30 Hz rumble** | HIGH | 85% | 100% | 100% | dead dogs/blue egregious; castaway moderate |
| **low-mid mud ratio** | mixed | 11% (clean!) | 76% | 85% | catches dead dogs/blue, NOT castaway |
| **CLAP clean↔muddy** | LOW(avg) | −0.09 | −0.14 | −0.07 | leans right ON AVERAGE but **NOISY** |

**The CLAP clarity caveat (critical).** CLAP's feature-fusion samples *random*
chunks of long audio, so the clean-vs-muddy margin and the genre label are
**non-deterministic** run-to-run (e.g. castaway clarity drew -0.167 once and -0.017
another time; genre flipped melodic→peak_techno). Several beloved good masters read
*stably* as muddy as the anchors (`01-the_hacker` -0.20, `racing_thoughts` -0.14,
`Un-bOx` -0.09). **CLAP clarity is therefore demoted to a small, bounded nudge** —
it leans the right way on average but cannot be a hard lever without making good
grades flicker between runs. The real discrimination is the STABLE combination
(punch + sub-rumble + mud).

**Per-anchor honest read:**
- **for my dead dogs v2** — clearest case: egregious sub-rumble (-11.6 dB, top of
  corpus), high mud (1.40), soft body (punch 13%/17% pctile). Multiple universals
  fail → lands clearly low (B).
- **the blue of distance v2** — softest body in the whole corpus (punch 4%/2%
  pctile), high mud (1.57) concentrated 85% in one stem, high sub-rumble. → low (B+).
- **castaway** — **honestly borderline-good.** Clean mud (0.52), excellent
  dynamics, fine low end; its *only* real flaw is a soft-ish body (punch 22% pctile)
  and a perceived muddiness that only the noisy CLAP signal reliably sees. It lands
  just below the good median, mingled with the rougher good mixes (`Stone Tape`,
  `MNLTH-TIME`, `the_hacker`) — which is the truthful result.

---

## 4. Temporal awareness — what was made time-aware

Per the user's guidance, grade-driving metrics are evaluated over time where the
data supports it (and where it changes the verdict):

| metric | treatment | why |
|---|---|---|
| **Punch / transient crest** | **TIME-AWARE** — measured on the LOUDEST sections (energy within 4 dB of the loudest), via `transient.perSection` aligned to `structure.sections`. | A quiet intro/breakdown legitimately doesn't punch; judging the *body/drop* stops a storytelling mix from being dragged down by its sparse moments, and stops a uniformly-soft anchor from hiding behind one punchy moment. This is the single biggest temporal change and it directly separates the anchors. |
| **Macro-dynamics (DR/PLR/crest/LRA)** | whole-track, but reframed to a **wide floor** (not "more is better"). | Wide dynamics with intentional contrast is rewarded by NOT being penalized; the floor only catches a genuinely crushed master. Avoids over-crediting the (quiet) anchors' high DR. |
| **Tonal mud / clarity / rumble** | whole-track (NOT yet per-section). | Per-section spectral mud isn't in the cached reports; section `features` only carry coarse low/high bands. Deriving per-section mud would need an audio recompute. Left whole-track for now — noted as the main remaining temporal gap. |
| **Loudness level / headroom** | whole-track, near-informational. | Not a quality discriminator for this corpus. |

`bodyPunchMax` (the single best section) was tested and **rejected** as a signal:
even soft tracks have one punchy moment (anchors 52-65% pctile on it), so the
*sustained* loud-section punch (mean) is used instead.

---

## 5. Per-track summary (final deep grades, grouped by matched archetype)

Grades are the deep, guide-mode score (`ANALYSIS_VERSION 8` / `DEEP_ANALYSIS_VERSION 5`).
`lpm` = loud-section punch, `mud` = low-mid/mid ratio, `rmbl` = sub-rumble dB.

See `_calibration_log.md` for the full sorted table and before→after distributions.
Key reads:

- **Peak/club:** `racing_thoughts` A (tight, punchy, clean), `Co3mo3` A,
  `Spare Parts` A, `Questionmark 2`/`Deepening 991`/`Somnus Ambulo` A — loud, defined
  bodies, controlled low end.
- **Melodic/storytelling:** `Pinwheel`/`No Rat`/`Cosmic Girl` A/A+ — `No Rat` is the
  proof the grader must tolerate a smooth, un-punchy body (lpm 0.40) when the tonal
  is pristine; it now reads A *robustly* (it briefly flickered to B under a muddy
  CLAP draw before clarity was demoted).
- **Lo-fi/soft:** `Do Something to Forget`/`Classless Act`/`Questionmark 1` A+ —
  dark, warm, gentle, and correctly NOT penalized for it.
- **Raw/outsider:** `I Sit On Acid` B, `dmx_krew` B, `Malin 909TX` B — the loved
  rough edges show; bottom of the good band but never D/F.
- **Anchors:** `for my dead dogs v2` B (84.5), `the blue of distance v2` B+ (87.1),
  `castaway` B+ (89.7) — all below the good median (93.4); dead dogs/blue clearly,
  castaway honestly borderline.
