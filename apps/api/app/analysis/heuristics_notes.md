# Mix / Master Heuristics Cache — melodic / electro / IDM

Source-cited reference for the QUALITY-HEURISTICS workstream. It backs the
transparent scorer in `quality.py`: every rule that made it into the score is a
**consensus + measurable** heuristic that we can compute from data the loudness /
spectral / stereo analyzers already produce. Contested or subjective rules are
recorded here as documentation only — they are deliberately **not** scored.

Target material is mostly **unmastered, in-progress mixes (premaster)** with
club + streaming masters as secondary targets.

Each entry is tagged:

- **[C]** consensus / **[~]** contested-or-single-source
- **[M]** measurable / **[S]** subjective
- **[SCORED]** encoded in `quality.py` / **[DOC]** documentation only (not scored)

A caveat the sources repeat (and we honor): every numeric target below is a
**guide, not a pass/fail gate**. The community emphasizes loudness-matched
reference comparison and "address large deviations, ignore small ones" over
hitting exact numbers. That is why our guide-curve path weights generic tonal
deviation lightly and leans on genre-independent *flaws* (mud, harshness).

---

## 1. Loudness targets — premaster vs streaming vs club

| Heuristic | Threshold | Tags | Notes |
|---|---|---|---|
| Premaster peak headroom | peaks ~**-6 dBFS** (range -3 to -6), no master limiter | [C][M][DOC] | "Health indicator," not a delivery spec |
| Premaster integrated loudness | **~-18 to -23 LUFS-I** | [~][M][DOC] | Moderate consensus; *clean peaks* matter more than an exact number |
| Streaming normalization | **-14 LUFS / -1 dBTP** (Spotify/YouTube/Tidal); Apple -16; Amazon -14/-2 dBTP | [C][M][SCORED*] | Universal-safe target |
| Club / DJ / festival master | **-6 to -8 LUFS-I** (often ~-7); louder than -6 ≈ over-compressed | [C][M][SCORED*] | PA limiter squashes transients past this anyway |
| True-peak ceiling | **-1 dBTP** ("non-negotiable" for lossy codecs); -0.3/-0.1 = risk zone | [C][M][SCORED] | Headroom sub-score: full marks ≤ -1, zero ≥ 0 dBFS |

`*` The headroom sub-score rewards an integrated loudness in a **club-ready
-12..-7 LUFS** band and penalizes too-hot / too-quiet, plus a true-peak ramp
(`TP_IDEAL_DBTP=-1.0`). This intentionally spans the streaming↔club window. We do
**not** hard-penalize a quiet premaster as "broken" — it just scores lower on the
loudness-readiness axis, which is honest for a club/stream target.

Sources: musicproductionwiki.com/articles/mixing-headroom-explained.html ·
mixingandmastering.ai/blog/preparing-mix-for-mastering-complete-checklist ·
datamindaudio.ai/free-lufs-reference-sheet-for-streaming-platforms/ ·
izotope.com/en/learn/mastering-for-streaming-platforms ·
trackscore.ai/blog/ideal-lufs-electronic-music ·
weaponsounds.com/blogs/production-tips/mastering-techno-club-vs-streaming-lufs ·
danmurtagh.com/lufs-loudness-standards/

**Contested:** *whether you should master to* streaming targets at all (loudness
war); club masters sometimes run true peak to -0.1..0 since clubs do not codec-
normalize. We keep -1 dBTP as the scored ideal because the same file is usually
also streamed.

---

## 2. Dynamics & punch — DR / crest / PLR / PSR / LRA

| Metric | Target | Tags | Notes |
|---|---|---|---|
| PSR (peak-to-short-term) | **≥ 8** in loudest sections (Ian Shepherd, any genre) | [C][M][SCORED] | Loudness analyzer reports `psrDb` |
| PLR (peak-to-integrated) | higher = more post-normalization punch | [C][M][SCORED] | Dynamics sub-score `PLR_GOOD_DB=11` |
| Crest factor (peak−RMS) | **~9-10 dB** healthy; EDM tolerates **6-12**; 3-5 = squashed | [~][M][SCORED] | `CREST_GOOD_DB=10`, `CREST_FAIL_DB=4` |
| DR / TT meter | **DR12+** very dynamic; **DR8** minimum; **≤DR6** loudness-war casualty | [C][M][SCORED] | `DR_GOOD=8`, `DR_FAIL=3` |
| DR by subgenre | peak techno 5-7 · tech house 6-8 · deep house 7-10 · prog/melodic/trance 8-12 · ambient 12-20+ | [~][M][DOC] | Genre-specific; we use a single genre-neutral band |
| LRA (loudness range) | **3-6 LU** normal for dance; <3 over-static; broadcast/pop 4-12 | [C][M][SCORED] | `LRA_GOOD_LO=4`, `LRA_GOOD_HI=12`, fail <2 / >18 |

Sources: meterplugs.com/blog/2017/05/18/crest-factor-psr-and-plr.html ·
productionadvice.co.uk/how-to-avoid-over-compressing-your-mix/ ·
soundonsound.com/sound-advice/dynamic-range-loudness-war ·
izotope.com/community/blog/what-is-crest-factor ·
trackscore.ai/blog/dynamic-range-electronic-music · secure.aes.org (PSR e-brief 19324)

**Contested:** validity of the DR/TT meter as a quality proxy; whether crest 3-5
is "the modern sound" or a casualty. We score DR/crest as *ranges with soft
ramps*, never pass/fail.

---

## 3. Tonal balance, spectral tilt & target curves

| Heuristic | Threshold | Tags | Notes |
|---|---|---|---|
| Long-term target slope | **≈ -4.5 to -5 dB/oct** (100 Hz-4 kHz), steeper above ~4 kHz | [C][M][SCORED] | Matches `spectral._target_curve` (-4.53, Elowsson & Friberg 2017; -5, Pestana & Reiss) |
| Pink-noise reference | -3 dB/oct (music sits steeper) | [C][M][DOC] | Context for the slope number |
| A target EQ contour exists | pink-ish with extra top/bottom roll-off | [C][M][SCORED] | Basis of match-EQ tools |
| "Match it exactly" | — | [~][S][DOC] | Tools are a compass, not a rulebook; address large deviations only |
| Brightness / spectral centroid | **no absolute target**; EDM lower than rock (sub/kick pulls it down) | [~][M][DOC] | Score relative to a reference, never an absolute Hz gate |
| Smile EQ | — | [~][S][DOC] | Polarizing; exciting vs hollow/fatiguing |

Sources: eecs.qmul.ac.uk/~josh/documents/2014/Pestana%20Reiss%20-%20AES53.pdf ·
secure.aes.org (Elowsson & Friberg 2017, elib 18638) ·
mixinggpt.com/blog/izotope-tonal-balance-control-3-guide ·
diva-portal.org/smash/get/diva2:1557981/FULLTEXT01.pdf ·
dirac.com/resources/target-curve · en.wikipedia.org/wiki/Smiley_face_curve

**In the scorer:** when a trustworthy target (reference/corpus/genre preset) is
chosen, deviation is meaningful and weighted strictly. Against the generic guide
curve, deviation is weighted lightly and the tilt tolerance is widened so a
deliberate warm/dark or bright master is not marked "wrong" (validated: the warm
-5.9 dB/oct Pinwheel mix is not penalized for its tilt).

---

## 4. Low-mid MUD / boxiness  ★ SCORED (mud component)

| Heuristic | Range | Tags | Notes |
|---|---|---|---|
| "Mud" zone | **200-500 Hz** (most-cited); core overlap 200-300 Hz | [C][M][SCORED] | The single most-cited tonal complaint in EDM circles |
| "Boxiness" zone | **300-500 Hz** (some 300-600) | [C][M][SCORED] | Narrower 200-400 Hz often cited as "guiltiest" |
| Subtractive fix | wide bell, **cut -2 to -4 dB @ 250-400 Hz** on secondary elements | [C][M/S][DOC] | The cut is measurable; *which* track is ear-driven |
| Don't boost low-mids | warm-by-cutting-highs, not boosting 200-400 Hz | [C][S][DOC] | — |
| Reverb-induced mud | HPF reverb returns ~300-500 Hz | [C][M][DOC] | Stem-level concern |
| Detection: reference A/B | level-match a pro track ~-6 dB, compare the 300 Hz bulge | [C][M][DOC] | — |

**How we score it (`quality.py`):** `mud_ratio = low_mid_share / mid_share`,
i.e. the 250-500 Hz band's energy share over the 500-2000 Hz core-mid share
(closest bands we have to the 200-500 Hz mud zone). A controlled mix keeps core
mids above its low-mids even when warm. Ramp `MUD_GOOD_RATIO=0.9` →
`MUD_FAIL_RATIO=1.45`; the fail edge sits just above the clean warm reference
(Pinwheel 1.07) so genuine boxiness (~1.4+) is penalized but warmth is not. This
is the heaviest tonal component in guide mode (`TON_GUIDE_W_MUD=0.40`) because
deviation/tilt are unreliable without a real reference and mud is a
genre-independent *flaw*. Validated: dead-dogs 1.40 → mud≈9/100; Pinwheel
1.07 → ≈69/100; castaway 0.52 → 100/100.

Sources: edmtemplates.net/blogs/edm-templates-blog/mixing-for-clarity ·
adrianmilea.com/how-to-fix-muddy-mix/ · adrianmilea.com/why-does-my-mix-sound-muddy/ ·
blog.push.fm/20851/mix-sounding-muddy/ · mastering.com/muddy-mixes/ ·
r/edmproduction "There Are No Shortcuts" guide

---

## 5. Harshness / sibilance  ★ SCORED (harshness component)

| Heuristic | Range | Tags | Notes |
|---|---|---|---|
| Harshness / ear-fatigue band | **2-5 kHz** (penalize sustained resonant peaks) | [C][M][SCORED] | Compounds across layered tracks |
| Sibilance band | **5-10 kHz** (transient) | [C][M][DOC] | De-ess / dynamic EQ; we don't separately score it |
| Tame method | gentle dip or dynamic EQ in band | [C][S][DOC] | — |

**How we score it (`quality.py`):** harshness = share of total energy in the
2-4 kHz `high_mid` band (the core of the 2-5 kHz fatigue region we can resolve).
Ramp `HARSH_GOOD_SHARE=0.18` → `HARSH_FAIL_SHARE=0.30`, mirroring the spectral
analyzer's own `high_mid.share > 0.22` "harsh" flag. It is a guardrail: a normal
mix scores 100 and is never flagged. Validated (all clean): castaway 0.023,
dead-dogs 0.020, Pinwheel 0.031 — none harsh, so none penalized.

Sources: izotope.com/en/learn (harshness/de-essing) · soundonsound.com ·
r/mixingmastering · diva-portal.org/smash/get/diva2:1557981/FULLTEXT01.pdf

---

## 6. Low-end mono management & kick↔bass  ★ SCORED (low-end sub-score)

| Heuristic | Threshold | Tags | Notes |
|---|---|---|---|
| Collapse lows to mono | below **80-150 Hz** (electronic ~100-150) | [C][M][SCORED] | Exact crossover is contested |
| Master-bus correlation | keep **> +0.3** (ideal +0.3..+0.5); < 0 cancels in mono | [C][M][SCORED] | `BASS_CORR_GOOD=0.8`, fail 0.3; `bassMonoSafe = bassCorr > 0.5` |
| Side-channel HPF technique | HPF Side at **100-200 Hz** | [C][M][DOC] | Mix-stage fix |
| Sub vs mid-bass | 20-60 Hz vs 60-250 Hz; sub **≤ ~4 dB above mids** | [~][M][DOC] | Single-source rule of thumb; left advisory |
| Kick↔bass clash | **~20-100 Hz** (often 60-100) | [C][M][DOC] | Masking/sidechain is a stem concern |
| Sidechain duck | kick→bass, ~4:1, ~5 ms attack, ~100 ms release | [C][M][DOC] | Approach is consensus; values illustrative |
| HPF non-bass elements | ~100 Hz default | [C][M][DOC] | Per-track, not master-level |
| Infrasonic / DC cut | below **20-30 Hz** wastes headroom | [C][M][SCORED] | `subRumbleDb`; `RUMBLE_GOOD_DB=-12`, fail -3 |

Sources: mixinggpt.com/blog/controversial-mastering-technique ·
kernaudio.io/guides/stereo/stereo-without-phase-issues ·
blog.imseankim.com/mix-for-club-sound-systems-dj-production-tips-guide/ ·
musicproductionwiki.com/articles/mixing-in-mono-guide.html ·
startcue.io/learn/mixing/kick-and-bass-clash ·
izotope.com/en/learn/7-tips-for-mixing-the-low-end ·
oldcottageaudio.co.uk/low-frequency-management-in-mixing-and-mastering-part-1-filters-and-eq/

**Contested:** strict-mono-everything vs only-the-lowest-octave; exact crossover
(80/100/120/150/175 Hz); whether master-bus HPF gains headroom (minimum-phase HPF
can *raise* peaks). We score correlation + sub-rumble (both robust, measurable);
we do **not** prescribe a crossover frequency.

---

## 7. Stereo width by band & mono compatibility  ★ SCORED (stereo sub-score)

| Heuristic | Threshold | Tags | Notes |
|---|---|---|---|
| Lows mono / narrow | <200 Hz → 0% width | [C][M][SCORED] | Via low-band correlation / `bassMonoSafe` |
| Width grows with frequency | 200 Hz-2 kHz 80-90% · 2-8 kHz 100-110% · >8 kHz 115-125% | [~][S][DOC] | Per-band % is taste/genre-dependent |
| Phase correlation | **> 0** mono-safe; **+0.4..+1.0** ideal; transient dips OK | [C][M][SCORED] | `CORR_GOOD=0.2`, fail -0.2 |
| Overall width sweet spot | side/mid ~**0.3-0.8** | [~][M][SCORED] | `WIDTH_GOOD_LO/HI=0.3/0.8`, fail 0.05/1.5 |
| Mono-sum hard-pan loss | 3-6 dB; low-freq phase damage unrecoverable in master | [C][M][DOC] | Rationale |
| Width-reduction rule | 15-20% fixes most mono issues; >30% needed ⇒ deeper phase problem | [~][S][DOC] | — |

Sources: lordreverb.com/mastering/stereo-width-mastering/ ·
blog.aubiomix.com/blog/safely-apply-stereo-widening-for-a-pro-mix ·
musicproductionwiki.com/articles/mixing-in-mono-guide.html ·
unison.audio/stereo-widening/ · meldaproduction.com (MStereoProcessor manual)

---

## 8. Cleanliness — clipping & DC  ★ SCORED (cleanliness sub-score)

| Heuristic | Threshold | Tags | Notes |
|---|---|---|---|
| Digital clipping | 0 clipped samples; audible, irreversible | [C][M][SCORED] | `CLIP_SAMPLES_FAIL=200`; penalized hardest |
| DC offset | ~0 (< 0.002 good) | [C][M][SCORED] | `DC_GOOD=0.0005`, fail 0.01 |
| Sub-30 Hz rumble | low is good | [C][M][SCORED] | Shared with low-end / tonal |

---

## 9. Reference-track A/B (loudness-matched)  [DOC — methodology]

Near-universal consensus and the least controversial heuristic in the field:
match **integrated loudness within ~0.5 LUFS** (compare at -14 LUFS) before any
A/B, because a 1-2 dB level difference biases judgment. When in doubt make *your*
track slightly quieter. This is *why* the scorer's strict tonal path only
activates when a trustworthy reference/corpus target is loaded — the comparison
is only meaningful loudness-matched against a real reference, which the analyzer
handles upstream.

Sources: productionadvice.co.uk/do-your-mixes-stand-up/ ·
meterplugs.com/blog/2022/06/14/mastering-with-perception-ab.html ·
bchillmix.com/pages/audio-comparison

---

## Summary — what is SCORED vs DOC-only

**Scored (consensus + measurable, computed from existing reports):**
loudness window (streaming↔club) + true peak · DR/crest/PLR/PSR/LRA dynamics ·
spectral tilt + target deviation (strict vs guide) · **low-mid mud (250-500 vs
mids)** · **2-4 kHz harshness** · bass mono correlation + sub-rumble · phase
correlation + width + DC · clipping.

**Documentation-only (contested and/or subjective — deliberately not scored):**
exact mono-crossover frequency · master-bus HPF · sub-vs-mid-bass ratio ·
per-band stereo-width percentages · spectral-centroid absolute target · smile EQ ·
kick/bass sidechain values · per-instrument HPF · DR-by-subgenre · whether to
master to streaming loudness at all. These are surfaced (if at all) as advisory
guidance, never as a pass/fail gate, per the sources' own framing.
