"""Transparent, auditable composite quality score for dance music.

This module turns the *measured* numbers produced by the loudness, spectral and
stereo analyzers into a single 0..100 quality score for melodic / electro / IDM
style dance music.

Design goals (in order):

1. **Transparent** - every sub-score is a documented function of measured input
   values. There is no hidden model, no learned weights, no hallucinated verdict.
2. **Auditable** - each :class:`QualitySubscore` exposes the exact measured
   ``inputs`` (label + value) it was computed from, so a user can re-derive the
   score by hand from the thresholds documented below.
3. **Genre-appropriate** - thresholds target club/festival-ready dance music
   (loud but not crushed, mono-safe sub, gently down-tilted spectrum) rather than
   audiophile classical or broadcast speech.

All thresholds live as named module constants with comments explaining *why*.
The scoring helpers (:func:`_ramp_up`, :func:`_ramp_down`, :func:`_plateau`)
are simple, deterministic piecewise-linear maps from a measured value to 0..100.
"""

from __future__ import annotations

from ..schema import (
    Assessment,
    LoudnessReport,
    MusicalReport,
    QualityReport,
    QualitySubscore,
    QualitySubscoreInput,
    SpectralReport,
    StereoReport,
    StructureReport,
)
from .stems import stem_display

# Neutral note shown instead of fix suggestions for a trusted reference / gold
# standard. References must read as a DESCRIPTION of how they sound, never as a
# mix to repair — so for them every prescriptive recommendation is replaced with
# this single line (mirrors ``reference_library._REFERENCE_RECOMMENDATION``).
REFERENCE_RECOMMENDATION = "Treated as a reference / gold standard — no fix suggestions."

# ---------------------------------------------------------------------------
# Sub-score weights. MUST sum to 1.0 (asserted at import time below).
# Weighting reflects what we can actually fix at the MIX stage for the kind of
# (mostly unmastered, in-progress) material this tool sees. Loudness LEVEL is a
# mastering-stage decision, not a mix-quality attribute, so the "headroom"
# sub-score (which scores loudness LEVEL + true-peak margin) is deliberately
# near-informational: it carries a tiny weight and is surfaced mainly as a
# recommendation ("leave headroom / bring it up at master"). The qualitative
# attributes a producer would actually improve — dynamics, tonal balance (incl.
# low-mid mud), low-end control, stereo/phase and cleanliness — carry essentially
# all of the score. Crucially, real DANGER (digital clipping, true-peak OVERS)
# is NOT scored as "loudness level": it lives in the cleanliness sub-score and in
# a hard safety cap (see _safety_cap), so a clipped file still scores low even
# though loudness level no longer drags the composite.
# PHASE-2 RECALIBRATION (overnight corpus fit, n=46 good + 3 anchors).
# The corpus proved the user's "good" is MULTI-MODAL (club/hard, storytelling,
# soft/ambient, lofi, peak-techno) and that the good masters are LOUD, routinely
# CLIP and sit OVER 0 dBTP, while the flawed anchors are QUIETER and cleaner. So
# loudness / true-peak overs / raw clipping are NOT valid "bad" discriminators
# here — penalizing them inverted the ranking (quiet anchors out-scored loud good
# masters). Real discrimination instead lives in the CROSS-ARCHETYPE UNIVERSALS
# that separated the user's good from the anchors:
#   - PUNCH / transient definition in the LOUD (groove/drop) sections — judged
#     temporally so a quiet intro/breakdown doesn't drag the read down;
#   - CLARITY (low-mid mud controlled relative to the mix's own balance, plus the
#     learned CLAP clean-vs-muddy flag) — all 3 anchors read "muddy";
# so tonal + dynamics carry the weight, while loudness/headroom/cleanliness are
# now near-informational (a loud, clipping, over-0-dBTP master is no longer
# punished for doing what every good master here does).
WEIGHT_HEADROOM = 0.02  # loudness LEVEL + true-peak margin: informational only
WEIGHT_DYNAMICS = 0.28  # macro-dynamics FLOOR + transient PUNCH definition
WEIGHT_TONAL = 0.34  # tonal: mud/clarity is the heaviest discrimination lever
WEIGHT_LOW_END = 0.13
WEIGHT_STEREO = 0.11
WEIGHT_CLEANLINESS = 0.12  # DC / rumble only; clipping + TP overs no longer scored

assert (
    abs(
        WEIGHT_HEADROOM
        + WEIGHT_DYNAMICS
        + WEIGHT_TONAL
        + WEIGHT_LOW_END
        + WEIGHT_STEREO
        + WEIGHT_CLEANLINESS
        - 1.0
    )
    < 1e-9
), "Quality sub-score weights must sum to 1.0"

# ---------------------------------------------------------------------------
# 1. Loudness & headroom thresholds (INFORMATIONAL loudness LEVEL)
# ---------------------------------------------------------------------------
# This sub-score scores loudness LEVEL and the true-peak MARGIN you've left. It
# is deliberately low-weight (WEIGHT_HEADROOM) because level is a mastering-stage
# decision, not a mix-quality attribute. Real true-peak DANGER (overs > 0 dBTP)
# is handled separately under cleanliness/safety (see TP_OVER_* below), not here.
#
# True-peak margin (informational): a finished master routinely sits anywhere
# from ~-1 dBTP up to ~-0.1 dBTP and is perfectly fine, so treat that whole range
# as full marks rather than insisting on <= -1 dBTP (the old -1 dBTP "ideal" was
# over-conservative and was docking impeccable masters such as Pinwheel at
# -0.20 dBTP). Margin only fades toward 0 as the peak approaches a true over;
# the actual OVER penalty lives in cleanliness/safety.
TP_MARGIN_FULL_DBTP = -0.1  # at/under this you've left enough margin = full marks
TP_MARGIN_FAIL_DBTP = 1.0  # well over 0 dBFS = no margin left = zero (informational)
# Integrated loudness LEVEL (informational): this material is mostly unmastered,
# in-progress mixes, so a clean premaster sitting quiet (down to ~-16 LUFS) must
# NOT be dinged — it just needs gain at the master. Full-marks band is therefore
# wide and forgiving on the quiet side; only genuinely crushed-hot or near-silent
# levels fade. Because WEIGHT_HEADROOM is tiny this barely moves the composite;
# it mainly drives the "bring it up / leave headroom" recommendation.
LUFS_CLUB_LO = -16.0  # full-marks band lower edge (premaster-friendly)
LUFS_CLUB_HI = -6.0  # full-marks band upper edge
LUFS_QUIET_FLOOR = -26.0  # below here, loudness-level score bottoms out
LUFS_HOT_CEIL = -2.0  # above here, "too hot" score bottoms out
# Loudness recommendation edges (NOT scored hard — just when to surface advice):
# nudge to bring level up below this, ease off above this. Kept near the
# club-ready zone so the *advice* still points at a sensible master target.
LUFS_ADVISE_LO = -12.0
LUFS_ADVISE_HI = -7.0

# True-peak OVER / safety thresholds (scored under cleanliness + safety cap).
# An over (> 0 dBTP) is real, audible inter-sample / codec distortion danger and
# must hurt regardless of how low-weight "loudness level" became. Full marks
# at/under 0 dBTP, zero by +1 dBTP.
TP_OVER_OK_DBTP = 0.0  # at/under 0 dBFS true peak = safe, full marks
TP_OVER_FAIL_DBTP = 1.0  # at/over +1 dBTP = clearly clipping the converter, zero

# ---------------------------------------------------------------------------
# 2. Dynamics & punch thresholds
# ---------------------------------------------------------------------------
# RECALIBRATION: macro-dynamics (DR/PLR/crest/LRA) are no longer "more is
# better". The good corpus spans DR 7-14, LRA 1.3-10.6 LU, PLR 6-16 dB — a very
# wide, multi-modal range — while the QUIET anchors actually have the HIGHEST
# macro-dynamics (DR 13-14, PLR 13-15), so rewarding more dynamics was rewarding
# the anchors. So macro-dynamics is now a FLOOR: full marks across the whole good
# range, only docking a genuinely crushed/over-limited master. The real dynamics
# quality signal is PUNCH (transient definition) measured TEMPORALLY in the loud
# sections (below).
#
# Macro floors: full marks at/above the "good" edge, fading only toward a truly
# crushed value. The good edges sit at the bottom of the good corpus so every
# good (and every anchor) clears them; only a squashed master fails.
DR_FAIL = 3.0
DR_GOOD = 6.0  # good-corpus min DR ~7.1; full marks by 6 (was 8 -> over-strict)
PLR_FAIL_DB = 4.0
PLR_GOOD_DB = 7.0  # good-corpus min PLR ~6.4; full marks by 7 (was 11)
CREST_FAIL_DB = 4.0
CREST_GOOD_DB = 8.0  # good-corpus min crest ~8.6; full marks by 8 (was 10)
# Loudness range (LRA) plateau. The good set runs 1.3..10.6 LU and a tight club
# master (low LRA) is just as valid as a wide storytelling one, so the band is
# wide on BOTH sides; only a near-static (<1) or wildly uneven (>16) master fades.
LRA_FAIL_LO = 0.5
LRA_GOOD_LO = 1.5
LRA_GOOD_HI = 13.0
LRA_FAIL_HI = 20.0
# Macro-dynamics is one *floor* sub-component; the four meters are blended then
# the PUNCH definition carries the discriminative half.
DYN_W_DR = 0.35
DYN_W_PLR = 0.25
DYN_W_CREST = 0.25
DYN_W_LRA = 0.15

# --- Transient PUNCH definition (TEMPORAL: judged in the loud sections) -------
# The single most consistent DSP separator of the user's good from the anchors is
# how hard the track HITS in its loud (groove/drop) sections. Measuring this only
# on the loud sections (energy within LOUD_SECTION_DB of the loudest) is the
# temporal fix: a storytelling mix with a quiet intro/breakdown is judged on its
# DROP, not on a misleading whole-track average, and a uniformly-soft anchor
# can't hide a weak body behind one punchy moment.
# Good loud-section punch: p10 0.45, median 0.52, p90 0.59. Anchors 0.40..0.48.
# But several beloved good mixes are intentionally un-punchy (smooth melodic:
# 04 No Rat 0.40, Lifeworld 0.44), so punch is scored GENTLY with a high floor —
# it nudges the ranking, it does not gate it.
LOUD_SECTION_DB = 4.0  # sections within this many dB of the loudest = the "body"
PUNCH_LO = 0.40  # at/below -> punch component bottoms out (at PUNCH_FLOOR)
PUNCH_HI = 0.58  # at/above -> full punch marks
PUNCH_FLOOR = 45.0  # most a soft (but intentional) mix loses on the punch term
# Peak transient crest in the loud sections (dB): a second, corroborating punch
# read. Good loud-section peak crest median ~19 dB; anchors 15.7..17.6. Also
# gentle + floored (a dense wall-of-sound good master can read low here too).
PCREST_LO = 15.0
PCREST_HI = 20.0
PCREST_FLOOR = 55.0
# Within the dynamics sub-score: macro FLOOR vs PUNCH definition. Punch is the
# discriminator but kept to <half so an intentionally smooth good mix isn't tanked.
DYN_W_MACRO = 0.58
DYN_W_PUNCH = 0.30
DYN_W_PCREST = 0.12

# ---------------------------------------------------------------------------
# 3. Tonal balance thresholds
# ---------------------------------------------------------------------------
# Deviation (dB RMS) from the target curve. Mirrors spectral analyzer's
# verdict bands (< 4 good, < 7 warn, else bad).
DEV_GOOD_DB = 4.0
DEV_FAIL_DB = 8.0
# Spectral tilt. Mirrors spectral analyzer's "-5.5..-2.0 dB/oct" good band.
TILT_GOOD_LO = -5.5
TILT_GOOD_HI = -2.0
TILT_FAIL_LO = -8.0  # too dark
TILT_FAIL_HI = 0.0  # flat/bright/harsh
# Lenient band used when NO trustworthy reference/corpus target was chosen and we
# are only comparing to the generic literature-average guide curve. A deliberate
# warm/dark or bright master shouldn't be marked "wrong" against a generic ideal
# (validated on James Shinra - Pinwheel: an impeccable but warm -5.9 dB/oct mix
# was being penalized hardest). Deviation also carries less weight in this case.
TILT_GUIDE_GOOD_LO = -6.8
TILT_GUIDE_GOOD_HI = -1.5
TILT_GUIDE_FAIL_LO = -9.5
TILT_GUIDE_FAIL_HI = 1.0
# Sub-30 Hz rumble (dB vs 30-120 Hz bass). Higher (less negative) = more
# inaudible sub energy = a muddy/wasteful low end. RECALIBRATION: tightened from
# -12/-3 to -15/-5. Sub-rumble is one of the few STABLE signals that separates the
# flawed anchors (for-my-dead-dogs -11.6 dB, blue -14.0 dB sit at the very top of
# the corpus) from the good set (median -27, p90 -20) — a genuine, archetype-
# independent flaw. The window stays above all but the most rumble-laden good
# masters, so the collateral on the good set is minimal.
RUMBLE_GOOD_DB = -15.0
RUMBLE_FAIL_DB = -5.0
# Low-mid "mud"/boxiness: ratio of 250-500 Hz energy share to the 500-2000 Hz
# core-mid share. When the low-mids rival or exceed the core mids the mix reads
# boxy/muddy — the single most-cited tonal complaint in EDM-production circles
# (r/edmproduction's "There Are No Shortcuts": "muddiness ... too much low-mid
# energy, roughly 200-500 Hz"; Sound on Sound; iZotope). This is a
# genre-independent *mix* flaw (a deliberately warm master still keeps its core
# mids above its low-mids), so it is scored even against the generic guide curve,
# and it carries the heaviest tonal weight in guide mode because deviation/tilt
# are unreliable without a real reference. A coarse full-mix proxy for what stem
# mud/masking nails precisely in the deep pass. Validated: dead-dogs(muddy)=1.40,
# Pinwheel(warm,clean)=1.07, castaway=0.52. The fail edge is set just above the
# clean reference (1.07) so a genuinely boxy mix (>~1.4) is penalized while a
# warm-but-controlled low end is not.
# The "good" edge is set just above a clean, intentionally WARM master so a
# controlled low end earns full marks, while a genuinely boxy mix still tanks:
# validated Pinwheel(warm,clean)=1.07 -> full marks, dead-dogs(muddy)=1.40 ->
# ~14/100, castaway=0.52 -> full marks. (Old 0.9 edge wrongly docked the warm
# master ~30 pts of mud score.)
# RECALIBRATION: the raw low-mid/mid ratio does NOT cleanly separate good from
# bad here — the good corpus runs mud 0.14..2.24 (warm/dark club & lofi mixes
# legitimately carry lots of low-mid), and the anchors (1.40, 1.57) sit INSIDE
# that good range, below several beloved good mixes (up to 2.24). So the old
# 1.1/1.45 band was punishing good warm mixes, not catching the anchors. The band
# is widened so a mix is only docked for an EXTREME, uncontrolled low-mid pileup;
# the real mud discrimination comes from (a) how CONCENTRATED that low-mid is in a
# single stem (deep pass) and (b) the learned CLAP clean-vs-muddy flag — both of
# which separate the anchors without punishing a controlled warm low end.
MUD_GOOD_RATIO = 1.6  # at/below this (and at/above MUD_HOLLOW_LO) = full marks
MUD_FAIL_RATIO = 2.6  # at/above this = badly boxed-in, zero
# Low-mid mud is scored as a PLATEAU, not a one-sided ramp. A full, natural mix
# keeps its low-mid (250-500 Hz) and core-mid (500-2000 Hz) energy in a sweet-spot
# band; BOTH extremes are a departure:
#   - the MUDDY side (low-mid rivals/exceeds the mids) is the heavily-cited mix
#     flaw and is scored hard (MUD_GOOD_RATIO..MUD_FAIL_RATIO, unchanged — these
#     are well-calibrated: dead-dogs 1.40, blue 1.57);
#   - the HOLLOW/SCOOPED side (low-mid sitting far BELOW the mids) reads thin and
#     is also a departure, but a far milder and often deliberate one, so it earns
#     only a GENTLE, capped penalty rather than a one-sided ramp's full marks.
# Without this, a deeply scooped low-mid (castaway, ratio 0.52) wrongly scored a
# perfect 100 on mud and pushed castaway's whole tonal sub above the impeccable
# reference (Pinwheel, ratio 1.07). The hollow penalty drops castaway's tonal off
# 100 to the low-90s so Pinwheel >= castaway on tonal, while leaving the
# warm/controlled band (Pinwheel 1.07) and the muddy thresholds untouched.
MUD_HOLLOW_LO = 0.7  # at/above this (up to MUD_GOOD_RATIO) = full marks
MUD_HOLLOW_FLOOR = 0.0  # a fully hollow low-mid (no 250-500 Hz energy at all)
MUD_HOLLOW_MAX_PENALTY = 40.0  # most a scooped low-mid can cost the mud component
# Harshness / forwardness: 2-4 kHz "high-mid" energy RELATIVE TO the 500-2000 Hz
# CORE-MID band. 2-5 kHz is the broadly-agreed ear-fatigue / harshness region
# (iZotope; Sound on Sound; r/mixingmastering); a forward/harsh top end shows up
# as the 2-4 kHz octave RIVALING the core mids, exactly mirroring how the mud
# metric reads the 250-500 Hz low-mids rivaling the core mids (boxy/muddy). This
# ratio is the right lever and the raw share was NOT: an offline ablation +
# classifier pass (see _calibration_log.md §8, _classifier_experiment.md) proved
# the previous HARSH_GOOD_SHARE=0.18 edge sat ABOVE where any realistic 2-4 kHz
# boost lands (even a +10 dB harsh ablation only reaches share ~0.18), so the
# harsh term NEVER fired while the classifier found highMidShare a strong
# discriminator the grader was throwing away. The ratio fixes the placement AND
# is robust to a broadly-bright-but-loved master: the rawest/brightest good track
# (`I Sit On Acid`, share 0.119) has its 2-4 kHz energy sitting just UNDER its big
# 500-2 kHz core (ratio 0.94), so it is NOT a forward 2-4 kHz pile-up — whereas a
# real harsh bell pushes the ratio well above 1 (Co3mo3 +6 dB → 1.49, the +10 dB
# extreme → 2.42). Calibrated against the harsh ablations + the full good corpus
# (good ratio max 0.97), so the whole good set scores full marks (zero false
# positives) while genuine harsh boosts register and an extreme harsh clearly
# penalizes. The raw share is still surfaced as an auditable input.
HARSH_GOOD_RATIO = 0.95  # 2-4 kHz well under the core mids = no harsh pile-up
HARSH_FAIL_RATIO = 1.8  # 2-4 kHz clearly rivals/exceeds the core mids = harsh, zero

# --- Learned CLARITY flag (CLAP clean-vs-muddy margin; deep pass only) ---------
# CLAP scores a contrastive margin = cos(audio,"clean...mix") - cos(audio,
# "muddy...mix"); >0 leans clean, <0 leans muddy. Validated as a sign-flag (the
# magnitude is noisy), it is the ONE signal that flags ALL THREE anchors muddy
# (castaway -0.152, dead dogs -0.162, blue -0.085) while the good corpus medians
# +0.018. It complements the full-mix mud RATIO (which the anchors slip through):
# a confidently-muddy CLAP read docks the tonal score, a clean/borderline read
# does not. Gentle + floored so the handful of good mixes that also lean slightly
# muddy (Deepening -0.110, Eternal Return -0.100) are only nudged, not tanked.
# Only available on the deep path; on the fast path clarity is neutral (full).
CLARITY_MUDDY = -0.16  # at/below this margin -> bottoms out (at CLARITY_FLOOR)
CLARITY_CLEAN = 0.02  # at/above this margin -> full marks (good-corpus median)
CLARITY_FLOOR = 25.0  # most a confidently-muddy CLAP read can cost the component
# Internal weights of the five tonal components (sum to 1.0).
# Strict: used when the user chose a trustworthy target (a reference track, a
# corpus average, or a genre preset) — deviation from *that* is meaningful.
TON_W_DEV = 0.24
TON_W_TILT = 0.15
TON_W_RUMBLE = 0.13
TON_W_MUD = 0.23
TON_W_HARSH = 0.12
TON_W_CLARITY = 0.13
# Guide: used against the generic default curve (the corpus / plain-upload case).
# Deviation matters far less (it's only a generic ideal) and tilt is a stylistic
# choice (warm/dark masters are valid), so weight shifts onto the two genre-
# independent CLARITY signals that actually separated the user's good from the
# anchors: the controlled-low-mid MUD ratio and the learned CLAP clean-vs-muddy
# flag. Together they dominate guide-mode tonal.
# CLARITY is the LOW-weight here: the CLAP clean-vs-muddy margin is genuinely
# noisy run-to-run (CLAP feature-fusion samples random chunks of long audio), so
# several beloved good masters read as "muddy" as the anchors on a given draw.
# Leaning on it heavily would make a track's grade FLICKER between runs, so it is
# kept to a small, bounded nudge (it leans the right way on AVERAGE) while the
# STABLE signals — controlled low-mid mud, sub-rumble and (in dynamics) transient
# punch — carry the real discrimination.
TON_GUIDE_W_DEV = 0.05
TON_GUIDE_W_TILT = 0.10
TON_GUIDE_W_RUMBLE = 0.20
TON_GUIDE_W_MUD = 0.35
TON_GUIDE_W_HARSH = 0.10
TON_GUIDE_W_CLARITY = 0.20

assert (
    abs(TON_W_DEV + TON_W_TILT + TON_W_RUMBLE + TON_W_MUD + TON_W_HARSH + TON_W_CLARITY - 1.0)
    < 1e-9
), "Strict tonal component weights must sum to 1.0"
assert (
    abs(
        TON_GUIDE_W_DEV
        + TON_GUIDE_W_TILT
        + TON_GUIDE_W_RUMBLE
        + TON_GUIDE_W_MUD
        + TON_GUIDE_W_HARSH
        + TON_GUIDE_W_CLARITY
        - 1.0
    )
    < 1e-9
), "Guide tonal component weights must sum to 1.0"

# --- Deep-pass stem-mud refinement (opt-in; only when separated stems exist) -
# The fast tonal-mud score above is a coarse FULL-MIX proxy (250-500 Hz share vs
# core-mid share). When the deep pass has separated stems, it tells us precisely
# *which* stem owns the mix's 250-500 Hz energy and how concentrated that
# ownership is. We use that to SHARPEN the existing mud penalty (never to relax a
# clean mix up to full marks):
#   - a single stem hogging the low-mids = a real, pin-pointable buildup the
#     producer can actually fix, so the penalty is sharpened;
#   - low-mids spread evenly across all stems = diffuse energy with no clear
#     offender, so the penalty is softened a little.
# The multiplier maps the dominant stem's low-mid contribution share
# (0.25 = perfectly even across the 4 stems .. 1.0 = one stem owns it all) onto a
# penalty scale, and it only ever scales an EXISTING penalty (100 - mud_score).
# A clean mix (mud_score == 100, zero penalty) is therefore untouched: the deep
# pass can never change the quality of a mix that was not muddy to begin with,
# which keeps the deep-refined score consistent with the fast one for good mixes.
STEM_MUD_EVEN_SHARE = 0.25  # four stems contributing equally to the low-mids
STEM_MUD_SHARPEN_LO = 0.8  # even spread across stems -> soften the penalty
STEM_MUD_SHARPEN_HI = 1.4  # one stem hogs the low-mids -> sharpen the penalty

# ---------------------------------------------------------------------------
# 4. Low-end control thresholds
# ---------------------------------------------------------------------------
# Bass correlation: sub/bass must be near-mono so it survives mono club rigs.
# Matches stereo analyzer's bassMonoSafe = bassCorrelation > 0.5 rule.
BASS_CORR_FAIL = 0.3  # below this, low end is effectively un-mono / out of phase
BASS_CORR_GOOD = 0.8  # at/above this, bass is solidly mono-safe
# Internal weights of the low-end components (sum to 1.0).
LOW_W_BASS_CORR = 0.55
LOW_W_BASS_SAFE = 0.20
LOW_W_RUMBLE = 0.25

# ---------------------------------------------------------------------------
# 5. Stereo & phase thresholds
# ---------------------------------------------------------------------------
# Overall phase correlation. Mirrors stereo analyzer (>= 0.2 good, >= -0.2 warn,
# else bad). Negative correlation cancels in mono.
CORR_FAIL = -0.2
CORR_GOOD = 0.2
# Stereo width (side/mid energy ratio). Mirrors stereo analyzer's "~0.3-0.8"
# sweet spot; too narrow = flat, too wide = hollow / mono-fragile.
WIDTH_GOOD_LO = 0.3
WIDTH_GOOD_HI = 0.8
WIDTH_FAIL_LO = 0.05  # essentially mono
WIDTH_FAIL_HI = 1.5  # extremely wide
# DC offset (abs). Matches stereo analyzer's "< 0.002 good" reference.
DC_GOOD = 0.0005
DC_FAIL = 0.01
# Bass / low-band phase coherence in the STEREO sub-score. A low-band polarity
# flip / out-of-phase sub (the ``bass_phase`` flaw) leaves the BROADBAND
# correlation positive (the mids/highs are still in phase), so it slipped past
# the stereo sub-score entirely and was only caught by low_end. But an
# out-of-phase low end is a genuine stereo/phase defect (it cancels the kick &
# bass on a mono club rig), so the stereo sub-score now reads the bass-band
# correlation directly. Same edges as low_end's BASS_CORR_* so the two agree.
# The stereo bass edges are GENTLER than low_end's mono-safety rule (0.3..0.8):
# low_end polices strict mono-compatibility, but the stereo sub-score is about
# gross PHASE breakdown / cancellation, so it only bites as the low band heads
# toward a flip. Edge placement is also a false-positive guard: one loved track
# (`05 I Sit On Acid`) runs a wide/detuned bass at correlation ~0.70 — coherent,
# not flipped — and it sits at exactly a B, so the strict 0.8 edge would sink a
# loved mix below B for a stylistic wide bass. 0.65 spares it (and the rest of the
# good corpus sits >= 0.92) while the bass_phase ablations (strong corr 0.42-0.50)
# still clearly drag the stereo score; the subtle tier is still fully caught by
# low_end. Validated: zero good-corpus false positives.
STEREO_BASS_GOOD = 0.65  # at/above this the low band is coherent enough for stereo
STEREO_BASS_FAIL = 0.2  # at/below this the low band is flipping / cancelling
# Internal weights of the stereo components (sum to 1.0).
ST_W_CORR = 0.30
ST_W_WIDTH = 0.30
ST_W_BASS_CORR = 0.30
ST_W_DC = 0.10
assert (
    abs(ST_W_CORR + ST_W_WIDTH + ST_W_BASS_CORR + ST_W_DC - 1.0) < 1e-9
), "Stereo component weights must sum to 1.0"

# ---------------------------------------------------------------------------
# 6. Cleanliness thresholds
# ---------------------------------------------------------------------------
# Clipped samples: 0 is full marks; clipping is penalized hard and fast.
CLIP_SAMPLES_FAIL = 200  # at/over this, clipping component is zero
# DC offset reuses DC_GOOD / DC_FAIL above.
# Sub rumble reuses RUMBLE_GOOD_DB / RUMBLE_FAIL_DB above.
# True-peak OVERS reuse TP_OVER_OK_DBTP / TP_OVER_FAIL_DBTP above: an over is a
# safety/cleanliness flaw (audible converter/codec distortion), so it is scored
# here rather than in the now-informational loudness-level sub-score.
# RECALIBRATION: the good masters here ROUTINELY clip and sit OVER 0 dBTP (median
# +0.4 dBTP, clipping common), while the flawed anchors are cleaner — so clipping
# and true-peak overs are NOT valid quality discriminators for this user and are
# no longer SCORED (they remain surfaced as informational inputs + recommendations
# so a real mastering danger is still flagged). Cleanliness now scores only DC
# offset and inaudible sub-rumble, both genuine, archetype-independent flaws.
CLN_W_CLIP = 0.0  # clipping no longer penalized (good masters clip)
CLN_W_TP_OVER = 0.0  # true-peak overs no longer penalized (good masters go over)
CLN_W_DC = 0.5
CLN_W_RUMBLE = 0.5

# ---------------------------------------------------------------------------
# 6b. Compound multi-axis flaw penalty (the principled bridge)
# ---------------------------------------------------------------------------
# WHY: both the grade pass and the offline ablation/validation pass proved that
# good/needs-work discrimination does NOT live on any single axis. A subtle
# single-flaw ablation barely moves the weighted composite and stays above the
# anchors, and the loved good corpus is a CONTINUUM (see _anatomy_of_good.md) — a
# great mix may be a touch dark, a touch narrow, OR a touch soft and still be
# loved. What separates the 3 needs-work anchors from the good set is that they
# are mildly off on SEVERAL universals AT ONCE. The per-axis sub-scores, tuned
# (correctly) to not punish a single mild deviation, therefore each shrug — and
# the composite never reflects the COMBINATION.
#
# This term reads that combination explicitly. For each classifier-weighted axis
# we compute a bounded "mildness" in [0,1] that ramps from a CLEAN edge (0, sits
# inside the good distribution) to a CLEARLY-FLAWED edge (1, where that axis's own
# sub-score is already penalizing). We sum the mildness across axes and only
# deduct once the TOTAL clears a knee placed ABOVE the good corpus's own multi-
# axis load — so:
#   (a) any single mild flaw (mildness <= 1) cannot breach the knee alone -> a
#       single-axis deviation stays nearly harmless (no re-introduced cliffs);
#   (b) several simultaneous mild flaws sum past the knee and compound into a
#       bounded, explainable deduction.
# It is fully transparent: every contributing axis + its mildness is surfaced.
#
# Each ramp = (CLEAN edge -> m=0, FLAWED edge -> m=1). Edges calibrated from the
# good-corpus percentiles + the anchors (see _probe_calib.py / _calibration_log).
CMP_BASS_CLEAN = 0.70  # bassCorrelation at/above this is coherent enough
CMP_BASS_FLAWED = 0.50  # at/below this the low end is clearly going out of phase
CMP_TILT_CLEAN = -5.8  # tiltDbPerOct: gently down-tilted, normal
CMP_TILT_FLAWED = -7.8  # markedly dark/dull top end
CMP_HARSH_CLEAN = 0.85  # harsh_ratio (2-4 kHz vs core mid): 2-4 kHz sits under mids
CMP_HARSH_FLAWED = 1.6  # 2-4 kHz clearly rivals the core mids (forward/harsh)
CMP_MUD_CLEAN = 1.3  # mudRatio (low-mid vs core mid): controlled low-mids
CMP_MUD_FLAWED = 2.05  # low-mids rival the core mids (boxy/muddy)
CMP_WIDTH_CLEAN = 0.24  # widthIndex at/above this has real stereo image
CMP_WIDTH_FLAWED = 0.10  # essentially mono / collapsed image
CMP_PUNCH_CLEAN = 0.50  # loud-section punch at/above this hits well
CMP_PUNCH_FLAWED = 0.40  # soft, un-punchy body
CMP_RUMBLE_CLEAN = -19.0  # subRumbleDb at/below this = inaudible sub rumble
CMP_RUMBLE_FLAWED = -10.0  # audible, energy-wasting sub-20 Hz rumble
# Per-axis cap on mildness. The discriminator is the BREADTH of mild flaws, not
# the DEPTH of any one: a loved track can be DEEPLY off on a single STYLISTIC
# axis (a lo-fi mix is very dark + narrow + a touch muddy BY DESIGN; a wide acid
# track has a low-correlation bass) yet be a great mix. Capping each axis well
# below 1.0 stops one (or two) deep stylistic deviations from ever reaching the
# knee on their own — only several SIMULTANEOUS mild flaws (the anchors' "death
# by many small cuts") accumulate. This is what keeps the loved-but-rough good
# tracks above B while the multi-axis anchors are penalized.
CMP_AXIS_CAP = 0.6  # most any single axis can contribute to the summed mildness
# Knee + slope. The knee sits above the good corpus's own (capped) summed mildness
# — the worst loved-but-rough good track lands ~1.8-1.9 — so the good set stays
# above B, while the broadly-but-mildly-flawed anchors (capped sum ~1.6-2.7) clear
# it. Bounded so it can never dominate the transparent weighted composite.
CMP_KNEE = 1.6  # summed (capped) mildness below this -> no deduction
CMP_SLOPE = 6.0  # points deducted per unit of mildness above the knee
CMP_MAX = 10.0  # hard cap on the total compound deduction
CMP_FLAW_MIN = 0.20  # min (capped) mildness for an axis to be NAMED in the explanation

# ---------------------------------------------------------------------------
# Safety cap. Digital clipping is irreversible, audible distortion, so a grossly
# clipped file must not float up on the strength of its dynamics/tonal/stereo
# now that loudness LEVEL is near-zero weight. But the cap must be GRADED by clip
# DENSITY, not the raw count: a long track with a handful of isolated, transient
# inter-sample overs (e.g. castaway: 276 clipped frames in 0 contiguous regions
# over ~5 min) is NOT "grossly clipping" and should not be slammed to F — that
# (mild, real) flaw belongs in the graded Cleanliness sub-score, not a binary
# floor. So the cap is:
#   - no cap at all below CLIP_FRAC_SAFE (sparse, isolated overs);
#   - a gentle log-density ramp between SAFE and GROSS;
#   - the hard danger floor only for GROSS sustained clipping (a large fraction
#     of frames clipped, OR many distinct contiguous clipped regions).
# True-peak OVERS keep their graded score under Cleanliness (unchanged); in the
# cap they only bite for a GROSS over well past the isolated inter-sample range,
# so a few small overs never crater the overall. Validated: castaway (276 isolated
# overs, frac ~2e-5, true peak +0.47 dBTP) -> cap does not bind (lands ~B via its
# Cleanliness penalty); Pinwheel (clean) -> no cap (A+).
SAFETY_CAP_CLEAN = 100.0  # clean / sparse isolated overs -> no cap
SAFETY_CAP_DANGER = 55.0  # gross sustained clipping / hard overs -> capped here
# Clip DENSITY thresholds (fraction of frames clipped). The clip count is per
# frame (collapsed across channels in loudness._detect_clipping), so the natural
# denominator is the frame count = duration * sample rate. We don't carry the
# sample rate into the score, so a fixed reference rate turns the count into a
# rate-robust density; the two-orders-of-magnitude SAFE..GROSS span makes the
# residual error from a 48 k vs 44.1 k track immaterial.
CLIP_FRAC_SAFE = 1e-5  # at/below this fraction clipped -> no cap (isolated overs)
# RECALIBRATION: only PATHOLOGICALLY destroyed audio (>50% of frames clipped) is
# capped now; the good corpus tops out at ~3.3% clipped, so no real master binds.
CLIP_FRAC_GROSS = 0.5  # at/above this fraction clipped -> destroyed audio
SAFETY_CAP_SR_REF = 44100.0  # reference rate to convert a clip count into density
# Contiguous clipped REGIONS (>= 3 consecutive clipped frames each, per
# loudness._detect_clipping): isolated transient overs produce 0 regions; a
# handful of brief contiguous overs is tolerable; many distinct clipped sections
# is sustained clipping and forces the floor independent of the raw density.
CLIP_REGIONS_OK = 4.0  # at/below this many regions -> no region-driven cap
CLIP_REGIONS_GROSS = 64.0  # at/above this -> sustained clipping -> danger floor
# True-peak OVER cap edges: an over is already graded under Cleanliness, so the
# cap only intervenes for a GROSS over (well past the isolated inter-sample
# range); a small over like castaway's +0.47 dBTP never caps the overall.
TP_CAP_OK_DBTP = 1.0  # at/under +1 dBTP -> handled by Cleanliness only, no cap
TP_CAP_GROSS_DBTP = 3.0  # at/over +3 dBTP -> grossly over -> danger floor

# Verdict band edges used for the per-subscore / overall verdict.
VERDICT_GOOD_AT = 75.0
VERDICT_WARN_AT = 55.0


# ---------------------------------------------------------------------------
# Scoring primitives (deterministic piecewise-linear 0..100 maps)
# ---------------------------------------------------------------------------
def _clamp(score: float) -> float:
    return max(0.0, min(100.0, score))


def _ramp_up(value: float, lo: float, hi: float) -> float:
    """0 at ``value <= lo``, 100 at ``value >= hi``, linear in between.

    Use when a *higher* measured value is better.
    """
    if hi == lo:
        return 100.0 if value >= hi else 0.0
    return _clamp((value - lo) / (hi - lo) * 100.0)


def _ramp_down(value: float, lo: float, hi: float) -> float:
    """100 at ``value <= lo``, 0 at ``value >= hi``, linear in between (lo < hi).

    Use when a *lower* measured value is better.
    """
    if hi == lo:
        return 100.0 if value <= lo else 0.0
    return _clamp((hi - value) / (hi - lo) * 100.0)


def _plateau(value: float, fail_lo: float, ok_lo: float, ok_hi: float, fail_hi: float) -> float:
    """Trapezoid: 0 at/below ``fail_lo``, ramps to 100 across ``ok_lo``,
    stays 100 through ``ok_hi``, ramps back to 0 at/above ``fail_hi``.

    Use when there is an ideal *band* and both extremes are bad.
    """
    if value < ok_lo:
        return _ramp_up(value, fail_lo, ok_lo)
    if value > ok_hi:
        return _ramp_down(value, ok_hi, fail_hi)
    return 100.0


def _verdict(score: float) -> str:
    if score >= VERDICT_GOOD_AT:
        return "good"
    if score >= VERDICT_WARN_AT:
        return "warn"
    return "bad"


def _grade(score: float) -> str:
    """Map a 0..100 score to a letter grade with +/- bands."""
    bands = [
        (97.0, "A+"),
        (93.0, "A"),
        (90.0, "A-"),
        (87.0, "B+"),
        (83.0, "B"),
        (80.0, "B-"),
        (77.0, "C+"),
        (73.0, "C"),
        (70.0, "C-"),
        (67.0, "D+"),
        (63.0, "D"),
        (60.0, "D-"),
    ]
    for edge, letter in bands:
        if score >= edge:
            return letter
    return "F"


def _inp(label: str, value: str) -> QualitySubscoreInput:
    return QualitySubscoreInput(label=label, value=value)


# A failing input carries a severity (lower = more urgent) and a fix string.
_Rec = tuple[float, str]


# ---------------------------------------------------------------------------
# Sub-score builders. Each returns (QualitySubscore, list[_Rec]).
# Recommendations are only emitted when a measured input actually fails its
# threshold -- never invent problems.
# ---------------------------------------------------------------------------
def _tp_over_score(tp: float) -> float:
    """Safety score for true-peak OVERS: 100 at/under 0 dBTP, 0 by +1 dBTP.

    Used by cleanliness and the safety cap (NOT by the informational loudness
    sub-score), so an over keeps hurting even though loudness LEVEL is low-weight.
    """
    return _ramp_down(tp, TP_OVER_OK_DBTP, TP_OVER_FAIL_DBTP)


def _score_headroom(loudness: LoudnessReport) -> tuple[QualitySubscore, list[_Rec]]:
    tp = loudness.truePeakDbtp
    lufs = loudness.integratedLufs

    # INFORMATIONAL only (tiny WEIGHT_HEADROOM). True-peak MARGIN: full marks
    # across the whole normal master range (down to ~-1, up to ~-0.1 dBTP); margin
    # only fades as the peak nears a true over. The OVER itself is penalized under
    # cleanliness/safety, not here.
    tp_score = _ramp_down(tp, TP_MARGIN_FULL_DBTP, TP_MARGIN_FAIL_DBTP)

    # Integrated loudness LEVEL: full marks across a wide, premaster-friendly band;
    # a clean but quiet in-progress mix is NOT dinged on the score (it just gets a
    # recommendation). Only near-silent or crushed-hot levels fade.
    lufs_score = _plateau(lufs, LUFS_QUIET_FLOOR, LUFS_CLUB_LO, LUFS_CLUB_HI, LUFS_HOT_CEIL)

    score = round(tp_score * 0.5 + lufs_score * 0.5, 1)

    inputs = [
        _inp("True peak", f"{tp:.2f} dBTP"),
        _inp("Integrated loudness", f"{lufs:.1f} LUFS"),
    ]
    detail = (
        "Informational only (low weight): loudness LEVEL is a mastering-stage "
        "decision, so a clean but quiet in-progress mix is not penalized here — "
        "it just gets a recommendation. Notes true-peak margin and whether the "
        f"level sits in a sensible {LUFS_ADVISE_LO:.0f}..{LUFS_ADVISE_HI:.0f} LUFS "
        "master zone. Real danger (true-peak OVERS / clipping) is scored under "
        "Cleanliness and the safety cap instead."
    )

    recs: list[_Rec] = []
    # Loudness LEVEL is noted as advice, not scored hard.
    if lufs > LUFS_ADVISE_HI:
        recs.append(
            (
                lufs_score,
                "Ease off the master gain / limiter input — you're pushing harder "
                "than streaming will allow, so it just gets turned down again "
                f"(currently {lufs:.1f} LUFS; a sensible master zone is "
                f"~{LUFS_ADVISE_LO:.0f}..{LUFS_ADVISE_HI:.0f}).",
            )
        )
    elif lufs < LUFS_ADVISE_LO:
        recs.append(
            (
                lufs_score,
                "This is a quiet, in-progress level — leave the headroom for now and "
                "bring it up at the mastering stage; a touch more limiter or "
                "master-bus drive will get it to club level without crushing it "
                f"(currently {lufs:.1f} LUFS; aim ~{LUFS_ADVISE_LO:.0f}.."
                f"{LUFS_ADVISE_HI:.0f} at master).",
            )
        )

    return (
        QualitySubscore(
            id="headroom",
            label="Loudness & headroom",
            score=score,
            weight=WEIGHT_HEADROOM,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _loud_section_punch(transient, structure) -> tuple[float | None, float | None]:
    """Temporal punch read: mean punch + peak transient crest of the LOUD sections.

    The loud sections (energy within ``LOUD_SECTION_DB`` of the loudest) are the
    track's body/groove/drop — where a mix is *supposed* to hit. Judging punch
    there (rather than as a whole-track average) means a storytelling mix with a
    quiet intro/breakdown is read on its drop, not dragged down by its sparse
    sections, while a uniformly-soft mix can't hide a weak body behind one moment.

    Falls back gracefully: with no per-section data we use the track-level punch /
    crest; returns ``(None, None)`` only when there is no transient read at all.
    """
    if transient is None:
        return None, None
    per = list(getattr(transient, "perSection", None) or [])
    sections = list(getattr(structure, "sections", None) or []) if structure else []
    track_punch = float(getattr(transient, "punch", 0.0) or 0.0)
    track_crest = float(getattr(transient, "crestDb", 0.0) or 0.0)
    if not per:
        return track_punch, track_crest

    by_index = {p.index: p for p in per}
    if sections:
        energies = [(s.index, float(getattr(s, "energyDb", -120.0))) for s in sections]
        loudest = max(e for _i, e in energies)
        loud_idx = [i for i, e in energies if e >= loudest - LOUD_SECTION_DB]
    else:
        loud_idx = list(by_index.keys())

    punches = [
        float(by_index[i].punch)
        for i in loud_idx
        if i in by_index and by_index[i].punch > 0
    ]
    crests = [
        float(by_index[i].crestDb)
        for i in loud_idx
        if i in by_index and by_index[i].crestDb > 0
    ]
    loud_punch = sum(punches) / len(punches) if punches else track_punch
    peak_crest = max(crests) if crests else track_crest
    return loud_punch, peak_crest


def _loud_section_mud(structure) -> float | None:
    """Loud-body low-mid mud: mean per-section mud ratio of the LOUDEST sections.

    Mirrors :func:`_loud_section_punch` for tonal mud. The 250-500 Hz low-mid
    pileup that actually masks a mix lives in its loud (groove/drop) BODY, so we
    judge it there — within ``LOUD_SECTION_DB`` of the loudest section — rather
    than as a whole-track average. That stops a clean sparse intro from hiding a
    muddy drop (and stops a muddy intro from dragging a clean body down): the
    grade reads the body the listener actually dances to.

    Uses the per-section ``features.mudRatio`` stamped by the structure pass
    (the 250-500 vs 500-2000 Hz ratio). Returns ``None`` when no per-section mud
    data is present (older cached reports / degenerate structure), so the caller
    falls back to the whole-track mud ratio and the score is unchanged.
    """
    sections = list(getattr(structure, "sections", None) or []) if structure else []
    if not sections:
        return None
    muds: list[float] = []
    energies: list[float] = []
    for s in sections:
        feats = getattr(s, "features", None)
        mr = float(getattr(feats, "mudRatio", 0.0) or 0.0) if feats is not None else 0.0
        muds.append(mr)
        energies.append(float(getattr(s, "energyDb", -120.0)))
    if not any(m > 0 for m in muds):
        return None
    loudest = max(energies)
    loud = [
        muds[i]
        for i in range(len(muds))
        if energies[i] >= loudest - LOUD_SECTION_DB and muds[i] > 0
    ]
    if not loud:  # no valid mud in the loud band -> fall back to all valid sections
        loud = [m for m in muds if m > 0]
    return sum(loud) / len(loud) if loud else None


def _score_dynamics(
    loudness: LoudnessReport, transient=None, structure=None
) -> tuple[QualitySubscore, list[_Rec]]:
    dr = loudness.dynamicRangeDr
    plr = loudness.plrDb
    crest = loudness.crestFactorDb
    lra = loudness.loudnessRangeLu

    # Macro-dynamics is a FLOOR (full marks across the whole good range; only a
    # crushed master fades) — it no longer rewards the over-dynamic quiet anchors.
    dr_score = _ramp_up(dr, DR_FAIL, DR_GOOD)
    plr_score = _ramp_up(plr, PLR_FAIL_DB, PLR_GOOD_DB)
    crest_score = _ramp_up(crest, CREST_FAIL_DB, CREST_GOOD_DB)
    lra_score = _plateau(lra, LRA_FAIL_LO, LRA_GOOD_LO, LRA_GOOD_HI, LRA_FAIL_HI)
    macro_score = (
        dr_score * DYN_W_DR
        + plr_score * DYN_W_PLR
        + crest_score * DYN_W_CREST
        + lra_score * DYN_W_LRA
    )

    # PUNCH definition (temporal): the discriminative half. Gentle + floored so an
    # intentionally smooth/melodic good mix (low punch) is nudged, not tanked.
    loud_punch, peak_crest = _loud_section_punch(transient, structure)
    if loud_punch is not None:
        punch_score = PUNCH_FLOOR + (100.0 - PUNCH_FLOOR) * (
            _ramp_up(loud_punch, PUNCH_LO, PUNCH_HI) / 100.0
        )
        pcrest_score = PCREST_FLOOR + (100.0 - PCREST_FLOOR) * (
            _ramp_up(peak_crest, PCREST_LO, PCREST_HI) / 100.0
        )
        score = round(
            macro_score * DYN_W_MACRO
            + punch_score * DYN_W_PUNCH
            + pcrest_score * DYN_W_PCREST,
            1,
        )
    else:
        # No transient read available (older cache / fast path without it):
        # fall back to macro-only so the score is still defined.
        punch_score = pcrest_score = None
        score = round(macro_score, 1)

    inputs = [
        _inp("Dynamic range (DR)", f"{dr:.1f}"),
        _inp("Peak-to-loudness ratio", f"{plr:.1f} dB"),
        _inp("Crest factor", f"{crest:.1f} dB"),
        _inp("Loudness range (LRA)", f"{lra:.1f} LU"),
    ]
    if loud_punch is not None:
        inputs.append(_inp("Punch in loud sections", f"{loud_punch:.2f}"))
        inputs.append(_inp("Peak transient crest (loud)", f"{peak_crest:.1f} dB"))
    detail = (
        "Macro-dynamics is a floor (DR/PLR/crest/LRA across a wide good band — a "
        "tight club master and a wide storytelling one both pass; only a crushed "
        "mix fades). The discriminative half is PUNCH: how hard the track hits in "
        "its LOUDEST (groove/drop) sections, judged temporally so a quiet "
        "intro/breakdown isn't counted against it."
    )

    recs: list[_Rec] = []
    if dr < DR_GOOD:
        recs.append(
            (
                dr_score,
                "Back the limiter off a hair — it's flattening the punch out of your "
                f"kicks and snares (dynamic range is {dr:.1f}; aim for >= {DR_GOOD:.0f}).",
            )
        )
    if crest < CREST_GOOD_DB:
        recs.append(
            (
                crest_score,
                "Try lighter bus compression or a slower attack so transients keep "
                f"their snap (crest factor is {crest:.1f} dB; aim for >= "
                f"{CREST_GOOD_DB:.0f} dB).",
            )
        )
    if plr < PLR_GOOD_DB:
        recs.append(
            (
                plr_score,
                "Leave a little more peak headroom going into the limiter so the hits "
                f"still cut through (peak-to-loudness is {plr:.1f} dB; aim for >= "
                f"{PLR_GOOD_DB:.0f} dB).",
            )
        )
    if lra < LRA_GOOD_LO:
        recs.append(
            (
                lra_score,
                "Build more light-and-shade into the arrangement — pull elements or "
                "level back in the breakdowns so the drops feel like they hit harder "
                f"(loudness range is {lra:.1f} LU; aim for >= {LRA_GOOD_LO:.0f} LU).",
            )
        )
    elif lra > LRA_GOOD_HI:
        recs.append(
            (
                lra_score,
                "Ride the section levels closer together so it feels cohesive "
                f"front-to-back (loudness range is {lra:.1f} LU; quite wide — aim for "
                f"<= {LRA_GOOD_HI:.0f} LU).",
            )
        )
    # Punch only nags when the LOUD sections genuinely lack snap (so a track with
    # a soft intro but a punchy drop is never flagged).
    if punch_score is not None and punch_score < 65.0 and loud_punch is not None:
        recs.append(
            (
                punch_score,
                "The drums could hit harder in the main sections — tighten transient "
                "shaping / parallel-compress the kick & snare so the groove punches "
                f"(loud-section punch reads {loud_punch:.2f}).",
            )
        )

    return (
        QualitySubscore(
            id="dynamics",
            label="Dynamics & punch",
            score=score,
            weight=WEIGHT_DYNAMICS,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _clarity_margin(clap_descriptors: list | None) -> float | None:
    """Pull the CLAP clean-vs-muddy margin (>0 = clean) from the deep embeddings.

    Returns ``None`` on the fast path (no embeddings), so clarity is neutral.
    """
    if not clap_descriptors:
        return None
    for d in clap_descriptors:
        if isinstance(d, dict) and d.get("id") == "clarity":
            v = d.get("score")
            return float(v) if isinstance(v, (int, float)) else None
    return None


def _score_tonal(
    spectral: SpectralReport,
    target_is_trustworthy: bool = False,
    stem_report: dict | None = None,
    clap_descriptors: list | None = None,
    section_mud: float | None = None,
) -> tuple[QualitySubscore, list[_Rec]]:
    """Tonal-balance sub-score.

    ``stem_report`` is the optional deep-pass per-stem report (``None`` on the
    fast path). When present it does not change *what* is measured — it only
    sharpens the low-mid mud penalty using the precise stem localization and
    adds stem-specific, human-friendly recommendations.

    ``section_mud`` is the TEMPORAL low-mid mud read: the mean per-section mud
    ratio of the track's LOUD body sections (see :func:`_loud_section_mud`). It
    is surfaced as an INFORMATIONAL input + detail (and powers the over-time
    heatmap) but does NOT drive the grade — corpus data showed it over-penalizes
    legitimately bass-dense good tracks without separating the anchors (see the
    decision note on ``grade_mud`` below). The grade uses the whole-track ratio.
    With both ``stem_report`` and ``section_mud`` left ``None`` this function is
    byte-for-byte identical to the original fast path.
    """
    dev = spectral.targetDeviationDb
    tilt = spectral.tiltDbPerOct
    rumble = spectral.subRumbleDb

    # Low-mid mud ratio (250-500 Hz share vs 500-2000 Hz core-mid share) and the
    # 2-4 kHz high-mid "harshness" share.
    by_id = {b.id: b for b in spectral.bands}
    low_mid_share = by_id["low_mid"].share if "low_mid" in by_id else 0.0
    mid_share = by_id["mid"].share if "mid" in by_id else 0.0
    high_mid_share = by_id["high_mid"].share if "high_mid" in by_id else 0.0
    mud_ratio = low_mid_share / mid_share if mid_share > 1e-9 else 0.0
    # Harshness ratio: 2-4 kHz high-mid energy vs the 500-2000 Hz core mid (the
    # mirror of the mud ratio). > ~1 means the 2-4 kHz octave rivals/exceeds the
    # core mids = a forward, ear-fatiguing pile-up. Robust to a broadly-bright
    # master (its 2-4 kHz sits under its big core), unlike the raw share.
    harsh_ratio = high_mid_share / mid_share if mid_share > 1e-9 else 0.0

    # DECISION (see _calibration_log.md, v9 temporal pass): the loud-body
    # per-section mud is surfaced as an INFORMATIONAL signal (it powers the
    # tonal-over-time heatmap), NOT a grade lever. A full-corpus sweep showed
    # loud bodies are uniformly bass-denser than the whole track, so grading on
    # loud-body mud with the whole-track-calibrated band sinks legitimately
    # good, bass-heavy club tracks (6 good-corpus tracks fell to B/B-, tonal
    # crushed to 53-71) while giving ZERO anchor separation — the three anchors
    # have CLEAN loud bodies (0.54x / 0.94x / 1.56x). Recalibrating the band up
    # far enough to protect the good corpus (GOOD ~2.2x) makes the signal inert.
    # So the grade stays on the robust, calibrated whole-track ratio; the
    # loud-body read is shown below for the human and in the heatmap.
    grade_mud = mud_ratio

    # Pick strict (user chose a real target) vs lenient guide-curve thresholds.
    if target_is_trustworthy:
        tilt_lo, tilt_hi = TILT_GOOD_LO, TILT_GOOD_HI
        tilt_fail_lo, tilt_fail_hi = TILT_FAIL_LO, TILT_FAIL_HI
        w_dev, w_tilt, w_rumble, w_mud, w_harsh, w_clarity = (
            TON_W_DEV,
            TON_W_TILT,
            TON_W_RUMBLE,
            TON_W_MUD,
            TON_W_HARSH,
            TON_W_CLARITY,
        )
        target_word = "your chosen reference"
    else:
        tilt_lo, tilt_hi = TILT_GUIDE_GOOD_LO, TILT_GUIDE_GOOD_HI
        tilt_fail_lo, tilt_fail_hi = TILT_GUIDE_FAIL_LO, TILT_GUIDE_FAIL_HI
        w_dev, w_tilt, w_rumble, w_mud, w_harsh, w_clarity = (
            TON_GUIDE_W_DEV,
            TON_GUIDE_W_TILT,
            TON_GUIDE_W_RUMBLE,
            TON_GUIDE_W_MUD,
            TON_GUIDE_W_HARSH,
            TON_GUIDE_W_CLARITY,
        )
        target_word = "a generic reference curve"

    dev_score = _ramp_down(dev, DEV_GOOD_DB, DEV_FAIL_DB)
    tilt_score = _plateau(tilt, tilt_fail_lo, tilt_lo, tilt_hi, tilt_fail_hi)
    rumble_score = _ramp_down(rumble, RUMBLE_GOOD_DB, RUMBLE_FAIL_DB)
    # Mud as a plateau: full marks across [MUD_HOLLOW_LO, MUD_GOOD_RATIO]; the
    # hard muddy ramp above MUD_GOOD_RATIO (unchanged); a gentle, capped hollow
    # penalty below MUD_HOLLOW_LO so a deeply scooped low-mid reads "thin" rather
    # than scoring a perfect 100.
    if grade_mud >= MUD_HOLLOW_LO:
        mud_score = _ramp_down(grade_mud, MUD_GOOD_RATIO, MUD_FAIL_RATIO)
    else:
        hollow = (MUD_HOLLOW_LO - grade_mud) / (MUD_HOLLOW_LO - MUD_HOLLOW_FLOOR)
        hollow = max(0.0, min(1.0, hollow))
        mud_score = _clamp(100.0 - MUD_HOLLOW_MAX_PENALTY * hollow)
    harsh_score = _ramp_down(harsh_ratio, HARSH_GOOD_RATIO, HARSH_FAIL_RATIO)

    # Learned CLARITY (deep pass only): a confidently-muddy CLAP read docks tonal.
    # Neutral (full marks) when no embedding is available (fast path), and the
    # weight is then redistributed across the remaining components so the fast
    # tonal score stays on the same 0..100 scale.
    clarity_margin = _clarity_margin(clap_descriptors)
    if clarity_margin is None:
        clarity_score = 100.0
        if w_clarity < 1.0:
            scale = 1.0 / (1.0 - w_clarity)
            w_dev, w_tilt, w_rumble, w_mud, w_harsh = (
                w_dev * scale,
                w_tilt * scale,
                w_rumble * scale,
                w_mud * scale,
                w_harsh * scale,
            )
            w_clarity = 0.0
    else:
        clarity_score = CLARITY_FLOOR + (100.0 - CLARITY_FLOOR) * (
            _ramp_up(clarity_margin, CLARITY_MUDDY, CLARITY_CLEAN) / 100.0
        )

    # Deep-pass refinement: sharpen the full-mix mud penalty using the precise
    # per-stem low-mid localization, when separated stems are available. Only an
    # EXISTING penalty (100 - mud_score) is scaled, so a clean mix stays at full
    # marks and the fast-path score is untouched when ``stem_report`` is None.
    stem_mud = (stem_report or {}).get("mud") or {}
    stem_mud_stem = stem_mud.get("stem")
    # User-facing display label for the offending stem (the raw key drives the
    # logic; the display name, e.g. "Lead / Melody", is used in the prose).
    stem_mud_disp = stem_display(stem_mud_stem) if stem_mud_stem else None
    stem_mud_pct = float(stem_mud.get("lowMidContribPct", 0.0) or 0.0)
    # Only sharpen on the MUDDY side: a single stem hogging the low-mids is a real,
    # pin-pointable BUILDUP. A hollow/scooped low-mid (mud_ratio below the good
    # band) is a full-mix tonal trait, not a stem buildup, so the gentle hollow
    # penalty above is never amplified by stem localization.
    if stem_report and stem_mud_stem and grade_mud > MUD_GOOD_RATIO and mud_score < 100.0:
        concentration = max(STEM_MUD_EVEN_SHARE, min(1.0, stem_mud_pct / 100.0))
        frac = (concentration - STEM_MUD_EVEN_SHARE) / (1.0 - STEM_MUD_EVEN_SHARE)
        sharpen = STEM_MUD_SHARPEN_LO + frac * (STEM_MUD_SHARPEN_HI - STEM_MUD_SHARPEN_LO)
        mud_score = _clamp(100.0 - (100.0 - mud_score) * sharpen)

    score = round(
        dev_score * w_dev
        + tilt_score * w_tilt
        + rumble_score * w_rumble
        + mud_score * w_mud
        + harsh_score * w_harsh
        + clarity_score * w_clarity,
        1,
    )

    inputs = [
        _inp(f"Deviation from {target_word}", f"{dev:.1f} dB RMS"),
        _inp("Spectral tilt", f"{tilt:.2f} dB/oct"),
        _inp("Sub-30 Hz rumble", f"{rumble:.1f} dB vs bass"),
        _inp("Low-mid mud (250-500 Hz vs mids)", f"{mud_ratio:.2f}x"),
        _inp(
            "High-mid harshness (2-4 kHz vs mids)",
            f"{harsh_ratio:.2f}x ({high_mid_share*100:.1f}% of energy)",
        ),
    ]
    # Surface the temporal (loud-body) mud read alongside the whole-track ratio
    # the grade uses, so the difference (a localized muddy drop) is auditable.
    # Informational only — see the decision note on ``grade_mud``.
    if section_mud is not None and section_mud > 0:
        inputs.append(_inp("Low-mid mud (loud body, informational)", f"{section_mud:.2f}x"))
    if clarity_margin is not None:
        _lean = "clean" if clarity_margin >= 0 else "muddy"
        inputs.append(_inp("Clarity (CLAP clean↔muddy)", f"{clarity_margin:+.2f} ({_lean})"))
    # Surface the precise stem attribution (deep pass only) as an auditable input.
    if stem_report and stem_mud_stem:
        inputs.append(
            _inp(
                "Low-mid source (stems)",
                f"{stem_mud_disp} owns {stem_mud_pct:.0f}% of 250-500 Hz",
            )
        )
    if target_is_trustworthy:
        detail = (
            "Rewards a spectrum close to your chosen reference/corpus target "
            f"(deviation < {DEV_GOOD_DB:.0f} dB) with a controlled tilt "
            f"({tilt_lo:.1f}..{tilt_hi:.1f} dB/oct), clean low-mid/mid separation "
            "(no 250-500 Hz mud) and no forward 2-4 kHz harshness. Penalizes "
            "drifting from the target you picked and inaudible sub-30 Hz rumble."
        )
    else:
        detail = (
            "No reference chosen, so this checks the genre-independent mix flaws — "
            "250-500 Hz mud and 2-4 kHz harshness — plus tilt sanity and sub rumble "
            f"against a generic guide curve ({tilt_lo:.1f}..{tilt_hi:.1f} dB/oct). "
            "Deviation is weighted lightly because a deliberate warm/dark or bright "
            "balance is a valid choice. Load a reference you trust for a real "
            "tonal comparison."
        )
    if section_mud is not None and section_mud > 0:
        _gap = "" if section_mud <= mud_ratio + 0.4 else (
            " — the loud body is notably muddier than the track average, "
            "i.e. it muds up in the drops (see the tonal-over-time map)"
        )
        detail += (
            f" For reference, the LOUD body sections read {section_mud:.2f}x "
            f"low-mid/mid vs the {mud_ratio:.2f}x whole-track ratio the grade "
            f"uses{_gap}."
        )
    if stem_report and stem_mud_stem:
        detail += (
            f" Deep pass: the 250-500 Hz low-mids are concentrated in the "
            f"{stem_mud_disp} stem ({stem_mud_pct:.0f}% of the mix's low-mids), so "
            "the mud penalty is sharpened toward that specific source."
        )

    recs: list[_Rec] = []
    # Only nag about deviation when a real target was chosen, or it's extreme.
    if dev >= (DEV_GOOD_DB if target_is_trustworthy else DEV_FAIL_DB):
        if target_is_trustworthy:
            recs.append(
                (
                    dev_score,
                    "Your tonal balance is drifting from the reference you picked — "
                    "A/B against it and EQ toward it "
                    f"(spectrum is {dev:.1f} dB RMS off; aim for < {DEV_GOOD_DB:.0f} dB).",
                )
            )
        else:
            recs.append(
                (
                    dev_score,
                    "The overall tonal shape is quite far from a generic ideal — but "
                    "that may be intentional. Load a reference track you love to see "
                    f"whether it's actually off (currently {dev:.1f} dB RMS from the "
                    "generic guide).",
                )
            )
    if tilt > tilt_hi:
        recs.append(
            (
                tilt_score,
                "It's leaning bright/harsh — try a gentle high-shelf cut, or dynamic "
                "EQ around 2-6 kHz to tame it only when it spikes "
                f"(tilt is {tilt:.2f} dB/oct; a smooth master usually sits "
                f"{tilt_lo:.1f}..{tilt_hi:.1f} dB/oct).",
            )
        )
    elif tilt < tilt_lo:
        recs.append(
            (
                tilt_score,
                "It reads dark and closed-in — try a gentle high shelf above ~8 kHz "
                "for air, and a little 2-5 kHz presence so the mix reads clearer "
                f"(tilt is {tilt:.2f} dB/oct; aim for {tilt_lo:.1f}.."
                f"{tilt_hi:.1f} dB/oct). Carving some 200-400 Hz often clears "
                "mud faster than boosting the top.",
            )
        )
    if rumble > RUMBLE_GOOD_DB:
        recs.append(
            (
                rumble_score,
                "High-pass the master around 25-30 Hz — there's inaudible sub rumble "
                "eating headroom you could use for the audible low end "
                f"(sub-30 Hz is {rumble:.1f} dB vs bass; aim for <= "
                f"{RUMBLE_GOOD_DB:.0f} dB).",
            )
        )
    # Only flag mud once it's clearly past the clean band (mid-ramp), so a warm
    # but controlled low end isn't nagged.
    if mud_score < 50.0:
        if stem_report and stem_mud_stem:
            # Deep pass: name the offending stem so the cut is surgical, not
            # a guess across the whole mix.
            recs.append(
                (
                    mud_score,
                    f"It's reading boxy/muddy and the deep pass pins it down: the "
                    f"250-500 Hz buildup is mostly in the {stem_mud_disp} stem "
                    f"({stem_mud_pct:.0f}% of the mix's low-mids). Carve a few dB "
                    f"around 250-450 Hz on the {stem_mud_disp} specifically (a wide "
                    "dip there) rather than EQ'ing the whole mix, so the rest stays "
                    f"open (low-mid/mid ratio is {grade_mud:.2f}x; aim for <= "
                    f"{MUD_GOOD_RATIO:.1f}x).",
                )
            )
        else:
            recs.append(
                (
                    mud_score,
                    "It's reading boxy/muddy — the 250-500 Hz low-mids are rivaling "
                    "the core mids. Carve a few dB around 250-450 Hz (a wide cut on "
                    "pads, bass and reverb tails) so the mix opens up "
                    f"(low-mid/mid ratio is {grade_mud:.2f}x; aim for <= "
                    f"{MUD_GOOD_RATIO:.1f}x).",
                )
            )
    if harsh_score < 50.0:
        recs.append(
            (
                harsh_score,
                "The 2-4 kHz high-mids are forward enough to fatigue the ear — they're "
                "rivaling the core mids. Try a gentle dip or dynamic EQ around "
                "2-4 kHz so it stops sounding harsh "
                f"(2-4 kHz is {harsh_ratio:.2f}x the 500-2000 Hz core mids and "
                f"{high_mid_share*100:.1f}% of the energy; a smooth master keeps the "
                f"2-4 kHz well under the core mids, ratio <= {HARSH_GOOD_RATIO:.2f}).",
            )
        )
    # Learned-clarity nag (deep pass only): the mix reads muddy/cluttered to the
    # CLAP perceptual model even if the band ratios look borderline — usually
    # masking/clutter between elements rather than a single EQ move.
    if clarity_margin is not None and clarity_score < 55.0:
        recs.append(
            (
                clarity_score,
                "It reads muddy / cluttered overall (learned clean-vs-muddy "
                "perception) — clear space between elements: tighten low-mid "
                "build-up, carve masking overlaps and lean on mono low end so the "
                "mix reads cleaner front-to-back.",
            )
        )
    # Deep pass: when the tonal balance is genuinely off (not already "good"),
    # surface the single worst stem masking collision so the user knows which
    # elements to separate. Gated on the subscore so a clean mix isn't nagged.
    if stem_report and score < VERDICT_GOOD_AT:
        masking = stem_report.get("masking") or []
        if masking and masking[0].get("note"):
            # Severity just below the "warn" edge so it sorts after hard failures.
            recs.append((VERDICT_WARN_AT, str(masking[0]["note"])))

    return (
        QualitySubscore(
            id="tonal",
            label="Tonal balance",
            score=score,
            weight=WEIGHT_TONAL,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _score_low_end(
    spectral: SpectralReport, stereo: StereoReport
) -> tuple[QualitySubscore, list[_Rec]]:
    bass_corr = stereo.bassCorrelation
    bass_safe = stereo.bassMonoSafe
    rumble = spectral.subRumbleDb

    corr_score = _ramp_up(bass_corr, BASS_CORR_FAIL, BASS_CORR_GOOD)
    safe_score = 100.0 if bass_safe else 0.0
    rumble_score = _ramp_down(rumble, RUMBLE_GOOD_DB, RUMBLE_FAIL_DB)

    score = round(
        corr_score * LOW_W_BASS_CORR + safe_score * LOW_W_BASS_SAFE + rumble_score * LOW_W_RUMBLE,
        1,
    )

    inputs = [
        _inp("Bass correlation", f"{bass_corr:+.2f}"),
        _inp("Bass mono-safe", "yes" if bass_safe else "no"),
        _inp("Sub-30 Hz rumble", f"{rumble:.1f} dB vs bass"),
    ]
    detail = (
        "Rewards a near-mono, in-phase low end (bass correlation toward +1) that "
        "survives mono club rigs, and a clean sub region. Penalizes out-of-phase "
        "bass and inaudible sub-30 Hz rumble that wastes headroom."
    )

    recs: list[_Rec] = []
    if not bass_safe or bass_corr < BASS_CORR_GOOD:
        recs.append(
            (
                corr_score,
                "Collapse everything below ~120 Hz to mono (a utility/mono-maker on "
                "the low band) so the bass doesn't thin out or cancel on a mono club "
                f"rig (bass correlation is {bass_corr:+.2f}).",
            )
        )
    if rumble > RUMBLE_GOOD_DB:
        recs.append(
            (
                rumble_score,
                "Pop a high-pass around 25-30 Hz to tighten the sub — that inaudible "
                "rumble is just stealing headroom from the bass you can actually hear "
                f"(sub-30 Hz is {rumble:.1f} dB vs bass; aim for <= "
                f"{RUMBLE_GOOD_DB:.0f} dB).",
            )
        )

    return (
        QualitySubscore(
            id="low_end",
            label="Low-end control",
            score=score,
            weight=WEIGHT_LOW_END,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _score_stereo(stereo: StereoReport) -> tuple[QualitySubscore, list[_Rec]]:
    corr = stereo.correlation
    width = stereo.widthIndex
    bass_corr = stereo.bassCorrelation
    max_dc = max((abs(x) for x in stereo.dcOffset), default=0.0)

    corr_score = _ramp_up(corr, CORR_FAIL, CORR_GOOD)
    width_score = _plateau(width, WIDTH_FAIL_LO, WIDTH_GOOD_LO, WIDTH_GOOD_HI, WIDTH_FAIL_HI)
    # Low-band phase: a flipped / out-of-phase low end is a stereo defect even
    # when the broadband correlation stays positive (mids/highs mask it).
    bass_corr_score = _ramp_up(bass_corr, STEREO_BASS_FAIL, STEREO_BASS_GOOD)
    dc_score = _ramp_down(max_dc, DC_GOOD, DC_FAIL)

    score = round(
        corr_score * ST_W_CORR
        + width_score * ST_W_WIDTH
        + bass_corr_score * ST_W_BASS_CORR
        + dc_score * ST_W_DC,
        1,
    )

    inputs = [
        _inp("Phase correlation", f"{corr:+.2f}"),
        _inp("Stereo width", f"{width:.2f}"),
        _inp("Bass phase correlation", f"{bass_corr:+.2f}"),
        _inp("Max DC offset", f"{max_dc:.5f}"),
    ]
    detail = (
        f"Rewards positive phase correlation (>= {CORR_GOOD:.1f}) and a moderate stereo width "
        f"({WIDTH_GOOD_LO:.1f}..{WIDTH_GOOD_HI:.1f}). Penalizes negative "
        "correlation (mono cancellation), an out-of-phase LOW end (bass that "
        "cancels on a mono club rig even when the overall correlation looks fine), "
        "extreme width (hollow in mono) and measurable DC offset."
    )

    recs: list[_Rec] = []
    # An out-of-phase low end can hide behind a positive broadband correlation, so
    # flag it from the stereo side too (low_end already scores it separately).
    if bass_corr < STEREO_BASS_GOOD:
        recs.append(
            (
                bass_corr_score,
                "Your low end is going out of phase between the channels — it'll "
                "thin out or cancel on a mono club rig even though the overall "
                "correlation looks okay. Mono everything below ~120 Hz (a "
                f"mono-maker / mid-side utility on the low band) (bass correlation "
                f"is {bass_corr:+.2f}; aim for >= {STEREO_BASS_GOOD:.1f}).",
            )
        )
    if corr < CORR_GOOD:
        recs.append(
            (
                corr_score,
                "Check your phase — overly wide reverbs or stereo wideners can flip "
                "polarity and cancel in mono; try narrowing the widest elements or "
                f"using mid/side EQ (correlation is {corr:+.2f}; aim for >= "
                f"{CORR_GOOD:.1f}).",
            )
        )
    if width > WIDTH_GOOD_HI:
        recs.append(
            (
                width_score,
                "Rein the stereo image in a touch — when it's this wide it can feel "
                "hollow in the middle and collapse on mono systems "
                f"(width index is {width:.2f}; sweet spot {WIDTH_GOOD_LO:.1f}.."
                f"{WIDTH_GOOD_HI:.1f}).",
            )
        )
    elif width < WIDTH_GOOD_LO:
        recs.append(
            (
                width_score,
                "Open the image up — widen pads, hats and FX (stereo reverb, light "
                "M/S or haas) while keeping kick and bass mono and centered "
                f"(width index is {width:.2f}; aim for {WIDTH_GOOD_LO:.1f}.."
                f"{WIDTH_GOOD_HI:.1f}).",
            )
        )
    if max_dc >= DC_FAIL:
        recs.append(
            (
                dc_score,
                "Add a DC-removal / sub high-pass on the master — there's a DC offset "
                f"shifting the waveform off-center and wasting headroom (max DC is "
                f"{max_dc:.5f}).",
            )
        )

    return (
        QualitySubscore(
            id="stereo",
            label="Stereo & phase",
            score=score,
            weight=WEIGHT_STEREO,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _score_cleanliness(
    loudness: LoudnessReport, spectral: SpectralReport, stereo: StereoReport
) -> tuple[QualitySubscore, list[_Rec]]:
    clip_samples = loudness.clippingSampleCount
    clip_regions = loudness.clippingRegions
    tp = loudness.truePeakDbtp
    max_dc = max((abs(x) for x in stereo.dcOffset), default=0.0)
    rumble = spectral.subRumbleDb

    # Clipping is penalized hard: a single clipped sample already drops the score.
    clip_score = _ramp_down(float(clip_samples), 0.0, float(CLIP_SAMPLES_FAIL))
    # True-peak OVERS (> 0 dBTP) are scored here as a safety/cleanliness flaw.
    tp_over_score = _tp_over_score(tp)
    dc_score = _ramp_down(max_dc, DC_GOOD, DC_FAIL)
    rumble_score = _ramp_down(rumble, RUMBLE_GOOD_DB, RUMBLE_FAIL_DB)

    score = round(
        clip_score * CLN_W_CLIP
        + tp_over_score * CLN_W_TP_OVER
        + dc_score * CLN_W_DC
        + rumble_score * CLN_W_RUMBLE,
        1,
    )

    inputs = [
        _inp("Clipped samples", f"{clip_samples}"),
        _inp("Clipped regions", f"{clip_regions}"),
        _inp("True peak", f"{tp:.2f} dBTP"),
        _inp("Max DC offset", f"{max_dc:.5f}"),
    ]
    detail = (
        "Scores DC offset and inaudible sub-30 Hz rumble — genuine, "
        "archetype-independent flaws. Digital clipping and true-peak overs are "
        "surfaced here as informational inputs + recommendations but are NOT "
        "graded down: the loud masters this tool is calibrated to routinely clip "
        "and sit over 0 dBTP, so they are flagged (a real mastering hazard) "
        "without dragging the quality score."
    )

    recs: list[_Rec] = []
    if tp > TP_OVER_OK_DBTP:
        recs.append(
            (
                tp_over_score,
                "Bring the true-peak ceiling back under 0 dBTP (about -1 dBTP is "
                "safe) — it's currently going over and clipping the converter / "
                f"codec on the loudest peaks (true peak is {tp:.2f} dBTP).",
            )
        )
    if clip_samples > 0:
        recs.append(
            (
                clip_score,
                "Pull the gain down before your limiter (or use a proper clipper) so "
                "it stops squaring off the peaks — this is audible, irreversible "
                f"distortion ({clip_samples} clipped samples across {clip_regions} "
                "region(s)).",
            )
        )
    if max_dc >= DC_FAIL:
        recs.append(
            (
                dc_score,
                "Add a DC-removal / sub high-pass on the master to recenter the "
                f"waveform and reclaim headroom (max DC is {max_dc:.5f}).",
            )
        )
    if rumble > RUMBLE_GOOD_DB:
        recs.append(
            (
                rumble_score,
                "High-pass around 25-30 Hz — there's inaudible sub rumble taking up "
                f"headroom (sub-30 Hz is {rumble:.1f} dB vs bass).",
            )
        )

    return (
        QualitySubscore(
            id="cleanliness",
            label="Cleanliness",
            score=score,
            weight=WEIGHT_CLEANLINESS,
            inputs=inputs,
            detail=detail,
        ),
        recs,
    )


def _mildness(value: float, clean_edge: float, flawed_edge: float) -> float:
    """Bounded [0,1] "mildness" of one axis: 0 at the clean edge, 1 at the flawed.

    Handles either ramp direction (clean may be the high or the low edge).
    """
    if flawed_edge == clean_edge:
        return 0.0
    frac = (value - clean_edge) / (flawed_edge - clean_edge)
    if frac <= 0.0:
        return 0.0
    if frac >= 1.0:
        return 1.0
    return frac


def _multi_axis_penalty(
    spectral: SpectralReport,
    stereo: StereoReport,
    loud_punch: float | None,
) -> tuple[float, list[tuple[str, float]]]:
    """Transparent, bounded penalty for CO-OCCURRING mild flaws across axes.

    Returns ``(penalty, contributors)`` where ``penalty`` is the (capped) number
    of points to deduct from the composite and ``contributors`` is the list of
    ``(axis_label, mildness)`` pairs that drove it, sorted worst-first, so the
    "why" is fully auditable. The penalty is zero unless the summed mildness
    across the classifier-weighted axes clears :data:`CMP_KNEE` (which sits above
    the good corpus's own multi-axis load), so a single mild flaw is nearly
    harmless and only several simultaneous mild flaws compound.
    """
    by_id = {b.id: b.share for b in getattr(spectral, "bands", [])}
    mid_share = by_id.get("mid", 0.0)
    low_mid_share = by_id.get("low_mid", 0.0)
    high_mid_share = by_id.get("high_mid", 0.0)
    mud_ratio = low_mid_share / mid_share if mid_share > 1e-9 else 0.0
    harsh_ratio = high_mid_share / mid_share if mid_share > 1e-9 else 0.0
    tilt = float(getattr(spectral, "tiltDbPerOct", CMP_TILT_CLEAN) or CMP_TILT_CLEAN)
    rumble = float(getattr(spectral, "subRumbleDb", CMP_RUMBLE_CLEAN))
    bass_corr = float(getattr(stereo, "bassCorrelation", 1.0))
    width = float(getattr(stereo, "widthIndex", 0.5))

    raw_axes: list[tuple[str, float]] = [
        ("out-of-phase low end", _mildness(bass_corr, CMP_BASS_CLEAN, CMP_BASS_FLAWED)),
        ("dark tonal tilt", _mildness(tilt, CMP_TILT_CLEAN, CMP_TILT_FLAWED)),
        ("forward 2-4 kHz (harsh)", _mildness(harsh_ratio, CMP_HARSH_CLEAN, CMP_HARSH_FLAWED)),
        ("low-mid mud", _mildness(mud_ratio, CMP_MUD_CLEAN, CMP_MUD_FLAWED)),
        ("narrow stereo image", _mildness(width, CMP_WIDTH_CLEAN, CMP_WIDTH_FLAWED)),
        ("sub-20 Hz rumble", _mildness(rumble, CMP_RUMBLE_CLEAN, CMP_RUMBLE_FLAWED)),
    ]
    if loud_punch is not None:
        raw_axes.append(
            (
                "soft transients (low punch)",
                _mildness(loud_punch, CMP_PUNCH_CLEAN, CMP_PUNCH_FLAWED),
            )
        )
    # Cap each axis so BREADTH (several axes mildly off) compounds, not DEPTH (one
    # deep stylistic deviation) — see CMP_AXIS_CAP.
    axes = [(label, min(m, CMP_AXIS_CAP)) for label, m in raw_axes]

    total = sum(m for _label, m in axes)
    excess = max(0.0, total - CMP_KNEE)
    penalty = round(min(CMP_MAX, excess * CMP_SLOPE), 1)
    contributors = sorted(
        [(label, m) for label, m in axes if m >= CMP_FLAW_MIN],
        key=lambda x: x[1],
        reverse=True,
    )
    return penalty, contributors


def analyze_quality(
    loudness: LoudnessReport,
    spectral: SpectralReport,
    stereo: StereoReport,
    musical: MusicalReport,
    structure: StructureReport,
    *,
    target_is_trustworthy: bool = False,
    stem_report: dict | None = None,
    transient=None,
    clap_descriptors: list | None = None,
    clap_genre: str | None = None,
    is_reference: bool = False,
) -> QualityReport:
    """Build a transparent, auditable composite quality score.

    ``musical`` and ``structure`` are accepted for interface symmetry with the
    other analyzers and possible future use, but the current sub-scores are
    derived purely from the measured loudness, spectral and stereo metrics so
    that every point is traceable to an objective measurement.

    ``target_is_trustworthy`` is True when the tonal analysis compared against a
    user-chosen reference/corpus/genre target (deviation is then meaningful and
    scored strictly); when False we only compared to a generic guide curve, so
    tonal deviation is weighted lightly and the tilt tolerance is widened so a
    deliberate warm/dark or bright master isn't penalized for a stylistic choice.

    ``stem_report`` is the optional deep-pass per-stem report (the JSON produced
    by :func:`app.analysis.stem_analysis.analyze_stems`). When provided it
    sharpens the low-mid mud penalty with the precise stem localization and adds
    stem-specific recommendations; when ``None`` (the fast path) the score is
    byte-for-byte identical to today.

    ``is_reference`` marks a trusted gold-standard track: its output must be
    purely DESCRIPTIVE, never prescriptive. When set, every fix recommendation is
    replaced with a single neutral note and the per-subscore / overall verdicts
    are flattened to ``"info"`` so nothing reads as a grade, judgment, or "needs
    improvement". The numeric sub-scores and inputs (the measured description of
    how it sounds) are unchanged.
    """
    # Temporal low-mid mud read: judge mud in the LOUD body sections (where it
    # masks) rather than as a whole-track average. ``None`` on older caches /
    # degenerate structure -> _score_tonal falls back to the whole-track ratio.
    section_mud = _loud_section_mud(structure)

    # Each sub-score is (QualitySubscore, list[(severity, recommendation)]).
    built = [
        _score_headroom(loudness),
        _score_dynamics(loudness, transient, structure),
        _score_tonal(spectral, target_is_trustworthy, stem_report, clap_descriptors, section_mud),
        _score_low_end(spectral, stereo),
        _score_stereo(stereo),
        _score_cleanliness(loudness, spectral, stereo),
    ]
    subscores = [b[0] for b in built]

    composite = sum(s.score * s.weight for s in subscores)
    # Compound multi-axis flaw penalty: the discriminative signal lives in the
    # COMBINATION of mild flaws, not any single axis, so deduct (bounded) once
    # several axes are simultaneously mildly off. Reuses the same loud-section
    # punch read as dynamics so the two agree.
    loud_punch, _peak_crest = _loud_section_punch(transient, structure)
    compound_penalty, compound_flaws = _multi_axis_penalty(spectral, stereo, loud_punch)
    # A gold-standard reference is purely descriptive — never deduct from it.
    if is_reference:
        compound_penalty, compound_flaws = 0.0, []
    # Safety cap is now inert for clipping / true-peak overs / loudness (the good
    # masters here do all three); it only guards against pathologically destroyed
    # audio. So in practice the overall is the weighted composite.
    capped = min(composite, _safety_cap(loudness, structure.durationSec))
    overall = round(max(0.0, capped - compound_penalty), 1)
    grade = _grade(overall)

    # Recommendations: order by the sub-score they came from (lowest first), then
    # by the individual failing-input severity within that sub-score. For a
    # reference, ALL prescriptive recommendations are dropped in favour of a
    # single neutral note (the track is a gold standard, not a mix to fix).
    if is_reference:
        recommendations: list[str] = [REFERENCE_RECOMMENDATION]
    else:
        recommendations = []
        for _sub, recs in sorted(built, key=lambda b: b[0].score):
            for _severity, text in sorted(recs, key=lambda r: r[0]):
                recommendations.append(text)
        if compound_penalty > 0 and compound_flaws:
            flaw_phrases = ", ".join(f"{label} ({m*100:.0f}%)" for label, m in compound_flaws)
            recommendations.insert(
                0,
                "Several things are each a little off at once, and together they add "
                f"up — that combination cost {compound_penalty:.1f} points. No single "
                "one is bad on its own, but tightening a few would lift the mix: "
                f"{flaw_phrases}.",
            )

    assessments = _build_assessments(overall, grade, subscores, is_reference=is_reference)

    arch_id, arch_label, arch_conf, arch_why = _detect_archetype(
        loudness, spectral, structure, transient, clap_descriptors, clap_genre
    )

    return QualityReport(
        overallScore=overall,
        grade=grade,
        subscores=subscores,
        recommendations=recommendations,
        assessments=assessments,
        matchedArchetype=arch_label,
        matchedArchetypeId=arch_id,
        archetypeConfidence=arch_conf,
        archetypeRationale=arch_why,
        compoundFlawPenalty=round(compound_penalty, 1),
        compoundFlaws=[label for label, _m in compound_flaws],
    )


# ---------------------------------------------------------------------------
# Archetype detection (EXPLAINABILITY, descriptive — does NOT change the grade)
# ---------------------------------------------------------------------------
# The corpus is a CONTINUUM, not clean clusters, so this is a SOFT read: it names
# the good-archetype a track reads closest to and writes a short, data-grounded
# rationale ("reads like a strong storytelling/melodic mix: wide dynamics, warm
# tilt, an evolving arrangement with a genuine quiet breakdown"). It is purely for
# the explainable "why it reads good" surface; the numeric grade is unchanged.
_ARCHETYPE_LABELS = {
    "club": "Club / hard-hitting",
    "peak_techno": "Peak-time / driving techno",
    "melodic": "Melodic / storytelling",
    "lofi": "Lo-fi / hazy",
    "ambient": "Soft / ambient",
    "balanced": "Balanced electronic mix",
}


def _detect_archetype(
    loudness, spectral, structure, transient, clap_descriptors, clap_genre
):
    lufs = float(getattr(loudness, "integratedLufs", -12.0) or -12.0)
    lra = float(getattr(loudness, "loudnessRangeLu", 5.0) or 5.0)
    tilt = float(getattr(spectral, "tiltDbPerOct", -5.0) or -5.0)
    centroid = float(getattr(spectral, "spectralCentroidHz", 400.0) or 400.0)
    by_id = {b.id: b.share for b in getattr(spectral, "bands", [])}
    low_share = float(by_id.get("sub", 0.0)) + float(by_id.get("bass", 0.0))
    air_share = float(by_id.get("air", 0.0)) + float(by_id.get("presence", 0.0))

    sections = list(getattr(structure, "sections", None) or []) if structure else []
    n_sections = len(sections)
    labels = [getattr(s, "label", "") for s in sections]
    has_breakdown = any(lbl in ("breakdown", "intro", "build") for lbl in labels)
    if sections:
        energies = [float(getattr(s, "energyDb", -60.0)) for s in sections]
        energy_contrast = max(energies) - min(energies)
    else:
        energy_contrast = 0.0
    loud_punch, _pcrest = _loud_section_punch(transient, structure)

    # CLAP genre (deep) is the strongest single hint when present; collapse its
    # presets onto our archetypes.
    genre_hint = {
        "peak_techno": "peak_techno",
        "melodic": "melodic",
        "lofi": "lofi",
        "ambient": "ambient",
        "festival": "club",
        "dnb": "club",
        "bass_music": "club",
        "pop": "melodic",
    }.get((clap_genre or "").strip(), None)

    # Soft scores per archetype from DSP traits (each ~0..1), nudged by the hint.
    scores: dict[str, float] = {k: 0.0 for k in _ARCHETYPE_LABELS}
    loud = lufs >= -10.5
    punchy = (loud_punch or 0.0) >= 0.52
    deep_low = low_share >= 0.65
    dark = tilt <= -5.3 or air_share <= 0.012
    wide_dyn = lra >= 6.0 or energy_contrast >= 12.0
    evolving = n_sections >= 6 or has_breakdown

    scores["club"] = 0.4 * loud + 0.3 * punchy + 0.3 * deep_low
    scores["peak_techno"] = 0.35 * deep_low + 0.3 * dark + 0.2 * (not wide_dyn) + 0.15 * punchy
    scores["melodic"] = 0.45 * evolving + 0.3 * wide_dyn + 0.25 * (not dark)
    scores["lofi"] = 0.5 * dark + 0.3 * (centroid <= 450) + 0.2 * (air_share <= 0.01)
    scores["ambient"] = 0.5 * (lra >= 8.0) + 0.3 * (not punchy) + 0.2 * (low_share <= 0.45)
    scores["balanced"] = 0.35  # baseline so a featureless mix still resolves

    if genre_hint:
        scores[genre_hint] += 0.6

    best = max(scores, key=lambda k: scores[k])
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0)
    conf = round(min(1.0, 0.45 + margin), 2)

    # Rationale: a few concrete, true traits for the matched archetype.
    traits: list[str] = []
    if loud:
        traits.append(f"loud ({lufs:.1f} LUFS)")
    else:
        traits.append(f"unmastered-quiet level ({lufs:.1f} LUFS)")
    if wide_dyn:
        traits.append(f"wide dynamics (LRA {lra:.1f} LU)")
    if has_breakdown:
        traits.append("a genuine quiet breakdown/intro that recontextualizes the body")
    if evolving and n_sections >= 6:
        traits.append(f"an evolving arrangement ({n_sections} sections)")
    if deep_low:
        traits.append("a deep, dominant low end")
    if dark:
        traits.append(f"a warm/dark tilt ({tilt:.1f} dB/oct)")
    if punchy:
        traits.append("punchy, well-defined drum hits")
    elif (loud_punch or 0.0) > 0:
        traits.append("a smooth, un-punchy character (intentional)")
    why = (
        f"Reads like a strong {_ARCHETYPE_LABELS[best].lower()} mix: "
        + ", ".join(traits[:4])
        + "."
    )
    return best, _ARCHETYPE_LABELS[best], conf, why


def _cap_from_score(danger_free: float) -> float:
    """Map a 0..100 'danger-free' score onto the cap band [DANGER..CLEAN].

    ``danger_free`` is 100 when there is no danger and 0 at maximum danger; the
    returned ceiling rides from ``SAFETY_CAP_CLEAN`` (no cap) down to
    ``SAFETY_CAP_DANGER`` (the gross-clipping floor).
    """
    return SAFETY_CAP_DANGER + (SAFETY_CAP_CLEAN - SAFETY_CAP_DANGER) * (danger_free / 100.0)


def _clip_density_cap(clip_frac: float) -> float:
    """Graded clipping ceiling from the fraction of frames clipped (log density).

    No cap below ``CLIP_FRAC_SAFE`` (sparse, isolated inter-sample overs); a
    gentle log-density ramp between SAFE and GROSS; the hard danger floor only at
    ``CLIP_FRAC_GROSS`` and above. The log scale is what makes castaway's ~2e-5
    (just above SAFE) cost almost nothing while a mix clipping ~0.1%+ of frames is
    floored.
    """
    if clip_frac <= CLIP_FRAC_SAFE:
        return SAFETY_CAP_CLEAN
    if clip_frac >= CLIP_FRAC_GROSS:
        return SAFETY_CAP_DANGER
    import math

    t = (math.log10(clip_frac) - math.log10(CLIP_FRAC_SAFE)) / (
        math.log10(CLIP_FRAC_GROSS) - math.log10(CLIP_FRAC_SAFE)
    )
    return SAFETY_CAP_CLEAN - t * (SAFETY_CAP_CLEAN - SAFETY_CAP_DANGER)


def _safety_cap(loudness: LoudnessReport, duration_sec: float) -> float:
    """Overall-score ceiling — DELIBERATELY INERT for clipping / true-peak overs.

    RECALIBRATION: the user's good masters routinely clip and sit over 0 dBTP
    (median +0.4 dBTP, up to +7.5), and clipping was the single biggest source of
    the inverted ranking — it slammed 5 loud good masters to the F floor while the
    quiet, cleaner anchors floated up. Clipping / overs / loudness are therefore
    NOT treated as quality dangers for this corpus, so the cap no longer binds on
    them (they stay surfaced as informational Cleanliness inputs + recommendations
    so a genuine mastering hazard is still *flagged*, just not graded down).

    The only thing left here is a backstop against PATHOLOGICALLY destroyed audio
    (a file where the overwhelming majority of frames are clipped — i.e. not a
    master at all). That threshold sits far above anything in the good corpus
    (max ~3.3% of frames clipped), so no real music is ever capped.
    """
    frames = max(1.0, duration_sec * SAFETY_CAP_SR_REF)
    clip_frac = float(loudness.clippingSampleCount) / frames
    if clip_frac <= CLIP_FRAC_GROSS:
        return SAFETY_CAP_CLEAN
    # >50% of frames clipped -> destroyed audio; fade toward the danger floor.
    t = min(1.0, (clip_frac - CLIP_FRAC_GROSS) / (1.0 - CLIP_FRAC_GROSS))
    return SAFETY_CAP_CLEAN - t * (SAFETY_CAP_CLEAN - SAFETY_CAP_DANGER)


def _build_assessments(
    overall: float, grade: str, subscores: list[QualitySubscore], *, is_reference: bool = False
) -> list[Assessment]:
    out: list[Assessment] = []

    # For a reference the verdicts are neutralised to "info": a gold standard is
    # described, never graded good/warn/bad.
    def verdict_for(score: float) -> str:
        return "info" if is_reference else _verdict(score)

    # The headline assessment is explicitly an *inferred* composite: it combines
    # measured metrics via a documented weighting, it is not itself a measurement.
    out.append(
        Assessment(
            id="overall_quality",
            label="Overall quality",
            value=f"{overall:.1f} / 100 ({grade})",
            numeric=overall,
            unit="/100",
            reference="Transparent weighted composite of measured metrics",
            kind="inferred",
            confidence=0.6,
            verdict=verdict_for(overall),
            detail=(
                "Transparent weighted composite of six measured sub-scores "
                f"(headroom {WEIGHT_HEADROOM:.2f}, dynamics {WEIGHT_DYNAMICS:.2f}, "
                f"tonal {WEIGHT_TONAL:.2f}, low-end {WEIGHT_LOW_END:.2f}, "
                f"stereo {WEIGHT_STEREO:.2f}, cleanliness {WEIGHT_CLEANLINESS:.2f}). "
                "Each sub-score is a documented function of objective measurements; "
                "expand a sub-score to audit the exact inputs and thresholds used."
            ),
        )
    )

    # One assessment per sub-score so the breakdown is visible alongside the
    # other analyzers. These are 'inferred' because each is a threshold mapping
    # over measurements rather than a raw measurement itself.
    for sub in subscores:
        out.append(
            Assessment(
                id=f"quality_{sub.id}",
                label=sub.label,
                value=f"{sub.score:.0f} / 100",
                numeric=sub.score,
                unit="/100",
                reference=f"Weight {sub.weight:.2f}",
                kind="inferred",
                confidence=0.6,
                verdict=verdict_for(sub.score),
                detail=sub.detail,
            )
        )

    return out
