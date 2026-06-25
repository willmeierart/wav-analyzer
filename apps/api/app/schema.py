"""Pydantic models mirroring `packages/shared/src/index.ts`.

If you change a field here, change it there too. The frontend trusts this shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

MetricKind = Literal["measured", "inferred"]
Verdict = Literal["good", "warn", "bad", "info"]
SectionLabel = Literal[
    "intro",
    "build",
    # NOTE: "drop" is retained for back-compat with older cached reports, but the
    # analyzer no longer emits it as a *section* label — a drop is a TRANSITION
    # moment (see ``Transition``). Sustained full-energy bodies are "groove".
    "drop",
    "groove",
    "breakdown",
    "verse",
    "chorus",
    "bridge",
    "outro",
    "section",
]

# A transition is a short MOMENT at a section boundary, not a sustained span.
TransitionKind = Literal["drop", "build", "lift"]


class Assessment(BaseModel):
    id: str
    label: str
    value: str
    numeric: float | None = None
    unit: str | None = None
    reference: str | None = None
    kind: MetricKind
    confidence: float
    verdict: Verdict
    detail: str | None = None


class TimeSeries(BaseModel):
    times: list[float]
    values: list[float]


class SpectrumCurve(BaseModel):
    freqs: list[float]
    db: list[float]


class LoudnessReport(BaseModel):
    integratedLufs: float
    loudnessRangeLu: float
    momentaryMaxLufs: float
    shortTermMaxLufs: float
    truePeakDbtp: float
    samplePeakDbfs: float
    crestFactorDb: float
    plrDb: float
    psrDb: float
    dynamicRangeDr: float
    clippingSampleCount: int
    clippingRegions: int
    shortTermCurve: TimeSeries
    assessments: list[Assessment]


class FrequencyBandEnergy(BaseModel):
    id: str
    label: str
    lowHz: float
    highHz: float
    energyDb: float
    share: float


class SpectralReport(BaseModel):
    spectrum: SpectrumCurve
    targetCurve: SpectrumCurve
    bands: list[FrequencyBandEnergy]
    spectralCentroidHz: float
    spectralRolloffHz: float
    spectralFlatness: float
    tiltDbPerOct: float
    targetDeviationDb: float
    subRumbleDb: float
    tonalDescriptors: list[str]
    assessments: list[Assessment]


class BandWidth(BaseModel):
    band: str
    width: float
    correlation: float


class BandTimeSeries(BaseModel):
    """Per-band stereo width + correlation over time (optional/additive).

    Extends the whole-mix ``correlationCurve`` with a low/mid/high breakdown so
    the UI can show mono-safety per band over the arrangement (a bass-band
    correlation dip is a real mono-club hazard a whole-mix curve can hide).
    """

    band: str
    correlation: TimeSeries
    width: TimeSeries


class StereoReport(BaseModel):
    isMono: bool
    correlation: float
    widthIndex: float
    midEnergyDb: float
    sideEnergyDb: float
    bandWidth: list[BandWidth]
    correlationCurve: TimeSeries
    monoCompatible: bool
    bassCorrelation: float
    bassMonoSafe: bool
    dcOffset: list[float]
    # --- Per-band stereo over time (optional/additive) -----------------------
    # ``bandCorrelationCurves`` carries a low/mid/high width+correlation curve so
    # mono-safety can be tracked per band over the arrangement; ``lowCorrDipTimes``
    # lists the window-centre times (seconds) where the LOW band correlation dips
    # below the mono-safe fail threshold (a real low-end phase hazard). Both
    # default empty so older cached reports stay valid.
    bandCorrelationCurves: list[BandTimeSeries] = []
    lowCorrDipTimes: list[float] = []
    assessments: list[Assessment]


class SectionFeatures(BaseModel):
    lowDb: float
    highDb: float
    onsetDensity: float
    widthIndex: float
    harmonicRatio: float
    # Perceived drum "punch" in this section, 0..1 (optional/additive). Derived
    # from the onset-envelope crest + attack sharpness for this span.
    punch: float = 0.0
    # --- Per-section tonal/spectral fingerprint (optional/additive) -----------
    # Computed cheaply from a Welch PSD of this section's audio (no extra audio
    # pass — reuses the slice the section features already extract). They make
    # the tonal read TIME-AWARE: ``mudRatio`` is the 250-500 Hz low-mid share vs
    # the 500-2000 Hz core-mid share (the same ratio the whole-track tonal-mud
    # score uses), so the grader can judge mud in the LOUD body sections rather
    # than a misleading whole-track average. ``bandShares`` maps each spectral
    # band id to its fraction of this section's energy. All default to neutral so
    # older cached reports stay valid.
    mudRatio: float = 0.0
    centroidHz: float = 0.0
    tiltDbPerOct: float = 0.0
    bandShares: dict[str, float] = {}


class Section(BaseModel):
    index: int
    startSec: float
    endSec: float
    label: SectionLabel
    confidence: float
    energyDb: float
    cluster: int
    features: SectionFeatures
    # Intra-section dynamics (optional/additive). ``dynamics`` is a short
    # descriptor of how energy behaves *within* the section ("rising",
    # "sustained-high", "dynamic swell", "stripped-back", ...); ``energyShape``
    # is a coarse 0..1-normalised energy contour across the section (a handful of
    # points) so the UI can sketch the inner movement.
    dynamics: str = ""
    energyShape: list[float] = []
    # A/B groove variant (optional/additive). When a track has MULTIPLE groove
    # sections, self-similarity of their stable features distinguishes the SAME
    # material (a repeat) from a DIFFERENT one: ``grooveVariant`` is ``"A"`` /
    # ``"B"`` (a repeat of the first reuses ``"A"``). It stays ``None`` for
    # non-groove sections, when there are too few grooves, or when the A/B
    # distinction is not confident — the label then stays a plain "groove".
    # ``grooveConfidence`` (0..1, inferred) is the calibrated strength of that
    # distinction. The ``label`` field itself stays ``"groove"`` for back-compat;
    # the UI composes the "groove A"/"groove B" display from ``grooveVariant``.
    grooveVariant: str | None = None
    grooveConfidence: float | None = None


class Transition(BaseModel):
    """A discrete arrangement *moment* at a section boundary (e.g. a drop).

    Distinct from a sustained :class:`Section`: a drop is modelled here as a
    timestamped event at the up-energy boundary that precedes a section, NOT as a
    minutes-long labelled block. ``confidence`` is the calibrated 0..1 strength
    of the moment (from the energy step + the following section's character).
    """

    timeSec: float
    kind: TransitionKind
    confidence: float
    # Energy lift across the boundary in dB (optional/additive): the larger of
    # the boundary step (mean dB just after vs just before) and the section
    # contrast. A bigger ``stepDb`` is a steeper build/drop — the tension/release
    # magnitude at this moment. Defaults to 0.0 on older cached reports.
    stepDb: float = 0.0


class StructureReport(BaseModel):
    durationSec: float
    sections: list[Section]
    energyCurve: TimeSeries
    noveltyCurve: TimeSeries
    drops: list[float]
    builds: list[float]
    form: str
    assessments: list[Assessment]
    # Discrete transition moments (drops / lifts) located at section boundaries
    # (optional/additive). Drops are events here, not sections.
    transitions: list[Transition] = []


class MusicalReport(BaseModel):
    bpm: float
    bpmConfidence: float
    beats: list[float]
    downbeats: list[float]
    key: str
    scale: Literal["major", "minor"]
    keyNotation: str
    keyConfidence: float
    camelot: str
    openKey: str
    timeSignature: int
    tempoStability: float
    # Bar grid (optional/additive). `bars` is the number of complete bars on the
    # estimated downbeat grid; the confidences describe the downbeat-phase and
    # time-signature estimates respectively.
    bars: int = 0
    downbeatConfidence: float = 0.0
    timeSignatureConfidence: float = 0.0
    assessments: list[Assessment]


class SectionTransient(BaseModel):
    """Per-section transient/punch summary (mirrors a structure Section span)."""

    index: int
    startSec: float
    endSec: float
    punch: float
    crestDb: float
    transientDensity: float
    descriptor: str


class TransientReport(BaseModel):
    """Track-level transient / drum-punch read (measured DSP, no learned model).

    `punch` is a 0..1 blend of the onset-envelope crest factor and mean attack
    sharpness; `attackMs` is the mean onset rise time; `transientDensity` is
    onsets per second. Additive: the fast report attaches it when available.
    """

    punch: float
    crestDb: float
    attackMs: float
    transientDensity: float
    descriptor: str
    perSection: list[SectionTransient] = []
    assessments: list[Assessment] = []


class QualitySubscoreInput(BaseModel):
    label: str
    value: str


class QualitySubscore(BaseModel):
    id: str
    label: str
    score: float
    weight: float
    inputs: list[QualitySubscoreInput]
    detail: str


class QualityReport(BaseModel):
    overallScore: float
    grade: str
    subscores: list[QualitySubscore]
    recommendations: list[str]
    assessments: list[Assessment]
    # --- Archetype-aware explainability (optional/additive) ------------------
    # The scoring is no longer "deviation from one global ideal": a mix is judged
    # on whether it COHERENTLY FITS some valid archetype of good (club/hard,
    # melodic/storytelling, lofi/soft, ...). These describe WHICH good-archetype
    # the track reads as and WHY, so the grade is explainable rather than opaque.
    # All optional with safe defaults so older cached reports (and the web build)
    # remain valid without a schema migration.
    matchedArchetype: str | None = None  # e.g. "club / hard-hitting"
    matchedArchetypeId: str | None = None  # stable id, e.g. "club"
    archetypeConfidence: float | None = None  # 0..1 soft-membership strength
    archetypeRationale: str | None = None  # short, data-grounded "why it reads good"
    # --- Compound multi-axis flaw penalty (optional/additive) ----------------
    # Discrimination lives in the COMBINATION of mild flaws, not any single axis,
    # so the composite is docked (bounded) when several axes are simultaneously
    # mildly off. These surface that deduction and WHICH axes drove it, so the
    # "why" is auditable. Default 0 / empty so older caches stay valid.
    compoundFlawPenalty: float = 0.0  # points deducted for co-occurring mild flaws
    compoundFlaws: list[str] = []  # the contributing axes (worst-first)


class CounterfactualSuggestion(BaseModel):
    """One MEASURED corrective-move projection ("what would help").

    Each suggestion applies ONE targeted corrective DSP move (the INVERSE of how
    the offline ablation worker models a flaw) to the user's OWN audio, re-runs
    the relevant FAST analysis, and reports the MEASURED change in the affected
    metric and quality sub-score. It is the *estimated effect of this specific
    move* — every number is measured, not promised; the language is
    technique-suggestive, not prescriptive. Auxiliary only: it never changes the
    base grade (see :func:`app.analysis.counterfactual.compute_counterfactuals`).
    """

    # Which flagged issue this move targets, e.g. "Muddy low-mids".
    issue: str
    # Producer-friendly description of the corrective move, e.g.
    # "-3 dB bell @ 300 Hz (Q 1.0)".
    move: str
    # Machine-ish parameter detail string for auditability.
    paramDetails: str
    # The measured metric that moved, e.g. "Low-mid mud ratio (250-500 Hz vs mids)".
    metric: str
    # Unit of the metric values (e.g. "x", "dB"); empty when dimensionless.
    unit: str = ""
    # Measured metric before -> after the corrective move.
    before: float
    after: float
    # The affected quality sub-score (human label, e.g. "Tonal balance").
    subScore: str
    # The sub-score (0..100) before -> after the corrective move.
    subScoreBefore: float
    subScoreAfter: float


class CounterfactualReport(BaseModel):
    """On-demand "what would help" projections for the user's OWN track.

    Additive + auxiliary: produced only on request (it costs CPU), never for a
    reference/gold-standard track, and it does NOT touch the base grade.
    """

    fileHash: str | None = None
    name: str = ""
    # Hallucination-safe framing shown verbatim in the UI.
    note: str = ""
    suggestions: list[CounterfactualSuggestion] = []


class WaveformPeaks(BaseModel):
    columns: int
    durationSec: float
    sampleRate: int
    peak: list[float]
    low: list[float]
    mid: list[float]
    high: list[float]


class AudioInfo(BaseModel):
    filename: str
    durationSec: float
    sampleRate: int
    channels: int
    bitDepth: int | None = None
    codec: str


class AnalysisReport(BaseModel):
    schemaVersion: Literal[1] = 1
    # Stamp of the analysis *code* version that produced this report. Used to
    # invalidate on-disk caches (reference library / history) so a recalled
    # report is recomputed against current analysis code when stale. Defaults to
    # ``0`` so legacy cached reports (written before this field existed) are
    # treated as stale and refreshed on first read.
    analysisVersion: int = 0
    info: AudioInfo
    waveform: WaveformPeaks
    loudness: LoudnessReport
    spectral: SpectralReport
    stereo: StereoReport
    structure: StructureReport
    musical: MusicalReport
    quality: QualityReport
    # Transient / drum-punch read (optional/additive). Present on the fast path
    # from ANALYSIS_VERSION 4 onward; ``None`` on older cached reports.
    transient: TransientReport | None = None
    # sha256 of the source audio bytes (optional/additive). Populated by the API
    # layer (sync ``/api/analyze`` + the async job result), NOT the analysis
    # engine, so the frontend can probe the deep cache
    # (``GET /api/deep/result/{fileHash}``) for a freshly-uploaded track. The same
    # key history/deep use, so values match. ``None`` on older cached reports —
    # purely additive, so it does NOT require an ``ANALYSIS_VERSION`` bump.
    fileHash: str | None = None
    narrative: str
    summary: list[Assessment]
    processingSec: float


# --- Reference-track comparison -------------------------------------------- #

# Descriptive verdict for a single compared dimension. `severity` (a Verdict)
# drives the traffic-light color; this word names *how* the target differs.
ComparisonVerdict = Literal[
    "matched",
    "louder",
    "quieter",
    "hotter",
    "softer",
    "brighter",
    "darker",
    "wider",
    "narrower",
    "punchier",
    "flatter",
    "compatible",
    "related",
    "clash",
    "info",
]


class ComparisonRow(BaseModel):
    """One compared dimension between the target mix and the reference."""

    id: str
    label: str
    # Formatted, human-readable values for display.
    targetValue: str
    referenceValue: str
    # Raw numbers (when applicable) for charts / sorting. `delta` = target - reference.
    targetNumeric: float | None = None
    referenceNumeric: float | None = None
    delta: float | None = None
    # Pre-formatted signed delta, e.g. "+6.0 dB", or None for non-numeric rows.
    deltaText: str | None = None
    unit: str | None = None
    # measured = objective, inferred = heuristic estimate.
    kind: MetricKind
    # Descriptive word ("hotter", "darker", ...) and color severity.
    verdict: ComparisonVerdict
    severity: Verdict
    # Plain-English, actionable guidance for closing the gap.
    guidance: str


class ComparisonSection(BaseModel):
    id: str
    label: str
    summary: str
    rows: list[ComparisonRow]


# --- In-depth comparison: gap dashboard + per-dimension structured diffs ----
# Everything below is ADDITIVE on top of the legacy `sections`/`highlights`
# shape: the comparison is purely DERIVED from the two analysis reports (and,
# best-effort, their cached deep results), so it never changes the
# AnalysisReport / DeepAnalysisReport contracts and needs no version bump.


class GapBar(BaseModel):
    """One metric on the diverging gap dashboard (target relative to reference).

    `magnitude` is a signed, tolerance-normalized value in roughly [-1, 1] used
    purely to size + direct the diverging bar (positive = target ABOVE the
    reference); the honest number is still `deltaText`. `severity` drives color.
    """

    id: str
    label: str
    targetValue: str
    referenceValue: str
    delta: float | None = None
    deltaText: str | None = None
    unit: str | None = None
    magnitude: float
    severity: Verdict
    verdict: ComparisonVerdict
    group: str


class SpectralBandGap(BaseModel):
    """Per-band tonal gap (target - reference) on the shared band definitions."""

    id: str
    label: str
    lowHz: float
    highHz: float
    targetDb: float
    referenceDb: float
    gapDb: float
    severity: Verdict
    # True for the bands with the largest meaningful deviation (flagged at top).
    flagged: bool
    note: str


class SpectralComparison(BaseModel):
    """Spectral balance diff: per-band gaps + both LTAS curves for an overlay."""

    bands: list[SpectralBandGap]
    targetCurve: SpectrumCurve
    referenceCurve: SpectrumCurve
    centroidGapHz: float
    tiltGap: float
    summary: str


class DynamicsComparison(BaseModel):
    """Deeper dynamics diff + both short-term loudness curves for an overlay."""

    rows: list[ComparisonRow]
    targetShortTerm: TimeSeries
    referenceShortTerm: TimeSeries
    summary: str


class ArrangementComparison(BaseModel):
    """Form / section / transition diff + both (time-normalized) energy curves."""

    targetForm: str
    referenceForm: str
    targetSectionLabels: list[str]
    referenceSectionLabels: list[str]
    rows: list[ComparisonRow]
    # Energy curves with x re-based to 0..1 fraction of each track so two
    # different-length arrangements line up structurally on one overlay.
    targetEnergyCurve: TimeSeries
    referenceEnergyCurve: TimeSeries
    summary: str


class TimbreComparison(BaseModel):
    """CLAP timbre/embedding diff (best-effort: only when BOTH have embeddings)."""

    available: bool
    cosineSimilarity: float | None = None
    cosineDistance: float | None = None
    sharedDescriptors: list[str] = []
    targetOnlyDescriptors: list[str] = []
    referenceOnlyDescriptors: list[str] = []
    targetGenre: str | None = None
    referenceGenre: str | None = None
    genreAligned: bool = False
    note: str = ""
    summary: str = ""


class StemBandGap(BaseModel):
    """Per-band intra-stem share gap (target - reference) for one matched stem."""

    id: str
    label: str
    targetSharePct: float
    referenceSharePct: float
    gapPct: float


class StemCompareRow(BaseModel):
    """One stem compared across both tracks (matched by Demucs stem key)."""

    name: str
    targetEnergySharePct: float
    referenceEnergySharePct: float
    shareGapPct: float
    targetCentroidHz: float
    referenceCentroidHz: float
    bands: list[StemBandGap]
    note: str


class StemComparison(BaseModel):
    """Stem-level diff (best-effort: only when BOTH tracks have a cached deep run).

    When a deep result is missing for either track, `available` is False and
    `note` explains how to unlock it — the rest of the comparison is unaffected.
    """

    available: bool
    stems: list[StemCompareRow] = []
    targetMud: str | None = None
    referenceMud: str | None = None
    mudNote: str = ""
    note: str = ""
    summary: str = ""


class ActionItem(BaseModel):
    """One prioritized, hallucination-safe step to move toward the reference.

    Strictly derived from a measured gap; `priority` 1 = biggest deviation.
    """

    id: str
    priority: int
    title: str
    detail: str
    metric: str
    gapText: str | None = None
    severity: Verdict


class ComparisonReport(BaseModel):
    schemaVersion: Literal[1] = 1
    targetName: str
    referenceName: str
    sections: list[ComparisonSection]
    # The 2-3 biggest, most actionable differences, surfaced at the top.
    highlights: list[ComparisonRow]
    # Inferred 0..100 "how close is my mix to the reference" score.
    matchScore: float
    matchGrade: str
    # Deterministic one-paragraph summary (always present).
    summary: str
    # LLM-rephrased narrative when configured; falls back to `summary`.
    narrative: str
    # --- In-depth, derived comparison surfaces (additive; default empty/None) ---
    gapDashboard: list[GapBar] = []
    spectral: SpectralComparison | None = None
    dynamics: DynamicsComparison | None = None
    arrangement: ArrangementComparison | None = None
    timbre: TimbreComparison | None = None
    stems: StemComparison | None = None
    actionPlan: list[ActionItem] = []


# --- Reference-track library + corpus-averaged genre target ---------------- #


class ReferenceSummary(BaseModel):
    """Lightweight library entry for listings (omits the heavy spectrum arrays).

    Mirrors :class:`app.analysis.reference_library.ReferenceEntry.summary`.
    """

    id: str
    name: str
    durationSec: float
    sampleRate: int
    channels: int
    bpm: float
    keyNotation: str
    camelot: str
    integratedLufs: float
    loudnessRangeLu: float
    crestFactorDb: float
    psrDb: float
    dynamicRangeDr: float
    truePeakDbtp: float
    spectralCentroidHz: float
    tiltDbPerOct: float
    bandShares: dict[str, float]
    audioFile: str | None = None
    addedAt: float


class CorpusTargetMetrics(BaseModel):
    """Headline metrics averaged across the selected references."""

    integratedLufs: float
    loudnessRangeLu: float
    crestFactorDb: float
    psrDb: float
    dynamicRangeDr: float
    truePeakDbtp: float
    spectralCentroidHz: float
    tiltDbPerOct: float
    bandShares: dict[str, float]


class CorpusTarget(BaseModel):
    """Corpus-averaged genre target derived from N user-chosen references.

    `freqs`/`db` form a 0 dB-peak normalized curve on a shared log grid;
    `sourceIds`/`sourceNames` name the references it was averaged from.
    """

    freqs: list[float]
    db: list[float]
    sourceIds: list[str]
    sourceNames: list[str]
    metrics: CorpusTargetMetrics


# --- User "rate the mix" labels (success-gradient self-rating metadata) ---- #
# These are USER METADATA only. They MUST NOT affect the analysis grade/score
# (quality.py is untouched). They exist to (a) help the user track their own
# tracks and (b) be consumed by the OFFLINE classifier re-tune, which reads by
# fileHash. The model is a SUCCESS GRADIENT, not a binary verdict: the primary
# signal is ``feel`` — a 1..5 "how realized / successful does this mix feel"
# rating (1 = least realized, 5 = most realized) — kept low-friction (never
# required; the default state is UNLABELED / an absent entry). Persisted by
# :mod:`app.analysis.labels` in a ``labels.json`` keyed by source-audio fileHash
# so the future ordinal/relative classifier can consume the rating as a soft
# ranking signal.

# DEPRECATED. The old binary judgement (``not_working`` / ``happy``). No longer
# written or shown in the UI, but kept optional so older stored records parse.
MixLabelStatus = Literal["not_working", "happy"]
# DEPRECATED. Old "how bad is it" severity for a "not working" flag.
MixLabelSeverity = Literal["minor", "moderate", "bad"]


class NoteParse(BaseModel):
    """LLM-parsed structured output of a user's freetext note (cheap + cached).

    Produced ONCE when a note is saved/edited (never on read, version bump, or
    reprocess) and persisted alongside the raw note. The parse is hallucination-
    guarded: ``tags`` are normalized to a FIXED vocabulary (the app's existing
    flaw chips for own tracks, or the grader's known trait axes for references),
    and anything the LLM cannot map is kept verbatim in ``other``. With no LLM
    key / on any error the deterministic fallback is an empty parse (no tags),
    so the feature always works offline. ``sourceHash`` is the sha256 of the
    exact note text these tags were derived from — provenance the UI can use to
    tell whether the tags are still in sync with the note.
    """

    # Vocabulary-mapped tag ids (flaw ids for own tracks; valued-trait ids for
    # references). Always a subset of the fixed vocabulary the parser was given.
    tags: list[str] = []
    # Free, unmatched phrases lifted verbatim from the note (outside the vocab).
    other: list[str] = []
    # sha256 of the note text these tags were parsed from (staleness provenance).
    sourceHash: str = ""
    # The LLM model that produced the parse; "" when the deterministic empty
    # fallback was used (no key / error / blank note).
    model: str = ""
    # Unix epoch seconds when the parse was produced (server-stamped).
    parsedAt: float = 0.0


class MixLabel(BaseModel):
    """A user's success-gradient self-rating for one of their own tracks (by fileHash).

    Additive + fully optional: every field defaults to an unset/empty value so an
    UNLABELED track is simply the absence of a stored entry (and a freshly built
    ``MixLabel()`` reads as "no rating yet"). ``feel`` is the PRIMARY 1..5 success
    rating. ``reasons`` are optional, secondary "what's holding it back?" chip ids
    that are INDEPENDENT of the rating value (a 4/5 mix can still carry one); the
    UI maps several onto the existing flaw vocabulary used by
    ``_negative_manifest.json`` / ``quality.py`` (``mud``, ``harsh``, ``narrow``,
    ``rumble``, ``crushed``, ``bass_phase``) so the offline classifier re-tune can
    consume them directly, plus a few perceptual extras (``weak_low_end``,
    ``lifeless``, ``other``). ``status``/``severity`` are DEPRECATED (the old
    binary framing) — still accepted so older stored records parse, but no longer
    surfaced.
    """

    # The PRIMARY signal: 1..5 success gradient (1 = least realized, 5 = most
    # realized). ``None`` when unrated / WIP. Never required.
    feel: int | None = None
    # Optional, secondary "what's holding it back?" reason chip ids. Independent
    # of the rating value.
    reasons: list[str] = []
    # DEPRECATED (kept optional for back-compat with older stored records).
    status: MixLabelStatus | None = None
    # DEPRECATED (kept optional for back-compat with older stored records).
    severity: MixLabelSeverity | None = None
    # Optional freetext companion to the rating: "what's not working / what
    # you'd change, in your own words". Additive + fully optional (default "").
    # Persisted by fileHash alongside the rating, so it survives ANALYSIS_VERSION
    # bumps / reprocesses exactly like the rest of the label.
    note: str = ""
    # The LLM parse of ``note`` into structured flaw tags (cheap + cached). Set
    # ONCE server-side when the note is saved/edited; ``None`` when there is no
    # note. The server ignores any client-sent value and always re-derives it.
    noteParse: NoteParse | None = None
    # Unix epoch seconds of the last edit (server-stamped on write).
    updatedAt: float = 0.0


# --- Reference-track notes (user's own articulation of why it's a gold std) - #
# References are gold standards the app never judges, so a freetext note is the
# only subjective signal for them — the USER's own words on why it's good. Kept
# clearly framed as user notes, NOT app judgment. Persisted by reference id in a
# store separate from the analysis report cache, so it survives reference
# recompute (see :mod:`app.analysis.reference_notes`).


class ReferenceNote(BaseModel):
    """A user's freetext note on a library reference + its cached LLM parse.

    Additive + fully optional. ``noteParse.tags`` map the user's words onto the
    grader's known trait axes ("valued traits" — what the user prizes about the
    reference) where possible, with unmatched phrases kept in ``other``. Parsed
    ONCE on save/edit and cached; never re-run on read or recompute.
    """

    note: str = ""
    noteParse: NoteParse | None = None
    updatedAt: float = 0.0


# --- Saved analysis history ------------------------------------------------ #


class HistorySummary(BaseModel):
    """Lightweight saved-result entry for the history list.

    Mirrors :class:`app.history.HistoryEntry` (the full report lives on disk and
    is fetched on demand via ``GET /api/history/{id}``).
    """

    id: str
    name: str
    createdAt: float
    durationSec: float
    sampleRate: int
    channels: int
    bpm: float
    keyNotation: str
    camelot: str
    integratedLufs: float
    overallScore: float
    grade: str
    audioFile: str | None = None
    narrative: str = ""
    tags: list[str] = []
    # sha256 of the source audio bytes (dedupe key); None for legacy records.
    fileHash: str | None = None
    # The user's current "rate the mix" label (by fileHash), if any. Attached at
    # response time from the labels store — NOT persisted in the history index.
    # ``None`` means UNLABELED. Purely additive USER METADATA (never affects the
    # grade); lets the UI badge a track's state wherever it is listed.
    label: MixLabel | None = None


class GenreTarget(BaseModel):
    """A built-in genre/vibe target-curve preset (heuristic, honestly labeled).

    `freqs`/`db` are a 0 dB-peak normalized curve on a shared log grid; selecting
    one makes it the tonal-deviation target unless reference tracks are selected.
    """

    id: str
    label: str
    description: str
    freqs: list[float]
    db: list[float]


class AppConfig(BaseModel):
    """Runtime config surfaced to the UI (drives feature gating)."""

    llmAvailable: bool
    llmModel: str


# --- Deep ML analysis (opt-in, heavy background pass) ---------------------- #
# Everything below mirrors the JSON produced by the unwired deep-analysis
# modules (stems / stem_analysis / story / cohesion / embeddings) so the deep
# pass has a typed, serializable contract. All of it is ADDITIVE and optional:
# the fast `/api/analyze` path never produces it. Mirror in
# `packages/shared/src/index.ts`.


class StemBand(BaseModel):
    """Per-stem energy in one named frequency band (mirrors spectral BANDS)."""

    id: str
    label: str
    db: float
    sharePct: float


class StemMetric(BaseModel):
    """Deterministic per-stem metrics + viz data for one separated stem."""

    name: str
    levelDb: float
    peakDb: float
    crestDb: float
    centroidHz: float
    # Share of the whole mix's energy this stem carries (0..100).
    energySharePct: float
    bands: list[StemBand]
    # 3-band waveform peaks for the per-stem visualizer (same shape as the mix).
    waveform: WaveformPeaks


class StemMud(BaseModel):
    """Which stem supplies most of the mix's 250-500 Hz low-mid energy.

    Optional fields default to neutral values so an empty localization (no
    usable stems) still validates.
    """

    stem: str | None = None
    lowMidContribPct: float = 0.0
    note: str = ""


class StemMasking(BaseModel):
    """A band where >=2 stems each spend a large share of their energy."""

    bandId: str
    bandLabel: str
    stems: list[str]
    note: str


class StemReport(BaseModel):
    """Full per-stem report from the separated drums/bass/vocals/other stems."""

    model: str
    sampleRate: int
    stems: list[StemMetric]
    # `None` when low-mid energy could not be localized to a stem.
    mud: StemMud | None = None
    masking: list[StemMasking] = []


class StorySection(BaseModel):
    """One merged, stem-driven arrangement section in the track story."""

    index: int
    startSec: float
    endSec: float
    label: str
    activeStems: list[str]
    energyDb: float
    centroidHz: float
    widthIndex: float
    descriptor: str
    # Intra-section dynamics (optional/additive), mirroring structure.Section.
    dynamics: str = ""
    energyShape: list[float] = []
    # A/B groove variant (optional/additive), mirroring structure.Section: "A" /
    # "B" when multiple groove sections are confidently distinguished as the same
    # vs different material, else ``None`` (plain groove). ``grooveConfidence``
    # (0..1, inferred) is the calibrated strength of the distinction.
    grooveVariant: str | None = None
    grooveConfidence: float | None = None


class StoryEvent(BaseModel):
    """A single timestamped event on the track's narrated journey."""

    timeSec: float
    time: str  # mm:ss
    # entrance | exit | drop | breakdown | lift | pullback | widen | narrow | intro | outro
    kind: str
    text: str


class StoryReport(BaseModel):
    """Stem-driven track story (journey prose + timeline + sections + form).

    `llmUsed` is true only when the opt-in LLM rewrote the prose; otherwise the
    journey is the deterministic, hallucination-safe draft.
    """

    journey: str
    form: str
    llmUsed: bool
    caveat: str
    sections: list[StorySection]
    timeline: list[StoryEvent]
    # Discrete transition moments (drops / lifts) at section boundaries
    # (optional/additive) — the story spine, consistent with structure.
    transitions: list[StoryEvent] = []


class CohesionComponent(BaseModel):
    id: str
    label: str
    score: float
    detail: str


class CohesionReport(BaseModel):
    """Inferred, DESCRIPTIVE 'glue' read (never a quality verdict — see caveat)."""

    score: float
    confidence: float
    caveat: str
    bandCoupling: float
    tonalJitterOct: float
    levelJitterDb: float
    widthJitter: float
    components: list[CohesionComponent]
    descriptor: str


class EmbeddingDescriptor(BaseModel):
    """A contrastive 'vibe' axis scored as an antonym-prompt margin (>0 = positive)."""

    id: str
    score: float
    leaning: str
    confidence: float


class EmbeddingGenreRank(BaseModel):
    id: str
    prompt: str
    similarity: float


class EmbeddingGenre(BaseModel):
    suggestedTargetId: str
    confidence: float
    ranked: list[EmbeddingGenreRank]


class EmbeddingReport(BaseModel):
    """CLAP learned-perception read: contrastive descriptors + genre guesses."""

    model: str
    embedding: list[float]
    descriptors: list[EmbeddingDescriptor]
    genre: EmbeddingGenre


class DeepAnalysisReport(BaseModel):
    """Result of the opt-in heavy deep pass (stems + story + cohesion + CLAP).

    Additive to :class:`AnalysisReport`: the frontend already holds the fast
    report and layers this on when available. ``quality`` here is the
    deep-refined quality (the fast tonal-mud score sharpened with the precise
    stem mud/masking localization); the fast report's quality is unchanged.
    """

    schemaVersion: Literal[1] = 1
    # Stamp of the deep-analysis code version, for on-disk cache invalidation
    # (mirrors AnalysisReport.analysisVersion). 0 = pre-versioning / stale.
    deepAnalysisVersion: int = 0
    # sha256 of the source audio bytes — the cache key shared with history.
    fileHash: str | None = None
    info: AudioInfo
    stems: StemReport
    story: StoryReport
    cohesion: CohesionReport
    embeddings: EmbeddingReport
    # Deep-refined quality (stem-mud-informed). Optional so a partial deep run
    # (e.g. embeddings only) could still serialize in the future.
    quality: QualityReport | None = None
    processingSec: float


JobStatus = Literal["queued", "processing", "done", "error"]


class JobState(BaseModel):
    jobId: str
    status: JobStatus
    progress: float = 0.0
    stage: str = ""
    error: str | None = None
    result: AnalysisReport | None = None


class DeepJobState(BaseModel):
    """Async lifecycle for the heavy deep pass (separate from the fast JobState)."""

    jobId: str
    status: JobStatus
    progress: float = 0.0
    stage: str = ""
    error: str | None = None
    result: DeepAnalysisReport | None = None
    # sha256 of the source audio, so the client can recall a cached deep result.
    fileHash: str | None = None


class ReprocessStatus(BaseModel):
    """Progress of the automatic background reprocessor (see ``app.reprocess``).

    Counts are for the most recent scan/pass. ``currentVersion*`` echo the live
    analysis-engine versions so a client can show what everything is being
    refreshed TO. Purely additive / observational — it never affects scoring.
    """

    total: int = 0
    done: int = 0
    remaining: int = 0
    inFlight: int = 0
    running: bool = False
    currentVersionAnalysis: int
    currentVersionDeep: int
    lastError: str | None = None
