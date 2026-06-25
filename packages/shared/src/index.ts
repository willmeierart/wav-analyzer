/**
 * Shared analysis contract between the FastAPI DSP engine and the React frontend.
 *
 * Keep this in sync with the Pydantic models in `apps/api/app/schema.py`.
 * Every metric carries a `kind` ("measured" vs "inferred") and a `confidence`
 * so the UI can honestly communicate how trustworthy each number is.
 */

export type MetricKind = "measured" | "inferred";

export type Verdict = "good" | "warn" | "bad" | "info";

/** A single assessed observation shown in the report with an honesty badge. */
export interface Assessment {
  /** Stable identifier, e.g. "integrated_lufs". */
  id: string;
  /** Human readable label, e.g. "Integrated loudness". */
  label: string;
  /** Formatted display value, e.g. "-9.2 LUFS". */
  value: string;
  /** Raw numeric value when applicable (for charts / comparisons). */
  numeric?: number | null;
  /** Unit string, e.g. "LUFS", "dB", "%". */
  unit?: string | null;
  /** Reference / target context, e.g. "Streaming target ~ -14 LUFS". */
  reference?: string | null;
  /** measured = objective + standards based, inferred = heuristic estimate. */
  kind: MetricKind;
  /** 0..1 how confident the engine is in this value. */
  confidence: number;
  /** Traffic-light style judgement for quick scanning. */
  verdict: Verdict;
  /** Optional plain-language explanation / recommendation. */
  detail?: string | null;
}

export interface LoudnessReport {
  integratedLufs: number;
  loudnessRangeLu: number;
  momentaryMaxLufs: number;
  shortTermMaxLufs: number;
  truePeakDbtp: number;
  samplePeakDbfs: number;
  crestFactorDb: number;
  /** Peak to Loudness Ratio (sample peak - integrated LUFS). */
  plrDb: number;
  /** Peak to Short-term Ratio (true peak - max short-term LUFS). */
  psrDb: number;
  /** TT-style dynamic range (dB) over the loudest sections. */
  dynamicRangeDr: number;
  clippingSampleCount: number;
  clippingRegions: number;
  /** Short-term loudness curve for plotting (LUFS over time). */
  shortTermCurve: TimeSeries;
  assessments: Assessment[];
}

export interface FrequencyBandEnergy {
  /** Band id, e.g. "sub", "bass", "low_mid", "mid", "high_mid", "presence", "air". */
  id: string;
  label: string;
  lowHz: number;
  highHz: number;
  /** Relative energy in dB (0 dB = full-band reference). */
  energyDb: number;
  /** Share of total energy 0..1. */
  share: number;
}

export interface SpectralReport {
  /** Long-term average spectrum, log-spaced for display. */
  spectrum: SpectrumCurve;
  /** Genre target reference curve (same freq grid as spectrum) for overlay. */
  targetCurve: SpectrumCurve;
  bands: FrequencyBandEnergy[];
  spectralCentroidHz: number;
  spectralRolloffHz: number;
  spectralFlatness: number;
  /** Spectral tilt in dB/octave (negative = darker, typical music ~ -3 to -6). */
  tiltDbPerOct: number;
  /** RMS deviation from the genre target curve, dB (lower is closer). */
  targetDeviationDb: number;
  /** Energy below 30 Hz relative to full mix, dB (rumble / DC indicator). */
  subRumbleDb: number;
  /** Short descriptors like "bass-heavy", "harsh", "balanced". */
  tonalDescriptors: string[];
  assessments: Assessment[];
}

export interface StereoReport {
  isMono: boolean;
  /** Phase correlation coefficient, -1..1 (1 = mono, 0 = wide, <0 = phase issues). */
  correlation: number;
  /** Overall width 0..~2 (Side/Mid energy ratio expressed as a width index). */
  widthIndex: number;
  midEnergyDb: number;
  sideEnergyDb: number;
  /** Per-band width index for low/mid/high. */
  bandWidth: { band: string; width: number; correlation: number }[];
  /** Correlation curve over time for plotting. */
  correlationCurve: TimeSeries;
  monoCompatible: boolean;
  /** Phase correlation of the sub/bass band (should be ~mono for dance). */
  bassCorrelation: number;
  /** True if low end is mono-safe (no destructive low-frequency phase). */
  bassMonoSafe: boolean;
  /** DC offset per channel (linear). Non-zero indicates a problem. */
  dcOffset: number[];
  /**
   * Per-band stereo width + correlation over time (optional/additive): a
   * low/mid/high breakdown of the whole-mix `correlationCurve` so mono-safety
   * can be tracked per band over the arrangement.
   */
  bandCorrelationCurves?: BandTimeSeries[];
  /**
   * Window-centre times (seconds) where the LOW band correlation dips below the
   * mono-safe fail threshold (a real low-end phase hazard). Optional/additive.
   */
  lowCorrDipTimes?: number[];
  assessments: Assessment[];
}

/** Per-band stereo width + correlation over time (low/mid/high). */
export interface BandTimeSeries {
  band: string;
  correlation: TimeSeries;
  width: TimeSeries;
}

export type SectionLabel =
  | "intro"
  | "build"
  // "drop" is retained for back-compat with older cached reports; the analyzer
  // no longer emits it as a *section* label — a drop is a TRANSITION moment
  // (see `Transition`). Sustained full-energy bodies are labelled "groove".
  | "drop"
  | "groove"
  | "breakdown"
  | "verse"
  | "chorus"
  | "bridge"
  | "outro"
  | "section";

/** A discrete arrangement moment at a section boundary (not a sustained span). */
export type TransitionKind = "drop" | "build" | "lift";

/** Auditable per-section feature fingerprint (all measured). */
export interface SectionFeatures {
  /** Mean energy of low band (kick/bass presence), dBFS. */
  lowDb: number;
  /** Mean energy of high band (hats/air), dBFS. */
  highDb: number;
  /** Onset density (onsets per second) - rhythmic activity. */
  onsetDensity: number;
  /** Stereo width index in this section. */
  widthIndex: number;
  /** Harmonic-to-percussive ratio 0..1 (higher = more tonal/pad-like). */
  harmonicRatio: number;
  /** Perceived drum "punch" in this section, 0..1 (optional/additive). */
  punch?: number;
  /**
   * Per-section tonal/spectral fingerprint (optional/additive), from a cheap
   * Welch PSD of this section's audio. `mudRatio` is the 250-500 Hz low-mid
   * share over the 500-2000 Hz core-mid share (the same ratio the whole-track
   * tonal-mud score uses) so the grader can judge mud in the LOUD body sections
   * rather than a misleading whole-track average. `bandShares` maps each
   * spectral band id to its fraction of this section's energy.
   */
  mudRatio?: number;
  centroidHz?: number;
  tiltDbPerOct?: number;
  bandShares?: Record<string, number>;
}

export interface Section {
  index: number;
  startSec: number;
  endSec: number;
  label: SectionLabel;
  /** 0..1 confidence in the label (not the boundary). */
  confidence: number;
  /** Mean RMS energy in this section, dBFS. */
  energyDb: number;
  /** Cluster id from segmentation (sections sharing an id are musically similar). */
  cluster: number;
  features: SectionFeatures;
  /** Short intra-section dynamics descriptor ("rising", "sustained-high", ...). */
  dynamics?: string;
  /** Coarse 0..1-normalised energy contour across the section (optional). */
  energyShape?: number[];
  /**
   * A/B groove variant (optional/additive). When a track has multiple groove
   * sections, self-similarity distinguishes the SAME material (a repeat) from a
   * DIFFERENT one: "A" / "B" (a repeat of the first reuses "A"). Null for
   * non-groove sections, too-few grooves, or a low-confidence distinction (the
   * label then stays a plain "groove"). The `label` field stays "groove"; the UI
   * composes the "groove A"/"groove B" display from this.
   */
  grooveVariant?: "A" | "B" | null;
  /** 0..1 inferred confidence in the A/B groove distinction (optional). */
  grooveConfidence?: number | null;
}

/** A discrete arrangement moment at a section boundary (e.g. a drop). */
export interface Transition {
  /** Timestamp of the moment, seconds. */
  timeSec: number;
  kind: TransitionKind;
  /** 0..1 calibrated strength of the moment. */
  confidence: number;
  /**
   * Energy lift across the boundary in dB (optional/additive) — the steepness /
   * tension-release magnitude of this build/drop moment.
   */
  stepDb?: number;
}

export interface StructureReport {
  durationSec: number;
  sections: Section[];
  /** RMS energy timeline for the arrangement view. */
  energyCurve: TimeSeries;
  /** Spectral novelty curve (segmentation evidence) for the arrangement view. */
  noveltyCurve: TimeSeries;
  /** Detected "drop" / big-energy-jump timestamps in seconds (back-compat mirror of `transitions`). */
  drops: number[];
  /** Detected build-up / riser peak timestamps (usually just before a drop). */
  builds: number[];
  /** One-line human-readable arrangement form, e.g. "intro -> groove -> breakdown". */
  form: string;
  assessments: Assessment[];
  /** Discrete transition moments (drops / lifts) at section boundaries (optional/additive). */
  transitions?: Transition[];
}

export interface MusicalReport {
  bpm: number;
  bpmConfidence: number;
  /** Beat positions in seconds (may be downsampled for transport). */
  beats: number[];
  downbeats: number[];
  key: string;
  scale: "major" | "minor";
  keyNotation: string;
  keyConfidence: number;
  /** Camelot wheel code for harmonic mixing, e.g. "8A". */
  camelot: string;
  /** Open Key notation, e.g. "1m". */
  openKey: string;
  timeSignature: number;
  /** Beat-grid stability 0..1 (1 = perfectly programmed/quantized). */
  tempoStability: number;
  /** Number of complete bars on the estimated downbeat grid (optional/additive). */
  bars?: number;
  /** 0..1 confidence in the downbeat phase estimate (optional/additive). */
  downbeatConfidence?: number;
  /** 0..1 confidence in the time-signature estimate (optional/additive). */
  timeSignatureConfidence?: number;
  assessments: Assessment[];
}

/** Per-section transient/punch summary (mirrors a structure Section span). */
export interface SectionTransient {
  index: number;
  startSec: number;
  endSec: number;
  /** Perceived drum punch, 0..1. */
  punch: number;
  /** Onset-envelope crest factor (peak/mean), dB. */
  crestDb: number;
  /** Transients per second. */
  transientDensity: number;
  descriptor: string;
}

/**
 * Track-level transient / drum-punch read (measured DSP, no learned model).
 * `punch` blends onset-envelope crest factor and mean attack sharpness.
 * Additive: the fast report attaches it from analysis version 4 onward.
 */
export interface TransientReport {
  punch: number;
  crestDb: number;
  /** Mean onset attack (rise) time, ms. */
  attackMs: number;
  transientDensity: number;
  descriptor: string;
  perSection: SectionTransient[];
  assessments: Assessment[];
}

/**
 * One transparent component of the composite quality score.
 * Every sub-score is a documented function of MEASURED values, and exposes the
 * inputs it used so the score is auditable rather than a black-box verdict.
 */
export interface QualitySubscore {
  id: string;
  label: string;
  /** 0..100 sub-score. */
  score: number;
  /** Relative weight in the composite. */
  weight: number;
  /** The measured inputs that produced this score, for transparency. */
  inputs: { label: string; value: string }[];
  detail: string;
}

export interface QualityReport {
  /** 0..100 composite. Inferred and weighted; see subscores for the breakdown. */
  overallScore: number;
  /** Letter-ish grade derived from overallScore. */
  grade: string;
  subscores: QualitySubscore[];
  /** Ordered, actionable suggestions derived from the worst sub-scores. */
  recommendations: string[];
  assessments: Assessment[];
  /**
   * Archetype-aware explainability (optional/additive). The grade rewards a mix
   * for COHERENTLY FITTING some valid archetype of good (club/hard,
   * melodic/storytelling, lofi/soft, ...) rather than matching one global ideal.
   * These describe which good-archetype the track reads as, and why.
   */
  matchedArchetype?: string | null;
  matchedArchetypeId?: string | null;
  archetypeConfidence?: number | null;
  archetypeRationale?: string | null;
  /**
   * Compound multi-axis flaw penalty (optional/additive). Discrimination lives
   * in the COMBINATION of mild flaws, not any single axis, so the composite is
   * docked (bounded) when several axes are simultaneously mildly off. These
   * surface that deduction and which axes drove it, so the "why" is auditable.
   */
  compoundFlawPenalty?: number;
  compoundFlaws?: string[];
}

/* ------------------------------------ counterfactual "what would help" ----
 * On-demand, MEASURED corrective-move projections for the user's OWN track.
 * Each suggestion applies ONE targeted corrective DSP move (the inverse of how
 * the offline ablation worker models a flaw), re-runs the relevant fast
 * analysis, and reports the measured before -> after. Additive + auxiliary: it
 * never changes the base grade and is never produced for a reference track.
 * Mirror these with the Pydantic models in `apps/api/app/schema.py`.
 */

/** One measured corrective-move projection ("what would help"). */
export interface CounterfactualSuggestion {
  /** Which flagged issue this move targets, e.g. "Muddy low-mids". */
  issue: string;
  /** Producer-friendly move description, e.g. "-3 dB bell @ 300 Hz (Q 1.0)". */
  move: string;
  /** Machine-ish parameter detail string for auditability. */
  paramDetails: string;
  /** The measured metric that moved, e.g. "Low-mid mud ratio (250-500 Hz vs mids)". */
  metric: string;
  /** Unit of the metric values ("x", "dB", ...); empty when dimensionless. */
  unit: string;
  /** Measured metric before -> after the corrective move. */
  before: number;
  after: number;
  /** The affected quality sub-score (human label, e.g. "Tonal balance"). */
  subScore: string;
  /** The sub-score (0..100) before -> after the corrective move. */
  subScoreBefore: number;
  subScoreAfter: number;
}

/** On-demand "what would help" projection set for one of the user's tracks. */
export interface CounterfactualReport {
  fileHash?: string | null;
  name: string;
  /** Hallucination-safe framing shown verbatim in the UI. */
  note: string;
  suggestions: CounterfactualSuggestion[];
}

/** Generic (x = seconds, y = value) series. Stored as parallel arrays for compactness. */
export interface TimeSeries {
  times: number[];
  values: number[];
}

export interface SpectrumCurve {
  freqs: number[];
  /** Magnitude in dB. */
  db: number[];
}

/**
 * Rekordbox-style 3-band waveform peak data.
 * Each array has `columns` entries; one screen column per entry.
 * Values are normalized 0..1 peak magnitudes per band.
 */
export interface WaveformPeaks {
  columns: number;
  durationSec: number;
  sampleRate: number;
  /** Overall peak envelope (max of all bands) per column, 0..1. */
  peak: number[];
  low: number[];
  mid: number[];
  high: number[];
}

export interface AudioInfo {
  filename: string;
  durationSec: number;
  sampleRate: number;
  channels: number;
  bitDepth: number | null;
  codec: string;
}

export interface AnalysisReport {
  schemaVersion: 1;
  info: AudioInfo;
  waveform: WaveformPeaks;
  loudness: LoudnessReport;
  spectral: SpectralReport;
  stereo: StereoReport;
  structure: StructureReport;
  musical: MusicalReport;
  quality: QualityReport;
  /** Transient / drum-punch read (optional/additive; present from version 4). */
  transient?: TransientReport | null;
  /**
   * sha256 of the source audio bytes (optional/additive). Populated by the API
   * (sync `/api/analyze` + the async job result) so the UI can probe the deep
   * cache via `GET /api/deep/result/{fileHash}` for a freshly-uploaded track —
   * the same key history/deep use. Absent on older cached reports.
   */
  fileHash?: string | null;
  /**
   * Plain-English, human-readable summary of the whole analysis. Generated
   * deterministically from the measured + inferred values above (no fabrication):
   * a few sentences a person can read at a glance.
   */
  narrative: string;
  /** Top-level highlight assessments surfaced in the summary header. */
  summary: Assessment[];
  /** Wall-clock processing time on the server, seconds. */
  processingSec: number;
}

/* ----------------------------------------------------- reference comparison */

/**
 * Descriptive verdict for a single compared dimension. `severity` drives the
 * traffic-light color; this word names *how* the target differs from the
 * reference (e.g. "hotter", "darker", "wider").
 */
export type ComparisonVerdict =
  | "matched"
  | "louder"
  | "quieter"
  | "hotter"
  | "softer"
  | "brighter"
  | "darker"
  | "wider"
  | "narrower"
  | "punchier"
  | "flatter"
  | "compatible"
  | "related"
  | "clash"
  | "info";

/** One compared dimension between the target mix and the reference track. */
export interface ComparisonRow {
  id: string;
  label: string;
  /** Formatted, human-readable values for display. */
  targetValue: string;
  referenceValue: string;
  /** Raw numbers when applicable (for charts / sorting). */
  targetNumeric?: number | null;
  referenceNumeric?: number | null;
  /** target - reference. */
  delta?: number | null;
  /** Pre-formatted signed delta, e.g. "+6.0 dB". */
  deltaText?: string | null;
  unit?: string | null;
  /** measured = objective, inferred = heuristic estimate. */
  kind: MetricKind;
  /** Descriptive word ("hotter", "darker", ...). */
  verdict: ComparisonVerdict;
  /** Traffic-light color severity. */
  severity: Verdict;
  /** Plain-English, actionable guidance for closing the gap. */
  guidance: string;
}

export interface ComparisonSection {
  id: string;
  label: string;
  summary: string;
  rows: ComparisonRow[];
}

/* ----------------------------------- in-depth comparison (additive) ------
 * Everything below is DERIVED from the two `AnalysisReport`s (and, best-effort,
 * their cached deep results), so it never changes the analysis contracts. All
 * fields are optional/defaulted on `ComparisonReport`, so older callers keep
 * working against the legacy `sections`/`highlights` shape.
 */

/** One metric on the diverging gap dashboard (target relative to reference). */
export interface GapBar {
  id: string;
  label: string;
  targetValue: string;
  referenceValue: string;
  delta?: number | null;
  deltaText?: string | null;
  unit?: string | null;
  /**
   * Signed, tolerance-normalized magnitude in roughly [-1, 1] for the diverging
   * bar (positive = target ABOVE the reference). The honest number is
   * `deltaText`; this only sizes/directs the bar.
   */
  magnitude: number;
  severity: Verdict;
  verdict: ComparisonVerdict;
  /** Dimension group, e.g. "loudness" | "dynamics" | "spectral" | "stereo". */
  group: string;
}

/** Per-band tonal gap (target - reference) on the shared band definitions. */
export interface SpectralBandGap {
  id: string;
  label: string;
  lowHz: number;
  highHz: number;
  targetDb: number;
  referenceDb: number;
  gapDb: number;
  severity: Verdict;
  /** One of the largest meaningful deviations (surfaced first). */
  flagged: boolean;
  note: string;
}

/** Spectral balance diff: per-band gaps + both LTAS curves for an overlay. */
export interface SpectralComparison {
  bands: SpectralBandGap[];
  targetCurve: SpectrumCurve;
  referenceCurve: SpectrumCurve;
  centroidGapHz: number;
  tiltGap: number;
  summary: string;
}

/** Deeper dynamics diff + both short-term loudness curves for an overlay. */
export interface DynamicsComparison {
  rows: ComparisonRow[];
  targetShortTerm: TimeSeries;
  referenceShortTerm: TimeSeries;
  summary: string;
}

/** Form / section / transition diff + both (time-normalized) energy curves. */
export interface ArrangementComparison {
  targetForm: string;
  referenceForm: string;
  targetSectionLabels: string[];
  referenceSectionLabels: string[];
  rows: ComparisonRow[];
  /** Energy curves with x re-based to 0..1 fraction of each track. */
  targetEnergyCurve: TimeSeries;
  referenceEnergyCurve: TimeSeries;
  summary: string;
}

/** CLAP timbre/embedding diff (best-effort: only when BOTH have embeddings). */
export interface TimbreComparison {
  available: boolean;
  cosineSimilarity?: number | null;
  cosineDistance?: number | null;
  sharedDescriptors: string[];
  targetOnlyDescriptors: string[];
  referenceOnlyDescriptors: string[];
  targetGenre?: string | null;
  referenceGenre?: string | null;
  genreAligned: boolean;
  note: string;
  summary: string;
}

/** Per-band intra-stem share gap (target - reference) for one matched stem. */
export interface StemBandGap {
  id: string;
  label: string;
  targetSharePct: number;
  referenceSharePct: number;
  gapPct: number;
}

/** One stem compared across both tracks (matched by Demucs stem key). */
export interface StemCompareRow {
  name: string;
  targetEnergySharePct: number;
  referenceEnergySharePct: number;
  shareGapPct: number;
  targetCentroidHz: number;
  referenceCentroidHz: number;
  bands: StemBandGap[];
  note: string;
}

/**
 * Stem-level diff (best-effort: only when BOTH tracks have a cached deep run).
 * When a deep result is missing for either, `available` is false and `note`
 * explains how to unlock it — the rest of the comparison is unaffected.
 */
export interface StemComparison {
  available: boolean;
  stems: StemCompareRow[];
  targetMud?: string | null;
  referenceMud?: string | null;
  mudNote: string;
  note: string;
  summary: string;
}

/** One prioritized, hallucination-safe step to move toward the reference. */
export interface ActionItem {
  id: string;
  /** 1 = biggest deviation. */
  priority: number;
  title: string;
  detail: string;
  metric: string;
  gapText?: string | null;
  severity: Verdict;
}

export interface ComparisonReport {
  schemaVersion: 1;
  targetName: string;
  referenceName: string;
  sections: ComparisonSection[];
  /** The 2-3 biggest, most actionable differences, surfaced at the top. */
  highlights: ComparisonRow[];
  /** Inferred 0..100 "how close is my mix to the reference" score. */
  matchScore: number;
  matchGrade: string;
  /** Deterministic one-paragraph summary (always present). */
  summary: string;
  /** LLM-rephrased narrative when configured; falls back to `summary`. */
  narrative: string;
  /** Diverging-bar dashboard of the headline metric gaps (additive). */
  gapDashboard?: GapBar[];
  /** Spectral balance diff with band gaps + curve overlay (additive). */
  spectral?: SpectralComparison | null;
  /** Deeper dynamics diff with short-term loudness overlay (additive). */
  dynamics?: DynamicsComparison | null;
  /** Arrangement diff with energy-curve overlay (additive). */
  arrangement?: ArrangementComparison | null;
  /** CLAP timbre/embedding similarity (best-effort; additive). */
  timbre?: TimbreComparison | null;
  /** Stem-level diff (best-effort, both deep results required; additive). */
  stems?: StemComparison | null;
  /** Prioritized, deterministic action plan toward the reference (additive). */
  actionPlan?: ActionItem[];
}

/** Response from POST /api/compare. */
export interface CompareResponse {
  target: AnalysisReport;
  reference: AnalysisReport;
  comparison: ComparisonReport;
}

/* --------------------------------- reference library + corpus target ----- */

/**
 * A persistent library entry: a trusted reference track, analyzed once and
 * cached. Lightweight summary (omits the heavy long-term spectrum arrays).
 * Mirrors `ReferenceSummary` in `apps/api/app/schema.py`.
 */
export interface ReferenceSummary {
  id: string;
  name: string;
  durationSec: number;
  sampleRate: number;
  channels: number;
  bpm: number;
  keyNotation: string;
  camelot: string;
  integratedLufs: number;
  loudnessRangeLu: number;
  crestFactorDb: number;
  psrDb: number;
  dynamicRangeDr: number;
  truePeakDbtp: number;
  spectralCentroidHz: number;
  tiltDbPerOct: number;
  bandShares: Record<string, number>;
  /** Cached audio filename (served via /api/references/{id}/audio), or null. */
  audioFile?: string | null;
  /** Unix epoch seconds when the reference was added. */
  addedAt: number;
}

/** Headline metrics averaged across the selected references. */
export interface CorpusTargetMetrics {
  integratedLufs: number;
  loudnessRangeLu: number;
  crestFactorDb: number;
  psrDb: number;
  dynamicRangeDr: number;
  truePeakDbtp: number;
  spectralCentroidHz: number;
  tiltDbPerOct: number;
  bandShares: Record<string, number>;
}

/**
 * Corpus-averaged genre target derived from N user-chosen references. The
 * `freqs`/`db` arrays form a 0 dB-peak normalized curve; `sourceIds`/
 * `sourceNames` name the references it was averaged from (label honestly).
 */
export interface CorpusTarget {
  freqs: number[];
  db: number[];
  sourceIds: string[];
  sourceNames: string[];
  metrics: CorpusTargetMetrics;
}

/* ------------------------------ user "rate the mix" success-gradient labels */

/**
 * DEPRECATED. The old binary judgement (`not_working` / `happy`). No longer
 * written or shown in the UI, but kept so older stored records still parse.
 * Mirrors `MixLabelStatus` in `apps/api/app/schema.py`.
 */
export type MixLabelStatus = "not_working" | "happy";

/** DEPRECATED. Old "how bad is it" severity for a "not working" flag. */
export type MixLabelSeverity = "minor" | "moderate" | "bad";

/**
 * LLM-parsed structured output of a user's freetext note (cheap + cached).
 * Produced ONCE when a note is saved/edited (never on read / version bump /
 * reprocess) and persisted alongside the raw note. Hallucination-guarded:
 * `tags` are normalized to a FIXED vocabulary (the app's existing flaw chips
 * for own tracks, or the grader's known trait axes for references) and anything
 * unmatched is kept verbatim in `other`. With no LLM key / on any error the
 * deterministic fallback is an empty parse (no tags). `sourceHash` is the
 * sha256 of the exact note text these tags were derived from, so the UI can
 * tell whether the tags are still in sync with the note. Mirrors `NoteParse`
 * in `apps/api/app/schema.py`.
 */
export interface NoteParse {
  /** Vocabulary-mapped tag ids (flaw ids for own tracks; valued-trait ids for refs). */
  tags: string[];
  /** Free, unmatched phrases lifted verbatim from the note (outside the vocab). */
  other: string[];
  /** sha256 of the note text these tags were parsed from (staleness provenance). */
  sourceHash: string;
  /** LLM model that produced the parse; "" when the empty fallback was used. */
  model: string;
  /** Unix epoch seconds when the parse was produced (server-stamped). */
  parsedAt: number;
}

/**
 * A user's success-gradient self-rating for one of their own tracks, keyed by
 * source-audio `fileHash`. USER METADATA ONLY — it NEVER affects the analysis
 * grade/score. The model is a SUCCESS GRADIENT, not a binary verdict: `feel` is
 * the PRIMARY 1..5 "how realized / successful does this mix feel" rating (1 =
 * least realized, 5 = most realized), kept low-friction (null = unrated / WIP).
 * `reasons` are an OPTIONAL, secondary "what's holding it back?" context that is
 * INDEPENDENT of the rating value (a 4/5 mix can still carry one); several chip
 * ids map onto the existing flaw vocabulary (`mud`, `harsh`, `narrow`, `rumble`,
 * `crushed`, `bass_phase`) consumed by the offline classifier re-tune, plus
 * perceptual extras (`weak_low_end`, `lifeless`, `other`). `status`/`severity`
 * are DEPRECATED (still accepted for back-compat). Mirrors `MixLabel` in
 * `apps/api/app/schema.py`.
 */
export interface MixLabel {
  /** PRIMARY: 1..5 success gradient (1 = least realized, 5 = most realized); null when unrated. */
  feel: number | null;
  /** Optional, secondary "what's holding it back?" chip ids (independent of `feel`). */
  reasons: string[];
  /** @deprecated kept for back-compat with older stored records. */
  status: MixLabelStatus | null;
  /** @deprecated kept for back-compat with older stored records. */
  severity: MixLabelSeverity | null;
  /**
   * Optional freetext companion to the rating: "what's not working / what
   * you'd change, in your own words". Additive + optional (default ""), keyed
   * by `fileHash` so it survives analysis-version bumps / reprocesses.
   */
  note: string;
  /**
   * LLM parse of `note` into structured flaw tags (cheap + cached). Set ONCE
   * server-side when the note is saved/edited; `null` when there is no note.
   * The server ignores any client-sent value and always re-derives it.
   */
  noteParse: NoteParse | null;
  /** Unix epoch seconds of the last edit (server-stamped on write). */
  updatedAt: number;
}

/**
 * A user's freetext note on a library reference + its cached LLM parse. Keyed
 * by reference id in a store separate from the analysis report cache, so it
 * survives reference recompute. `noteParse.tags` map the user's words onto the
 * grader's known trait axes ("valued traits") where possible, with unmatched
 * phrases kept in `other`. Parsed ONCE on save/edit, never on read/recompute.
 * Mirrors `ReferenceNote` in `apps/api/app/schema.py`.
 */
export interface ReferenceNote {
  note: string;
  noteParse: NoteParse | null;
  updatedAt: number;
}

/**
 * A saved analysis result (history entry). The heavy full report lives on the
 * server and is fetched on demand via `GET /api/history/{id}`.
 * Mirrors `HistorySummary` in `apps/api/app/schema.py`.
 */
export interface HistorySummary {
  id: string;
  name: string;
  createdAt: number;
  durationSec: number;
  sampleRate: number;
  channels: number;
  bpm: number;
  keyNotation: string;
  camelot: string;
  integratedLufs: number;
  overallScore: number;
  grade: string;
  audioFile?: string | null;
  narrative: string;
  tags: string[];
  /** sha256 of the source audio bytes (dedupe key); absent for legacy records. */
  fileHash?: string | null;
  /**
   * The user's current "rate the mix" label (by fileHash), if any. Attached at
   * response time from the labels store; `null`/absent means UNLABELED. Purely
   * additive USER METADATA — never affects the grade.
   */
  label?: MixLabel | null;
}

/**
 * A built-in genre/vibe target curve preset (heuristic, honestly labeled).
 * `freqs`/`db` are a 0 dB-peak normalized curve; selecting one makes it the
 * tonal-deviation target (unless reference tracks are selected). Mirrors
 * `GenreTarget` in `apps/api/app/schema.py`.
 */
export interface GenreTarget {
  id: string;
  label: string;
  description: string;
  freqs: number[];
  db: number[];
}

/**
 * Runtime app config surfaced to the UI. `llmAvailable` is true only when an
 * LLM API key is configured server-side, so the "Apply AI to summary" toggle
 * is only shown when it can actually do something. Mirrors `AppConfig`.
 */
export interface AppConfig {
  llmAvailable: boolean;
  llmModel: string;
}

/* ------------------------------------ deep ML analysis (opt-in, heavy) ----
 * Additive contract for the opt-in deep pass (stem separation + per-stem
 * metrics/mud + track story + cohesion + CLAP embeddings). The fast
 * `/api/analyze` path never returns these; the frontend layers a
 * `DeepAnalysisReport` on top of the fast report when one is available.
 * Mirror these with the Pydantic models in `apps/api/app/schema.py`.
 */

/** Per-stem energy in one named frequency band (mirrors the spectral BANDS). */
export interface StemBand {
  id: string;
  label: string;
  /** Band energy in dB. */
  db: number;
  /** Share of this stem's own energy in this band, percent. */
  sharePct: number;
}

/** Deterministic per-stem metrics + viz data for one separated stem. */
export interface StemMetric {
  /** "drums" | "bass" | "vocals" | "other". */
  name: string;
  levelDb: number;
  peakDb: number;
  crestDb: number;
  centroidHz: number;
  /** Share of the whole mix's energy this stem carries, 0..100. */
  energySharePct: number;
  bands: StemBand[];
  /** 3-band waveform peaks for the per-stem visualizer (same shape as the mix). */
  waveform: WaveformPeaks;
}

/** Which stem supplies most of the mix's 250-500 Hz low-mid energy. */
export interface StemMud {
  stem?: string | null;
  /** That stem's share of the mix's total low-mid energy, percent. */
  lowMidContribPct: number;
  note: string;
}

/** A band where >=2 stems each spend a large share of their energy (collision). */
export interface StemMasking {
  bandId: string;
  bandLabel: string;
  stems: string[];
  note: string;
}

/** Full per-stem report from the separated drums/bass/vocals/other stems. */
export interface StemReport {
  /** Demucs model name, e.g. "htdemucs". */
  model: string;
  sampleRate: number;
  stems: StemMetric[];
  /** Null when low-mid energy could not be localized to a stem. */
  mud?: StemMud | null;
  masking: StemMasking[];
}

/** One merged, stem-driven arrangement section in the track story. */
export interface StorySection {
  index: number;
  startSec: number;
  endSec: number;
  label: string;
  /** Friendly active-element names, e.g. "drums", "bass", "lead/vocal". */
  activeStems: string[];
  energyDb: number;
  centroidHz: number;
  widthIndex: number;
  descriptor: string;
  /** Short intra-section dynamics descriptor (mirrors structure.Section). */
  dynamics?: string;
  /** Coarse 0..1-normalised energy contour across the section (optional). */
  energyShape?: number[];
  /** A/B groove variant (optional/additive), mirroring structure.Section. */
  grooveVariant?: "A" | "B" | null;
  /** 0..1 inferred confidence in the A/B groove distinction (optional). */
  grooveConfidence?: number | null;
}

/** A single timestamped event on the track's narrated journey. */
export interface StoryEvent {
  timeSec: number;
  /** mm:ss for display. */
  time: string;
  /** entrance | exit | drop | breakdown | lift | pullback | widen | narrow | intro | outro */
  kind: string;
  text: string;
}

/**
 * Stem-driven track story: prose journey + timestamped timeline + sections +
 * one-line form. `llmUsed` is true only when the opt-in LLM rewrote the prose;
 * otherwise `journey` is the deterministic, hallucination-safe draft.
 */
export interface StoryReport {
  journey: string;
  form: string;
  llmUsed: boolean;
  caveat: string;
  sections: StorySection[];
  timeline: StoryEvent[];
  /** Discrete transition moments (drops / lifts) at section boundaries (optional/additive). */
  transitions?: StoryEvent[];
}

export interface CohesionComponent {
  id: string;
  label: string;
  score: number;
  detail: string;
}

/** Inferred, DESCRIPTIVE 'glue' read (never a quality verdict — see caveat). */
export interface CohesionReport {
  score: number;
  confidence: number;
  caveat: string;
  /** Mean pairwise correlation of low/mid/high band envelopes, -1..1. */
  bandCoupling: number;
  /** Local frame-to-frame spectral-centroid movement, octaves. */
  tonalJitterOct: number;
  /** Local frame-to-frame level movement, dB. */
  levelJitterDb: number;
  /** Local frame-to-frame stereo-width movement. */
  widthJitter: number;
  components: CohesionComponent[];
  descriptor: string;
}

/** A contrastive 'vibe' axis scored as an antonym-prompt margin (>0 = positive). */
export interface EmbeddingDescriptor {
  /** "clarity" | "brightness" | "warmth" | "punch" | "space". */
  id: string;
  /** Margin = cos(audio, positive) - cos(audio, negative). */
  score: number;
  /** The pole the track leans toward in plain language. */
  leaning: string;
  confidence: number;
}

export interface EmbeddingGenreRank {
  id: string;
  prompt: string;
  similarity: number;
}

export interface EmbeddingGenre {
  /** Closest genre-target preset id (a suggestion, not a verdict). */
  suggestedTargetId: string;
  confidence: number;
  ranked: EmbeddingGenreRank[];
}

/** CLAP learned-perception read: contrastive descriptors + genre guesses. */
export interface EmbeddingReport {
  /** HuggingFace model id, e.g. "laion/clap-htsat-unfused". */
  model: string;
  embedding: number[];
  descriptors: EmbeddingDescriptor[];
  genre: EmbeddingGenre;
}

/**
 * Result of the opt-in heavy deep pass. Additive to `AnalysisReport`. `quality`
 * here is the deep-refined quality (the fast tonal-mud score sharpened with the
 * precise stem mud/masking localization); the fast report's quality is
 * unchanged. Mirrors `DeepAnalysisReport` in `apps/api/app/schema.py`.
 */
export interface DeepAnalysisReport {
  schemaVersion: 1;
  /** Deep-analysis code version (for cache invalidation). 0 = stale/legacy. */
  deepAnalysisVersion: number;
  /** sha256 of the source audio bytes — cache key shared with history. */
  fileHash?: string | null;
  info: AudioInfo;
  stems: StemReport;
  story: StoryReport;
  cohesion: CohesionReport;
  embeddings: EmbeddingReport;
  /** Deep-refined, stem-mud-informed quality (optional for partial deep runs). */
  quality?: QualityReport | null;
  /** Wall-clock processing time on the server, seconds. */
  processingSec: number;
}

/** Async job lifecycle for long files. */
export type JobStatus = "queued" | "processing" | "done" | "error";

export interface JobState {
  jobId: string;
  status: JobStatus;
  progress: number;
  stage: string;
  error?: string | null;
  result?: AnalysisReport | null;
}

/** Async lifecycle for the heavy deep pass (separate from the fast JobState). */
export interface DeepJobState {
  jobId: string;
  status: JobStatus;
  progress: number;
  stage: string;
  error?: string | null;
  result?: DeepAnalysisReport | null;
  /** sha256 of the source audio, so the client can recall a cached deep result. */
  fileHash?: string | null;
}

/** Rekordbox-ish band color mapping (RGB 0..255). Used by the renderer. */
export const BAND_COLORS = {
  low: [38, 122, 255] as [number, number, number],
  mid: [255, 150, 40] as [number, number, number],
  high: [235, 240, 255] as [number, number, number],
} as const;
