import type {
  ActionItem,
  ArrangementComparison,
  ComparisonReport,
  ComparisonRow,
  ComparisonSection,
  DynamicsComparison,
  GapBar,
  SpectralComparison,
  StemComparison,
  TimbreComparison,
  Verdict,
} from "@wav-analyzer/shared";
import { Card } from "./Card";
import { Collapsible, CollapsibleGroup, ExpandCollapseAll } from "./Collapsible";
import {
  DualSparkline,
  MiniBars,
  MiniDiverging,
  MiniLevel,
  type DivergeItem,
} from "./previews";
import { WaveIcon, SpectrumIcon } from "./icons";
import { SpectrumChart } from "./charts/SpectrumChart";
import { DualCurveChart } from "./charts/DualCurveChart";
import { scoreColor, round, verdictColor } from "../lib/format";

interface ComparisonViewProps {
  comparison: ComparisonReport;
}

/** Map verdict severity to the CSS modifier used for color-coded deltas. */
function sevClass(severity: Verdict): string {
  return `sev-${severity}`;
}

/** Friendly stem labels (mirrors the deep StemReportView + backend). */
const STEM_META: Record<string, { label: string; color: string }> = {
  drums: { label: "Drums", color: "#ff5d6c" },
  bass: { label: "Bass", color: "#267aff" },
  vocals: { label: "Lead / Melody", color: "#34d99b" },
  other: { label: "Other / harmony", color: "#ff9628" },
};
const stemMeta = (name: string) =>
  STEM_META[name] ?? { label: name, color: "#7c5cff" };

/** A→B legend chip pair for the overlay charts. */
function OverlayLegend({ targetName, referenceName }: { targetName: string; referenceName: string }) {
  return (
    <div className="cmp-overlay-legend">
      <span className="cmp-leg cmp-leg-target">
        <span className="cmp-leg-swatch" /> {targetName}
      </span>
      <span className="cmp-leg cmp-leg-ref">
        <span className="cmp-leg-swatch" /> {referenceName}
      </span>
    </div>
  );
}

function Delta({ row }: { row: ComparisonRow }) {
  if (!row.deltaText) {
    return <span className="cmp-delta sev-info">—</span>;
  }
  return <span className={`cmp-delta ${sevClass(row.severity)}`}>{row.deltaText}</span>;
}

function Rows({ rows }: { rows: ComparisonRow[] }) {
  return (
    <div className="cmp-rows">
      <div className="cmp-row cmp-head">
        <span>Metric</span>
        <span>Yours</span>
        <span>Reference</span>
        <span>Δ</span>
        <span>Verdict</span>
      </div>
      {rows.map((row) => (
        <div className="cmp-row" key={row.id}>
          <span className="cmp-metric">
            {row.label}
            {row.kind === "inferred" && <span className="cmp-inferred">inferred</span>}
          </span>
          <span className="cmp-val">{row.targetValue}</span>
          <span className="cmp-val ref">{row.referenceValue}</span>
          <Delta row={row} />
          <span className={`cmp-verdict ${sevClass(row.severity)}`}>{row.verdict}</span>
          {row.guidance && <p className="cmp-guidance">{row.guidance}</p>}
        </div>
      ))}
    </div>
  );
}

function LegacySection({ section }: { section: ComparisonSection }) {
  return (
    <Collapsible
      title={section.label}
      kicker="A/B diff"
      overview={section.summary}
      storageKey={`cmp-${section.id}`}
    >
      <p className="cmp-section-summary">{section.summary}</p>
      <Rows rows={section.rows} />
    </Collapsible>
  );
}

/* ------------------------------------------------------------ gap dashboard */

/**
 * Diverging-bar dashboard: one row per metric, bar growing left (target below
 * the reference) or right (above), sized by the tolerance-normalized magnitude
 * and colored by severity. The honest signed delta is shown alongside.
 */
function GapDashboard({ bars }: { bars: GapBar[] }) {
  if (bars.length === 0) return null;
  const flagged = bars.filter((b) => b.severity === "warn" || b.severity === "bad").length;
  const overview = (
    <>
      <b>{bars.length} metrics</b> ·{" "}
      {flagged > 0 ? `${flagged} outside tolerance` : "all within tolerance"}
    </>
  );
  // Collapsed preview: a miniature diverging gap-bar row (below/above reference).
  const preview = (
    <MiniDiverging
      items={bars.map<DivergeItem>((b) => ({
        magnitude: b.magnitude,
        color: verdictColor(b.severity),
        title: `${b.label}: ${b.deltaText ?? ""}`,
      }))}
    />
  );
  return (
    <Collapsible
      title="Gap dashboard"
      icon={<SpectrumIcon />}
      kicker="target vs reference"
      overview={overview}
      preview={preview}
      storageKey="cmp-gap"
      defaultOpen
      className="span-2"
    >
      <p className="cmp-section-summary">
        Each bar shows how far your track sits from the reference on that metric —
        left of center is below, right is above. Color flags how big the gap is.
      </p>
      <div className="gap-dash">
        {bars.map((b) => {
          const pct = Math.min(100, Math.abs(b.magnitude) * 100);
          const positive = (b.delta ?? 0) >= 0;
          return (
            <div className="gap-bar-row" key={b.id} title={`${b.label}: ${b.deltaText ?? ""}`}>
              <span className="gap-bar-label">{b.label}</span>
              <span className="gap-bar-track" aria-hidden>
                <span className="gap-bar-axis" />
                <span
                  className={`gap-bar-fill ${sevClass(b.severity)} ${positive ? "pos" : "neg"}`}
                  style={{ width: `${pct / 2}%` }}
                />
              </span>
              <span className={`gap-bar-delta ${sevClass(b.severity)}`}>
                {b.deltaText ?? "—"}
              </span>
            </div>
          );
        })}
      </div>
      <div className="gap-dash-key">
        <span className="cmp-val">{"\u25C0"} below ref</span>
        <span className="cmp-val">above ref {"\u25B6"}</span>
      </div>
    </Collapsible>
  );
}

/* --------------------------------------------------------------- spectral */

function SpectralCompareCard({
  spectral,
  targetName,
  referenceName,
}: {
  spectral: SpectralComparison;
  targetName: string;
  referenceName: string;
}) {
  return (
    <Collapsible
      title="Spectral balance"
      icon={<SpectrumIcon />}
      kicker="LTAS overlay + band gaps"
      overview={spectral.summary}
      preview={
        <DualSparkline
          a={spectral.targetCurve.db}
          b={spectral.referenceCurve.db}
          colorA="var(--accent)"
          colorB="var(--text-faint)"
        />
      }
      storageKey="cmp-spectral"
      className="span-2"
    >
      <p className="cmp-section-summary">{spectral.summary}</p>
      <OverlayLegend targetName={targetName} referenceName={referenceName} />
      <div className="chart-frame">
        <SpectrumChart spectrum={spectral.targetCurve} target={spectral.referenceCurve} height={210} />
      </div>
      <div className="band-gap-grid">
        {spectral.bands.map((g) => {
          const pct = Math.min(100, (Math.abs(g.gapDb) / 8) * 100);
          const positive = g.gapDb >= 0;
          return (
            <div className={`band-gap${g.flagged ? " flagged" : ""}`} key={g.id}>
              <div className="band-gap-head">
                <span className="band-gap-label">{g.label}</span>
                <span className={`band-gap-val ${sevClass(g.severity)}`}>
                  {g.gapDb >= 0 ? "+" : ""}
                  {round(g.gapDb)} dB
                </span>
              </div>
              <span className="gap-bar-track sm" aria-hidden>
                <span className="gap-bar-axis" />
                <span
                  className={`gap-bar-fill ${sevClass(g.severity)} ${positive ? "pos" : "neg"}`}
                  style={{ width: `${pct / 2}%` }}
                />
              </span>
              {g.flagged && <p className="band-gap-note">{g.note}</p>}
            </div>
          );
        })}
      </div>
    </Collapsible>
  );
}

/* --------------------------------------------------------------- dynamics */

function DynamicsCompareCard({
  dynamics,
  targetName,
  referenceName,
}: {
  dynamics: DynamicsComparison;
  targetName: string;
  referenceName: string;
}) {
  return (
    <Collapsible
      title="Dynamics"
      kicker="short-term loudness overlay"
      overview={dynamics.summary}
      preview={
        <DualSparkline
          a={dynamics.targetShortTerm.values}
          b={dynamics.referenceShortTerm.values}
          colorA="var(--accent)"
          colorB="var(--text-faint)"
        />
      }
      storageKey="cmp-dynamics"
      className="span-2"
    >
      <p className="cmp-section-summary">{dynamics.summary}</p>
      <OverlayLegend targetName={targetName} referenceName={referenceName} />
      <div className="chart-frame">
        <DualCurveChart
          target={dynamics.targetShortTerm}
          reference={dynamics.referenceShortTerm}
          height={140}
          unit="LUFS"
          cursor
        />
      </div>
      <Rows rows={dynamics.rows} />
    </Collapsible>
  );
}

/* ------------------------------------------------------------ arrangement */

function ArrangementCompareCard({
  arrangement,
  targetName,
  referenceName,
}: {
  arrangement: ArrangementComparison;
  targetName: string;
  referenceName: string;
}) {
  return (
    <Collapsible
      title="Arrangement"
      kicker="energy-curve overlay (time-normalized)"
      overview={arrangement.summary}
      preview={
        <DualSparkline
          a={arrangement.targetEnergyCurve.values}
          b={arrangement.referenceEnergyCurve.values}
          colorA="var(--accent)"
          colorB="var(--text-faint)"
        />
      }
      storageKey="cmp-arrangement"
      className="span-2"
    >
      <p className="cmp-section-summary">{arrangement.summary}</p>
      <div className="arr-forms">
        <div className="arr-form">
          <span className="arr-form-tag cmp-leg-target">Yours</span>
          <span className="arr-form-text">{arrangement.targetForm}</span>
        </div>
        <div className="arr-form">
          <span className="arr-form-tag cmp-leg-ref">Reference</span>
          <span className="arr-form-text">{arrangement.referenceForm}</span>
        </div>
      </div>
      <OverlayLegend targetName={targetName} referenceName={referenceName} />
      <div className="chart-frame">
        <DualCurveChart
          target={arrangement.targetEnergyCurve}
          reference={arrangement.referenceEnergyCurve}
          height={140}
          unit="dB"
          normalizeX={false}
          cursor
        />
      </div>
      <Rows rows={arrangement.rows} />
    </Collapsible>
  );
}

/* ---------------------------------------------------------------- timbre */

function TimbreCompareCard({ timbre }: { timbre: TimbreComparison }) {
  if (!timbre.available) {
    return (
      <Card title="Timbre (CLAP)" kicker="learned perception">
        <div className="deep-callout">
          <p style={{ margin: 0 }}>{timbre.note}</p>
        </div>
      </Card>
    );
  }
  const simPct = timbre.cosineSimilarity != null ? Math.round(timbre.cosineSimilarity * 100) : null;
  const overview =
    simPct != null ? (
      <>
        <b>{simPct}% timbre match</b> · {timbre.genreAligned ? "genre aligned" : "genre differs"}
      </>
    ) : (
      timbre.summary
    );
  const preview =
    simPct != null ? (
      <MiniLevel value={simPct / 100} color={scoreColor(simPct)} caption={`${simPct}% match`} />
    ) : undefined;
  return (
    <Collapsible
      title="Timbre (CLAP)"
      kicker="learned perception"
      overview={overview}
      preview={preview}
      storageKey="cmp-timbre"
      className="span-2"
    >
      <p className="cmp-section-summary">{timbre.summary}</p>
      <div className="timbre-grid">
        {simPct != null && (
          <div className="timbre-sim" style={{ borderColor: scoreColor(simPct) }}>
            <span className="timbre-sim-num" style={{ color: scoreColor(simPct) }}>
              {simPct}%
            </span>
            <span className="timbre-sim-cap">timbre match</span>
          </div>
        )}
        <div className="timbre-words">
          {timbre.sharedDescriptors.length > 0 && (
            <div className="timbre-word-row">
              <span className="timbre-word-cap">Shared</span>
              <span className="timbre-chips">
                {timbre.sharedDescriptors.map((w) => (
                  <span className="cmp-chip sev-good" key={w}>
                    {w}
                  </span>
                ))}
              </span>
            </div>
          )}
          {timbre.targetOnlyDescriptors.length > 0 && (
            <div className="timbre-word-row">
              <span className="timbre-word-cap">Only yours</span>
              <span className="timbre-chips">
                {timbre.targetOnlyDescriptors.map((w) => (
                  <span className="cmp-chip" key={w}>
                    {w}
                  </span>
                ))}
              </span>
            </div>
          )}
          {timbre.referenceOnlyDescriptors.length > 0 && (
            <div className="timbre-word-row">
              <span className="timbre-word-cap">Only reference</span>
              <span className="timbre-chips">
                {timbre.referenceOnlyDescriptors.map((w) => (
                  <span className="cmp-chip" key={w}>
                    {w}
                  </span>
                ))}
              </span>
            </div>
          )}
          <div className="timbre-word-row">
            <span className="timbre-word-cap">Genre</span>
            <span className="timbre-genre">
              <span className={timbre.genreAligned ? "sev-good" : "sev-info"}>
                {timbre.genreAligned ? "aligned" : "differs"}
              </span>
              {timbre.targetGenre && <em>yours: {timbre.targetGenre}</em>}
              {timbre.referenceGenre && <em>ref: {timbre.referenceGenre}</em>}
            </span>
          </div>
        </div>
      </div>
      <p className="cmp-guidance" style={{ marginTop: 12 }}>
        {timbre.note}
      </p>
    </Collapsible>
  );
}

/* ------------------------------------------------------------------ stems */

function StemCompareCard({ stems }: { stems: StemComparison }) {
  if (!stems.available) {
    return (
      <Card title="Stem comparison" kicker="deep · best-effort">
        <div className="deep-callout">
          <p style={{ margin: 0 }}>{stems.note}</p>
        </div>
      </Card>
    );
  }
  // Collapsed preview: per-stem energy-share gap vs the reference (diverging).
  const preview = (
    <MiniDiverging
      items={stems.stems.map<DivergeItem>((s) => ({
        magnitude: Math.max(-1, Math.min(1, s.shareGapPct / 20)),
        color: stemMeta(s.name).color,
        title: `${stemMeta(s.name).label}: ${s.shareGapPct >= 0 ? "+" : ""}${round(s.shareGapPct)}%`,
      }))}
    />
  );
  return (
    <Collapsible
      title="Stem comparison"
      kicker="per-stem balance · spectra · mud"
      overview={stems.summary}
      preview={preview}
      storageKey="cmp-stems"
      className="span-2"
    >
      <p className="cmp-section-summary">{stems.summary}</p>
      <div className="stem-cmp-list">
        {stems.stems.map((s) => {
          const meta = stemMeta(s.name);
          const tShare = Math.max(0, Math.min(100, s.targetEnergySharePct));
          const rShare = Math.max(0, Math.min(100, s.referenceEnergySharePct));
          const maxBand = Math.max(
            ...s.bands.map((b) => Math.max(b.targetSharePct, b.referenceSharePct)),
            0.0001,
          );
          return (
            <div className="stem-cmp" style={{ borderLeftColor: meta.color }} key={s.name}>
              <div className="stem-cmp-head">
                <span className="stem-dot" style={{ background: meta.color }} />
                <span className="stem-name">{meta.label}</span>
                <span className="stem-cmp-gap">
                  energy {s.shareGapPct >= 0 ? "+" : ""}
                  {round(s.shareGapPct)}% vs ref
                </span>
              </div>
              {/* Two share bars: yours (solid) over reference (dashed outline). */}
              <div className="stem-cmp-shares">
                <span className="stem-cmp-share-bar" title={`Yours ${round(tShare)}%`}>
                  <span className="lab">you</span>
                  <span className="bar">
                    <span style={{ width: `${tShare}%`, background: meta.color }} />
                  </span>
                  <span className="num">{round(tShare)}%</span>
                </span>
                <span className="stem-cmp-share-bar ref" title={`Reference ${round(rShare)}%`}>
                  <span className="lab">ref</span>
                  <span className="bar">
                    <span style={{ width: `${rShare}%` }} />
                  </span>
                  <span className="num">{round(rShare)}%</span>
                </span>
              </div>
              <div className="stem-cmp-bands">
                {s.bands.map((b) => {
                  const tw = (b.targetSharePct / maxBand) * 100;
                  const rw = (b.referenceSharePct / maxBand) * 100;
                  return (
                    <div
                      className="stem-cmp-band"
                      key={b.id}
                      title={`${b.label}: you ${round(b.targetSharePct, 0)}% · ref ${round(b.referenceSharePct, 0)}% (${b.gapPct >= 0 ? "+" : ""}${round(b.gapPct, 0)}%)`}
                    >
                      <span className="stem-cmp-band-label">{b.label}</span>
                      <span className="stem-cmp-band-bars">
                        <span className="t" style={{ width: `${tw}%`, background: meta.color }} />
                        <span className="r" style={{ width: `${rw}%` }} />
                      </span>
                    </div>
                  );
                })}
              </div>
              <p className="stem-cmp-note">{s.note}</p>
            </div>
          );
        })}
      </div>
      {stems.mudNote && (
        <div className="deep-callout" style={{ marginTop: 12 }}>
          <div className="deep-callout-title">Low-mid mud</div>
          <p>{stems.mudNote}</p>
        </div>
      )}
    </Collapsible>
  );
}

/* ------------------------------------------------------------- action plan */

function ActionPlan({ items }: { items: ActionItem[] }) {
  if (items.length === 0) return null;
  const overview = (
    <>
      <b>
        {items.length} step{items.length === 1 ? "" : "s"}
      </b>{" "}
      · biggest gaps first
    </>
  );
  // Collapsed preview: prioritized steps as severity-colored bars (tallest = top).
  const preview = (
    <MiniBars
      items={items.slice(0, 10).map((a, i, arr) => ({
        value: 1 - (i / Math.max(arr.length, 1)) * 0.65,
        color: verdictColor(a.severity),
        title: `${a.priority}. ${a.metric}${a.gapText ? ` (${a.gapText})` : ""}`,
      }))}
    />
  );
  return (
    <Collapsible
      title="Action plan"
      kicker="biggest gaps first"
      overview={overview}
      preview={preview}
      storageKey="cmp-action"
      className="span-2"
    >
      <p className="cmp-section-summary">
        Prioritized from the largest measured deviations — technique-suggestive,
        derived strictly from the numbers above (no fabrication).
      </p>
      <ol className="action-plan">
        {items.map((a) => (
          <li className={`action-item ${sevClass(a.severity)}`} key={a.id}>
            <span className="action-rank">{a.priority}</span>
            <div className="action-body">
              <div className="action-title">
                {a.metric}
                {a.gapText && <span className={`action-gap ${sevClass(a.severity)}`}>{a.gapText}</span>}
              </div>
              <p className="action-detail">{a.detail}</p>
            </div>
          </li>
        ))}
      </ol>
    </Collapsible>
  );
}

/* --------------------------------------------------------------- top-level */

/** Full reference-track comparison: score, highlights, gap dashboard, curve
 *  overlays, per-dimension diffs, timbre/stem (best-effort) and an action plan. */
export function ComparisonView({ comparison }: ComparisonViewProps) {
  const { matchScore, matchGrade, highlights, narrative, targetName, referenceName } =
    comparison;
  const color = scoreColor(matchScore);

  // Stereo + musical keep the compact legacy table (the richer cards cover the
  // loudness / spectrum / arrangement dimensions).
  const legacyExtras = comparison.sections.filter(
    (s) => s.id === "stereo" || s.id === "musical",
  );

  return (
    <div className="stack">
      <section className="narrative cmp-overview" aria-label="Comparison summary">
        <div className="narrative-kicker">
          <WaveIcon size={15} />
          <span>Reference comparison</span>
        </div>
        <div className="cmp-overview-head">
          <div
            className="cmp-score"
            style={{ borderColor: color, color }}
            title="Inferred 0–100 closeness to the reference"
          >
            <span className="cmp-score-num">{Math.round(matchScore)}</span>
            <span className="cmp-score-grade">{matchGrade}</span>
          </div>
          <div className="cmp-overview-text">
            <div className="cmp-ab">
              <span className="cmp-ab-target" title={targetName}>
                {targetName}
              </span>
              <span className="cmp-ab-vs">vs</span>
              <span className="cmp-ab-ref" title={referenceName}>
                {referenceName}
              </span>
            </div>
            <p className="narrative-body">{narrative}</p>
          </div>
        </div>

        {highlights.length > 0 && (
          <div className="cmp-highlights">
            {highlights.map((h) => (
              <span className={`cmp-chip ${sevClass(h.severity)}`} key={h.id}>
                <b>{h.label}</b>
                {h.deltaText ? ` ${h.deltaText}` : ` ${h.verdict}`}
              </span>
            ))}
          </div>
        )}
      </section>

      {/* Each comparison dimension is collapsible — collapsed it shows its
          one-line summary, so the diff reads calm at a glance. The gap dashboard
          stays open as the headline; the rest default closed. */}
      <CollapsibleGroup>
        <div className="section-toolbar">
          <ExpandCollapseAll />
        </div>

        {comparison.gapDashboard && comparison.gapDashboard.length > 0 && (
          <GapDashboard bars={comparison.gapDashboard} />
        )}

        {comparison.actionPlan && comparison.actionPlan.length > 0 && (
          <ActionPlan items={comparison.actionPlan} />
        )}

        {comparison.spectral && (
          <SpectralCompareCard
            spectral={comparison.spectral}
            targetName={targetName}
            referenceName={referenceName}
          />
        )}

        {comparison.dynamics && (
          <DynamicsCompareCard
            dynamics={comparison.dynamics}
            targetName={targetName}
            referenceName={referenceName}
          />
        )}

        {comparison.arrangement && (
          <ArrangementCompareCard
            arrangement={comparison.arrangement}
            targetName={targetName}
            referenceName={referenceName}
          />
        )}

        {comparison.timbre && <TimbreCompareCard timbre={comparison.timbre} />}

        {comparison.stems && <StemCompareCard stems={comparison.stems} />}

        {legacyExtras.length > 0 && (
          <div className="report-grid">
            {legacyExtras.map((section) => (
              <LegacySection section={section} key={section.id} />
            ))}
          </div>
        )}
      </CollapsibleGroup>
    </div>
  );
}
