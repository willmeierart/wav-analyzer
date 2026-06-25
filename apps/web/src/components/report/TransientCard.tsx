import type { Section, SectionLabel, TransientReport } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { MiniBars, MiniLevel } from "../previews";
import { GaugeIcon } from "../icons";
import { formatTime, round, scoreColor } from "../../lib/format";
import { sectionColor } from "../../lib/sections";

interface TransientCardProps {
  transient: TransientReport;
  sections: Section[];
  /** When the track is a reference, punch is shown as a neutral magnitude (not
   *  a good/bad verdict color) so it reads as a descriptive measurement only. */
  isReference?: boolean;
}

/** Track-level transient / drum-punch read with a per-section punch breakdown. */
export function TransientCard({ transient, sections, isReference = false }: TransientCardProps) {
  const punchPct = Math.max(0, Math.min(1, transient.punch)) * 100;
  // For references, color punch neutrally (it's a fingerprint, not a grade).
  const punchColor = isReference ? "var(--accent)" : scoreColor(punchPct);

  const labelFor = (index: number): SectionLabel =>
    sections.find((s) => s.index === index)?.label ?? "section";

  const overview = (
    <>
      <b>{Math.round(punchPct)}% punch</b>
      {transient.descriptor ? ` · ${transient.descriptor}` : ""}
    </>
  );

  // Collapsed preview: per-section punch bars (colored by section) when present,
  // else a single overall punch meter.
  const preview =
    transient.perSection.length > 0 ? (
      <MiniBars
        items={transient.perSection.map((ps) => ({
          value: Math.max(0, Math.min(1, ps.punch)),
          color: sectionColor(labelFor(ps.index)),
          title: `${labelFor(ps.index)}: ${Math.round(ps.punch * 100)}% punch`,
        }))}
      />
    ) : (
      <MiniLevel value={transient.punch} color={punchColor} caption={`${Math.round(punchPct)}%`} />
    );

  return (
    <Collapsible
      title="Transients & Punch"
      icon={<GaugeIcon />}
      kicker="dynamics · measured"
      overview={overview}
      preview={preview}
      storageKey="transient"
    >
      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Punch
      </div>
      <div className="subscore-head" style={{ gap: 12 }}>
        <div className="bar" style={{ flex: 1 }}>
          <span style={{ width: `${punchPct}%`, background: punchColor }} />
        </div>
        <span
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 13,
            minWidth: 48,
            textAlign: "right",
          }}
        >
          {Math.round(punchPct)}%
        </span>
      </div>
      {transient.descriptor && (
        <p className="muted" style={{ marginTop: 8 }}>
          {transient.descriptor}
        </p>
      )}

      <div className="metric-grid" style={{ marginTop: 14 }}>
        <Metric label="Crest" value={round(transient.crestDb)} unit="dB" />
        <Metric label="Attack" value={round(transient.attackMs)} unit="ms" />
        <Metric
          label="Transient Density"
          value={round(transient.transientDensity, 2)}
          unit="/s"
        />
      </div>

      {transient.perSection.length > 0 && (
        <>
          <div className="section-subtitle">Punch by section</div>
          <div className="stem-bands">
            {transient.perSection.map((ps) => {
              const label = labelFor(ps.index);
              const pct = Math.max(0, Math.min(1, ps.punch)) * 100;
              return (
                <div
                  className="stem-band"
                  key={ps.index}
                  title={`${label} · ${formatTime(ps.startSec)}–${formatTime(
                    ps.endSec,
                  )} · punch ${Math.round(pct)}% · crest ${round(ps.crestDb)} dB · ${
                    round(ps.transientDensity, 2)
                  }/s · ${ps.descriptor}`}
                >
                  <span className="stem-band-label">{label}</span>
                  <div className="bar" style={{ flex: 1 }}>
                    <span style={{ width: `${pct}%`, background: sectionColor(label) }} />
                  </div>
                  <span className="stem-band-val">{Math.round(pct)}%</span>
                </div>
              );
            })}
          </div>
        </>
      )}

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={transient.assessments} />
    </Collapsible>
  );
}
