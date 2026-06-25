import type { CohesionReport } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { MiniBars, MiniLevel } from "../previews";
import { round } from "../../lib/format";

interface CohesionReportViewProps {
  cohesion: CohesionReport;
}

// Cohesion measures internal CONSISTENCY, not quality — so it is deliberately
// rendered in a single neutral hue. A red→green (scoreColor) ramp would falsely
// imply "higher = better", which is exactly the misreading the caveat warns
// against. The number is a steadiness index; the descriptor/caveat name what it
// actually means.
const NEUTRAL = "var(--accent)";

/**
 * Inferred, DESCRIPTIVE "glue" read. This is explicitly NOT a quality verdict —
 * it reports how consistent the track is with itself. The caveat + a neutral
 * (non-traffic-light) palette keep the number from ever reading as a grade.
 * Components, jitter measures and the one-word descriptor accompany it.
 */
export function CohesionReportView({ cohesion }: CohesionReportViewProps) {
  const score = Math.max(0, Math.min(100, cohesion.score));

  const overview = (
    <>
      <b>{Math.round(score)}/100</b>
      {cohesion.descriptor ? ` · ${cohesion.descriptor}` : ""}
    </>
  );

  // Collapsed preview: neutral component-score bars (or the overall score bar).
  const preview =
    cohesion.components.length > 0 ? (
      <MiniBars
        items={cohesion.components.map((c) => ({
          value: Math.max(0, Math.min(100, c.score)) / 100,
          color: NEUTRAL,
          title: `${c.label}: ${Math.round(c.score)}`,
        }))}
      />
    ) : (
      <MiniLevel value={score / 100} color={NEUTRAL} caption={`${Math.round(score)}/100`} />
    );

  return (
    <Collapsible
      variant="panel"
      title="Cohesion"
      overview={overview}
      preview={preview}
      meta={<span className="chip">consistency · not a quality verdict</span>}
      storageKey="deep-cohesion"
    >
      <p className="muted" style={{ margin: "0 0 4px" }}>
        How consistent the track is with itself — higher just means steadier, not
        better.
      </p>

      <div className="cohesion-hero">
        <div className="cohesion-score">
          <span className="cohesion-num" style={{ color: NEUTRAL }}>
            {Math.round(score)}
          </span>
          <span className="cohesion-of">/ 100</span>
        </div>
        <div className="cohesion-hero-text">
          <div className="cohesion-descriptor" style={{ color: NEUTRAL }}>
            {cohesion.descriptor}
          </div>
          <div className="cohesion-conf">
            confidence {Math.round(cohesion.confidence * 100)}%
          </div>
        </div>
      </div>

      <div className="deep-caveat strong">{cohesion.caveat}</div>

      {cohesion.components.length > 0 && (
        <>
          <div className="section-subtitle">Components</div>
          <div className="stack" style={{ gap: 9 }}>
            {cohesion.components.map((c) => {
              const cs = Math.max(0, Math.min(100, c.score));
              return (
                <div className="subscore" key={c.id}>
                  <div className="subscore-head">
                    <span className="subscore-label">{c.label}</span>
                    <span className="subscore-score" style={{ color: NEUTRAL }}>
                      {Math.round(cs)}
                    </span>
                  </div>
                  <div className="bar">
                    <span style={{ width: `${cs}%`, background: NEUTRAL }} />
                  </div>
                  {c.detail && <div className="subscore-detail">{c.detail}</div>}
                </div>
              );
            })}
          </div>
        </>
      )}

      <div className="section-subtitle">Movement (lower = steadier)</div>
      <div className="metric-grid">
        <Metric label="Band coupling" value={round(cohesion.bandCoupling, 2)} />
        <Metric label="Tonal jitter" value={round(cohesion.tonalJitterOct, 2)} unit="oct" />
        <Metric label="Level jitter" value={round(cohesion.levelJitterDb, 2)} unit="dB" />
        <Metric label="Width jitter" value={round(cohesion.widthJitter, 2)} />
      </div>
    </Collapsible>
  );
}
