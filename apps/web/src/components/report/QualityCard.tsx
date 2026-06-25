import type { QualityReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { MiniBars, ScoreBadge } from "../previews";
import { GaugeIcon } from "../icons";
import { scoreColor } from "../../lib/format";

interface QualityCardProps {
  quality: QualityReport;
  /** Collapsed by default unless the host opts this card open (it's the headline). */
  defaultOpen?: boolean;
}

/** Collapsed headline: grade + composite score, plus the strongest and weakest
 *  measured sub-scores (the takeaway, derived from the data the card receives). */
function qualityOverview(quality: QualityReport) {
  const score = Math.round(Math.max(0, Math.min(100, quality.overallScore)));
  const subs = [...quality.subscores].sort((a, b) => b.score - a.score);
  const best = subs[0];
  const worst = subs[subs.length - 1];
  const detail =
    best && worst && best.id !== worst.id ? (
      <>
        {" "}
        — strong {best.label.toLowerCase()}, watch {worst.label.toLowerCase()}
      </>
    ) : null;
  return (
    <>
      <b>
        {quality.grade} · {score}
      </b>
      {detail}
    </>
  );
}

const RING_SIZE = 132;
const STROKE = 11;
const RADIUS = (RING_SIZE - STROKE) / 2;
const CIRC = 2 * Math.PI * RADIUS;

/** Headline composite-score card with transparent, auditable sub-scores. */
export function QualityCard({ quality, defaultOpen = false }: QualityCardProps) {
  const { overallScore, grade, subscores, recommendations, assessments } = quality;
  const clamped = Math.max(0, Math.min(100, overallScore));
  const ringColor = scoreColor(clamped);
  const dash = (clamped / 100) * CIRC;

  // Collapsed preview: the grade/score badge + a tiny row of sub-score bars.
  const preview = (
    <div className="preview-row">
      <ScoreBadge grade={grade} score={clamped} color={ringColor} />
      <div className="mini-grow">
        <MiniBars
          items={subscores.map((s) => ({
            value: Math.max(0, Math.min(100, s.score)) / 100,
            color: scoreColor(s.score),
            title: `${s.label}: ${Math.round(s.score)}`,
          }))}
        />
      </div>
    </div>
  );

  return (
    <Collapsible
      title="Quality Score"
      icon={<GaugeIcon />}
      kicker="composite · inferred"
      overview={qualityOverview(quality)}
      preview={preview}
      defaultOpen={defaultOpen}
      storageKey="quality"
      className="quality-card"
    >
      <div className="quality-hero">
        <div className="score-ring">
          <svg width={RING_SIZE} height={RING_SIZE}>
            <circle
              cx={RING_SIZE / 2}
              cy={RING_SIZE / 2}
              r={RADIUS}
              fill="none"
              stroke="var(--surface-3)"
              strokeWidth={STROKE}
            />
            <circle
              cx={RING_SIZE / 2}
              cy={RING_SIZE / 2}
              r={RADIUS}
              fill="none"
              stroke={ringColor}
              strokeWidth={STROKE}
              strokeLinecap="round"
              strokeDasharray={`${dash} ${CIRC}`}
              transform={`rotate(-90 ${RING_SIZE / 2} ${RING_SIZE / 2})`}
              style={{ transition: "stroke-dasharray 0.6s ease" }}
            />
          </svg>
          <div className="ring-num">
            <span className="num" style={{ color: ringColor }}>
              {Math.round(clamped)}
            </span>
            <span className="grade">{grade}</span>
          </div>
        </div>

        <div className="quality-hero-text">
          <h3>Overall mixdown quality</h3>
          <p>
            A weighted blend of the measured sub-scores below. Every component is a
            documented function of objective measurements — expand each to audit the
            exact inputs.
          </p>
        </div>
      </div>

      <div className="section-subtitle">Sub-scores</div>
      {subscores.map((sub) => {
        const sc = Math.max(0, Math.min(100, sub.score));
        const color = scoreColor(sc);
        return (
          <div className="subscore" key={sub.id}>
            <div className="subscore-head">
              <span className="subscore-label">{sub.label}</span>
              <span className="subscore-weight">w {sub.weight.toFixed(2)}</span>
              <span className="subscore-score" style={{ color }}>
                {Math.round(sc)}
              </span>
            </div>
            <div className="bar">
              <span style={{ width: `${sc}%`, background: color }} />
            </div>
            {sub.detail && <div className="subscore-detail">{sub.detail}</div>}
            {sub.inputs.length > 0 && (
              <div className="subscore-inputs">
                {sub.inputs.map((inp, i) => (
                  <span className="input-pill" key={i}>
                    <b>{inp.label}</b>
                    {inp.value}
                  </span>
                ))}
              </div>
            )}
          </div>
        );
      })}

      {recommendations.length > 0 && (
        <>
          <div className="section-subtitle">Recommendations</div>
          <ul className="recommendations">
            {recommendations.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </>
      )}

      {assessments.length > 0 && (
        <>
          <div className="section-subtitle">Assessments</div>
          <AssessmentList assessments={assessments} />
        </>
      )}
    </Collapsible>
  );
}
