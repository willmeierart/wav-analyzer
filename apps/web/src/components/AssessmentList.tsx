import type { Assessment } from "@wav-analyzer/shared";
import { Badge } from "./Badge";
import { verdictText } from "../lib/format";

interface AssessmentListProps {
  assessments: Assessment[];
}

/** Renders a list of assessed observations, each with value, context, badge. */
export function AssessmentList({ assessments }: AssessmentListProps) {
  if (assessments.length === 0) {
    return <p className="muted flush">No assessments reported.</p>;
  }

  return (
    <div className="assess-list">
      {assessments.map((a) => (
        <div className="assess-row" key={a.id}>
          <div className="assess-main">
            <span className="assess-label">{a.label}</span>
            <span className={`assess-value ${verdictText(a.verdict)}`}>{a.value}</span>
          </div>
          <Badge assessment={a} />
          {(a.reference || a.detail) && (
            <div className="assess-meta">
              {a.reference && <span className="assess-ref">{a.reference}</span>}
            </div>
          )}
          {a.detail && <div className="assess-detail">{a.detail}</div>}
        </div>
      ))}
    </div>
  );
}
