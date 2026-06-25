import type { Assessment } from "@wav-analyzer/shared";
import { verdictColor } from "../lib/format";

interface BadgeProps {
  assessment: Pick<Assessment, "kind" | "confidence" | "verdict">;
  /** Hide the numeric % readout (used in tight rows). */
  compact?: boolean;
}

/**
 * Honesty badge: shows whether a value was directly *measured* or *inferred*
 * (heuristic), a confidence meter (0..1), and a verdict color dot.
 */
export function Badge({ assessment, compact = false }: BadgeProps) {
  const { kind, confidence, verdict } = assessment;
  const pct = Math.round(Math.max(0, Math.min(1, confidence)) * 100);
  const color = verdictColor(verdict);

  return (
    <span className={`badge ${kind}`} title={`${kind} · ${pct}% confidence · ${verdict}`}>
      <span className={`verdict-dot v-${verdict}`} />
      <span className="badge-kind">{kind}</span>
      <span className="conf-meter" aria-label={`${pct}% confidence`}>
        <span className="conf-fill" style={{ width: `${pct}%`, background: color }} />
      </span>
      {!compact && <span className="conf-pct">{pct}%</span>}
    </span>
  );
}
