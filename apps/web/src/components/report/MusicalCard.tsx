import type { MusicalReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { MiniLevel } from "../previews";
import { MusicIcon } from "../icons";
import { round, scoreColor } from "../../lib/format";

interface MusicalCardProps {
  musical: MusicalReport;
}

/** Collapsed headline: tempo + key + time signature — the musical fingerprint. */
function musicalOverview(musical: MusicalReport) {
  return (
    <>
      <b>{round(musical.bpm)} BPM</b> · {musical.key} {musical.scale === "minor" ? "min" : "maj"} ·{" "}
      {musical.timeSignature}/4
    </>
  );
}

export function MusicalCard({ musical }: MusicalCardProps) {
  const stabilityPct = Math.max(0, Math.min(1, musical.tempoStability)) * 100;

  // Collapsed preview: a beat-grid tick strip (downbeats accented every 4) plus
  // a tempo-stability bar.
  const preview = (
    <div className="preview-row">
      <div className="beat-grid" aria-hidden>
        {Array.from({ length: 18 }).map((_, i) => (
          <span
            key={i}
            className="beat-tick"
            style={{ background: i % 4 === 0 ? "var(--accent)" : "var(--text-faint)" }}
          />
        ))}
      </div>
      <div className="mini-grow">
        <MiniLevel
          value={stabilityPct / 100}
          color={scoreColor(stabilityPct)}
          caption={`${Math.round(stabilityPct)}% steady`}
        />
      </div>
    </div>
  );

  return (
    <Collapsible
      title="Tempo & Key"
      icon={<MusicIcon />}
      kicker="musical · measured"
      overview={musicalOverview(musical)}
      preview={preview}
      storageKey="musical"
    >
      <div className="musical-hero">
        <div className="big-stat">
          <div className="bs-value">
            {round(musical.bpm)}
            <small> BPM</small>
          </div>
          <div className="bs-label">tempo</div>
        </div>
        <div className="big-stat">
          <div className="bs-value">
            {musical.key}
            <small> {musical.scale === "minor" ? "min" : "maj"}</small>
          </div>
          <div className="bs-label">key · {musical.keyNotation}</div>
        </div>
        <div className="big-stat highlight">
          <div className="bs-value">{musical.camelot}</div>
          <div className="bs-label">camelot</div>
        </div>
        <div className="big-stat">
          <div className="bs-value">{musical.openKey}</div>
          <div className="bs-label">open key</div>
        </div>
      </div>

      <div className="section-subtitle">Tempo stability</div>
      <div className="subscore-head" style={{ gap: 12 }}>
        <div className="bar" style={{ flex: 1 }}>
          <span style={{ width: `${stabilityPct}%`, background: scoreColor(stabilityPct) }} />
        </div>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, minWidth: 48, textAlign: "right" }}>
          {Math.round(stabilityPct)}%
        </span>
      </div>
      <p className="muted" style={{ marginTop: 8 }}>
        {stabilityPct > 85
          ? "Tightly programmed / quantized beat grid."
          : stabilityPct > 60
            ? "Mostly steady tempo with minor drift."
            : "Loose or variable tempo — live or rubato feel."}
      </p>

      <div className="metric-grid" style={{ marginTop: 14 }}>
        <div className="metric">
          <span className="metric-label">Time Signature</span>
          <span className="metric-value">{musical.timeSignature}/4</span>
        </div>
        {musical.timeSignatureConfidence != null && (
          <div className="metric">
            <span className="metric-label">Time Sig Conf.</span>
            <span className="metric-value">
              {Math.round(musical.timeSignatureConfidence * 100)}%
            </span>
          </div>
        )}
        {musical.bars != null && (
          <div className="metric">
            <span className="metric-label">Bars</span>
            <span className="metric-value">{musical.bars}</span>
          </div>
        )}
        <div className="metric">
          <span className="metric-label">Beats</span>
          <span className="metric-value">{musical.beats.length}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Downbeats</span>
          <span className="metric-value">{musical.downbeats.length}</span>
        </div>
        {musical.downbeatConfidence != null && (
          <div className="metric">
            <span className="metric-label">Downbeat Conf.</span>
            <span className="metric-value">
              {Math.round(musical.downbeatConfidence * 100)}%
            </span>
          </div>
        )}
        <div className="metric">
          <span className="metric-label">BPM Conf.</span>
          <span className="metric-value">{Math.round(musical.bpmConfidence * 100)}%</span>
        </div>
        <div className="metric">
          <span className="metric-label">Key Conf.</span>
          <span className="metric-value">{Math.round(musical.keyConfidence * 100)}%</span>
        </div>
      </div>

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={musical.assessments} />
    </Collapsible>
  );
}
