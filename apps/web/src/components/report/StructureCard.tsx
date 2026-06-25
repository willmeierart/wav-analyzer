import type { CSSProperties } from "react";
import type { StructureReport, Transition, TransitionKind } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { LineChart, type LineMarker } from "../charts/LineChart";
import { MiniSegments } from "../previews";
import { StructureIcon } from "../icons";
import { sectionColor, sectionDisplayLabel } from "../../lib/sections";
import { formatTime } from "../../lib/format";
import { usePlaybackControls } from "../../playback/PlaybackContext";
import {
  PlayheadCursorOverlay,
  useSeekFromContainer,
} from "../../playback/PlayheadCursor";

interface StructureCardProps {
  structure: StructureReport;
}

/** Transition kind → overlay color + short glyph for the timeline pins. */
const TRANSITION_STYLE: Record<TransitionKind, { color: string; glyph: string }> = {
  drop: { color: "var(--bad)", glyph: "●" },
  lift: { color: "var(--warn)", glyph: "↗" },
  build: { color: "var(--warn)", glyph: "▲" },
};

export function StructureCard({ structure }: StructureCardProps) {
  const total = structure.durationSec || 1;
  const { seek } = usePlaybackControls();
  const seekFromContainer = useSeekFromContainer();

  // Drops are TRANSITION MOMENTS, not sections. Prefer the richer `transitions`
  // array (time + kind + confidence); fall back to the legacy `drops` list.
  const transitions: Transition[] =
    structure.transitions && structure.transitions.length > 0
      ? structure.transitions
      : structure.drops.map((t) => ({ timeSec: t, kind: "drop" as const, confidence: 0.5 }));
  const dropMoments = transitions.filter((t) => t.kind !== "build");

  const transitionMarkers: LineMarker[] = transitions.map((t) => ({
    time: t.timeSec,
    color: TRANSITION_STYLE[t.kind]?.color ?? "var(--bad)",
    label: t.kind,
  }));
  const buildMarkers: LineMarker[] = structure.builds.map((t) => ({
    time: t,
    color: "var(--warn)",
    label: "build",
  }));
  const energyMarkers = [...buildMarkers, ...transitionMarkers];

  const overview = (
    <>
      <b>
        {structure.sections.length} section{structure.sections.length === 1 ? "" : "s"}
      </b>
      {structure.form ? ` · ${structure.form}` : ""}
    </>
  );

  // Collapsed preview: a shrunk colored section timeline (the key visual).
  const preview = (
    <MiniSegments
      segments={structure.sections.map((s) => ({
        frac: Math.max(s.endSec - s.startSec, 0.0001),
        color: sectionColor(s.label),
        title: `${sectionDisplayLabel(s.label, s.grooveVariant)} · ${formatTime(
          s.startSec,
        )}–${formatTime(s.endSec)}`,
      }))}
    />
  );

  return (
    <Collapsible
      title="Arrangement"
      icon={<StructureIcon />}
      kicker="structure · measured"
      overview={overview}
      preview={preview}
      storageKey="structure"
    >
      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Timeline
      </div>
      <div
        className="timeline-wrap seekable"
        onPointerDown={(e) => seekFromContainer(e, total)}
        title="Click to seek"
      >
        <div className="timeline">
          {structure.sections.map((s) => {
            const widthPct = ((s.endSec - s.startSec) / total) * 100;
            const color = sectionColor(s.label);
            const dyn = s.dynamics ? ` · ${s.dynamics}` : "";
            const display = sectionDisplayLabel(s.label, s.grooveVariant);
            // The A/B groove split is inferred from self-similarity — surface
            // its confidence subtly (tooltip) so the variant never reads as a
            // hard measurement.
            const grooveConf =
              s.grooveVariant && typeof s.grooveConfidence === "number"
                ? ` · groove ${s.grooveVariant} ~${Math.round(s.grooveConfidence * 100)}%`
                : "";
            return (
              <div
                key={s.index}
                className="tl-seg"
                style={{
                  width: `${widthPct}%`,
                  background: `linear-gradient(180deg, ${color}cc, ${color}77)`,
                }}
                title={`${display}${dyn} · ${formatTime(s.startSec)}–${formatTime(
                  s.endSec,
                )} · ${Math.round(s.confidence * 100)}% · ${s.energyDb.toFixed(
                  1,
                )} dB${grooveConf}`}
              >
                <span className="tl-conf">{Math.round(s.confidence * 100)}%</span>
                {widthPct > 6 && (
                  <span className="tl-seg-text">
                    <span className="tl-label">{display}</span>
                    {widthPct > 13 && s.dynamics && (
                      <span className="tl-dyn">{s.dynamics}</span>
                    )}
                  </span>
                )}
              </div>
            );
          })}
        </div>
        {dropMoments.map((t, i) => {
          const st = TRANSITION_STYLE[t.kind] ?? TRANSITION_STYLE.drop;
          const leftPct = Math.min(100, Math.max(0, (t.timeSec / total) * 100));
          return (
            <div
              key={`tr-${i}`}
              className="tl-transition"
              style={{ left: `${leftPct}%`, "--tr-color": st.color } as CSSProperties}
              title={`${t.kind} · ${formatTime(t.timeSec)} · ${Math.round(
                t.confidence * 100,
              )}% confidence`}
            >
              <span className="tl-transition-flag">
                {st.glyph} {t.kind}
              </span>
            </div>
          );
        })}
        <PlayheadCursorOverlay total={total} className="on-timeline" />
      </div>
      <div className="tl-axis">
        <span>0:00</span>
        <span>{formatTime(total / 2)}</span>
        <span>{formatTime(total)}</span>
      </div>

      <div className="section-subtitle">Form</div>
      <div className="form-string">{structure.form}</div>

      {(dropMoments.length > 0 || structure.builds.length > 0) && (
        <>
          <div className="section-subtitle">Transitions &amp; builds</div>
          <div className="marker-row">
            {structure.builds.map((t, i) => (
              <span className="marker build" key={`b-${i}`}>
                ▲ build {formatTime(t)}
              </span>
            ))}
            {dropMoments.map((t, i) => (
              <span className={`marker ${t.kind}`} key={`d-${i}`}>
                {TRANSITION_STYLE[t.kind]?.glyph ?? "●"} {t.kind} {formatTime(t.timeSec)} ·{" "}
                {Math.round(t.confidence * 100)}%
              </span>
            ))}
          </div>
        </>
      )}

      <div className="section-subtitle">Energy</div>
      <div className="chart-frame">
        <LineChart
          series={structure.energyCurve}
          color="var(--mid)"
          unit="dB"
          markers={energyMarkers}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Spectral novelty</div>
      <div className="chart-frame">
        <LineChart
          series={structure.noveltyCurve}
          color="var(--accent)"
          fill={false}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={structure.assessments} />
    </Collapsible>
  );
}
