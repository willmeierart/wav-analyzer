import type { CSSProperties } from "react";
import type { StorySection, StoryReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { MiniSegments } from "../previews";
import { formatTime } from "../../lib/format";
import { sectionDisplayLabel } from "../../lib/sections";
import {
  PlayheadCursorOverlay,
  useSeekFromContainer,
} from "../../playback/PlayheadCursor";

interface StoryReportViewProps {
  story: StoryReport;
}

/** Event kind → accent color + short glyph for the timeline pins. */
const EVENT_STYLE: Record<string, { color: string; glyph: string }> = {
  drop: { color: "#ff5d6c", glyph: "●" },
  breakdown: { color: "#3f7bff", glyph: "▽" },
  build: { color: "#ffb23e", glyph: "▲" },
  lift: { color: "#ffb23e", glyph: "↗" },
  pullback: { color: "#7e8aa3", glyph: "↘" },
  entrance: { color: "#34d99b", glyph: "+" },
  exit: { color: "#ff8a3e", glyph: "−" },
  widen: { color: "#7c5cff", glyph: "↔" },
  narrow: { color: "#7c5cff", glyph: "><" },
  intro: { color: "#6b7488", glyph: "◖" },
  outro: { color: "#6b7488", glyph: "◗" },
};

function eventStyle(kind: string): { color: string; glyph: string } {
  return EVENT_STYLE[kind] ?? { color: "#5b6580", glyph: "•" };
}

function sectionTone(label: string): string {
  const l = label.toLowerCase();
  if (l.includes("groove")) return "#e0567a";
  if (l.includes("drop")) return "#ff5d6c";
  if (l.includes("break")) return "#3f7bff";
  if (l.includes("build")) return "#ffb23e";
  if (l.includes("intro")) return "#6b7488";
  if (l.includes("outro")) return "#6b7488";
  if (l.includes("chorus")) return "#34d99b";
  if (l.includes("verse")) return "#7c5cff";
  return "#5b6580";
}

/**
 * Stem-driven track story: the prose journey, a labeled section timeline
 * (the one-line `form`), and a visual timeline of timestamped events. Honestly
 * flags whether the prose was LLM-rewritten and surfaces the caveat.
 */
export function StoryReportView({ story }: StoryReportViewProps) {
  const seekFromContainer = useSeekFromContainer();
  const total =
    Math.max(
      ...story.sections.map((s) => s.endSec),
      ...story.timeline.map((e) => e.timeSec),
      1,
    ) || 1;

  // Drops are TRANSITION MOMENTS overlaid on the timeline, not blocks. Prefer
  // the dedicated `transitions` array; fall back to drop-kind timeline events.
  const transitions =
    story.transitions && story.transitions.length > 0
      ? story.transitions
      : story.timeline.filter((e) => e.kind === "drop");

  const overview = (
    <>
      <b>
        {story.sections.length} section{story.sections.length === 1 ? "" : "s"}
      </b>
      {story.form ? ` · ${story.form}` : ""}
    </>
  );
  const meta = (
    <span className={`chip ${story.llmUsed ? "accent" : ""}`}>
      {story.llmUsed ? "AI-rephrased" : "deterministic draft"}
    </span>
  );

  // Collapsed preview: a shrunk colored section timeline of the story.
  const preview =
    story.sections.length > 0 ? (
      <MiniSegments
        segments={story.sections.map((s) => ({
          frac: Math.max(s.endSec - s.startSec, 0.0001),
          color: sectionTone(s.label),
          title: `${sectionDisplayLabel(s.label, s.grooveVariant)} · ${formatTime(
            s.startSec,
          )}–${formatTime(s.endSec)}`,
        }))}
      />
    ) : undefined;

  return (
    <Collapsible
      variant="panel"
      title="Track story"
      overview={overview}
      preview={preview}
      meta={meta}
      storageKey="deep-story"
    >
      <p className="story-journey">{story.journey}</p>

      {story.form && (
        <>
          <div className="section-subtitle">Form</div>
          <div className="form-string">{story.form}</div>
        </>
      )}

      {story.sections.length > 0 && (
        <>
          <div className="section-subtitle">Sections</div>
          <div
            className="timeline-wrap seekable"
            onPointerDown={(e) => seekFromContainer(e, total)}
            title="Click to seek"
          >
            <div className="timeline">
              {story.sections.map((s) => {
                const widthPct = ((s.endSec - s.startSec) / total) * 100;
                const color = sectionTone(s.label);
                const display = sectionDisplayLabel(s.label, s.grooveVariant);
                return (
                  <div
                    key={s.index}
                    className="tl-seg"
                    style={{
                      width: `${widthPct}%`,
                      background: `linear-gradient(180deg, ${color}cc, ${color}77)`,
                    }}
                    title={`${display} · ${formatTime(s.startSec)}–${formatTime(
                      s.endSec,
                    )} · ${s.descriptor}`}
                  >
                    {widthPct > 7 && (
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
            {transitions.map((t, i) => {
              const leftPct = Math.min(100, Math.max(0, (t.timeSec / total) * 100));
              return (
                <div
                  key={`tr-${i}`}
                  className="tl-transition"
                  style={{ left: `${leftPct}%`, "--tr-color": "#ff5d6c" } as CSSProperties}
                  title={`${t.kind} · ${t.time} · ${t.text}`}
                >
                  <span className="tl-transition-flag">● {t.kind}</span>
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

          <div className="story-sections">
            {story.sections.map((s: StorySection) => (
              <div className="story-section" key={s.index}>
                <span
                  className="story-section-dot"
                  style={{ background: sectionTone(s.label) }}
                />
                <span className="story-section-label">
                  {sectionDisplayLabel(s.label, s.grooveVariant)}
                </span>
                {s.grooveVariant && typeof s.grooveConfidence === "number" && (
                  <span
                    className="chip"
                    title="Inferred A/B groove distinction (self-similarity)"
                  >
                    inferred ~{Math.round(s.grooveConfidence * 100)}%
                  </span>
                )}
                {s.dynamics && <span className="chip">{s.dynamics}</span>}
                <span className="story-section-time">
                  {formatTime(s.startSec)}–{formatTime(s.endSec)}
                </span>
                <div className="story-section-stems">
                  {s.activeStems.map((st) => (
                    <span className="chip" key={st}>
                      {st}
                    </span>
                  ))}
                </div>
                <span className="story-section-desc">{s.descriptor}</span>
              </div>
            ))}
          </div>
        </>
      )}

      {story.timeline.length > 0 && (
        <>
          <div className="section-subtitle">Journey events</div>
          <div className="story-events">
            {story.timeline.map((e, i) => {
              const st = eventStyle(e.kind);
              return (
                <div className="story-event" key={`${e.timeSec}-${i}`}>
                  <span className="story-event-time">{e.time}</span>
                  <span
                    className="story-event-pin"
                    style={{ color: st.color, borderColor: st.color }}
                  >
                    {st.glyph}
                  </span>
                  <span className="story-event-kind" style={{ color: st.color }}>
                    {e.kind}
                  </span>
                  <span className="story-event-text">{e.text}</span>
                </div>
              );
            })}
          </div>
        </>
      )}

      {story.caveat && <p className="deep-caveat">{story.caveat}</p>}
    </Collapsible>
  );
}
