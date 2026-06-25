import { useMemo } from "react";
import type { StoryReport, StorySection } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { LineChart } from "../charts/LineChart";
import { Sparkline } from "../previews";
import { formatTime } from "../../lib/format";
import { steppedSeries } from "../../lib/series";
import { usePlaybackControls } from "../../playback/PlaybackContext";
import {
  PlayheadCursorOverlay,
  useSeekFromContainer,
} from "../../playback/PlayheadCursor";

interface StemDensityCardProps {
  story: StoryReport;
}

/** Friendly active-stem name → lane color + canonical sort order. */
const STEM_STYLE: { match: RegExp; label: string; color: string; order: number }[] = [
  { match: /drum|perc|beat/i, label: "drums", color: "#ff5d6c", order: 0 },
  { match: /bass|sub/i, label: "bass", color: "#267aff", order: 1 },
  { match: /lead|vocal|melod|synth/i, label: "lead / vocal", color: "#34d99b", order: 2 },
  { match: /other|pad|chord|harm/i, label: "other", color: "#b07cff", order: 3 },
];

function stemStyle(name: string): { color: string; order: number } {
  const hit = STEM_STYLE.find((s) => s.match.test(name));
  return hit ? { color: hit.color, order: hit.order } : { color: "#7e8aa3", order: 9 };
}

/**
 * "Stem-density / arrangement curve" — active-stem count over time plus a
 * per-stem presence map, derived from the deep pass's stem-driven story
 * sections (`story.sections[].activeStems`). This is the literal "does the
 * arrangement evolve?" signal: it shows elements entering and dropping out
 * across the track. Descriptive only.
 */
export function StemDensityCard({ story }: StemDensityCardProps) {
  const { seek } = usePlaybackControls();
  const seekFromContainer = useSeekFromContainer();
  const sections = story.sections ?? [];

  const total = useMemo(
    () => Math.max(...sections.map((s) => s.endSec), 1) || 1,
    [sections],
  );

  // Distinct stems present anywhere, in a canonical order, for the lane map.
  const stemLanes = useMemo(() => {
    const seen = new Map<string, { name: string; color: string; order: number }>();
    for (const s of sections) {
      for (const name of s.activeStems ?? []) {
        if (!seen.has(name)) seen.set(name, { name, ...stemStyle(name) });
      }
    }
    return [...seen.values()].sort((a, b) => a.order - b.order || a.name.localeCompare(b.name));
  }, [sections]);

  const countCurve = useMemo(
    () => steppedSeries(sections, (s) => (s.activeStems?.length ?? 0)),
    [sections],
  );

  if (sections.length < 2 || stemLanes.length === 0) {
    return null;
  }

  const counts = sections.map((s) => s.activeStems?.length ?? 0);
  const peak = Math.max(...counts);
  const sparsest = sections.reduce((a, b) =>
    (b.activeStems?.length ?? 0) < (a.activeStems?.length ?? 0) ? b : a,
  );
  const fullest = sections.reduce((a, b) =>
    (b.activeStems?.length ?? 0) > (a.activeStems?.length ?? 0) ? b : a,
  );

  const overview = (
    <>
      <b>{stemLanes.length} stems</b> · {sparsest.activeStems?.length ?? 0}→{peak} active over time
    </>
  );

  const preview = <Sparkline values={counts} color="var(--accent)" />;

  const isActive = (section: StorySection, name: string) =>
    (section.activeStems ?? []).includes(name);

  return (
    <Collapsible
      variant="panel"
      title="Arrangement density over time"
      overview={overview}
      preview={preview}
      meta={<span className="chip">deep · stems</span>}
      storageKey="deep-stem-density"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        How many separated elements are playing as the track moves — the literal
        &ldquo;does the arrangement evolve?&rdquo; read. The lanes below show each stem
        entering and dropping out section by section. Click to seek.
      </p>

      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Active stem count
      </div>
      <div className="chart-frame">
        <LineChart
          series={countCurve}
          color="var(--accent)"
          yMin={0}
          yMax={stemLanes.length}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Stem presence map</div>
      <div
        className="stem-density-map seekable"
        onPointerDown={(e) => seekFromContainer(e, total)}
        title="Click to seek"
        style={{ position: "relative" }}
      >
        {stemLanes.map((lane) => (
          <div className="stem-density-row" key={lane.name}>
            <span className="stem-density-name" style={{ color: lane.color }}>
              {lane.name}
            </span>
            <div className="stem-density-lane">
              {sections.map((s) => {
                const widthPct = ((s.endSec - s.startSec) / total) * 100;
                const active = isActive(s, lane.name);
                return (
                  <span
                    key={s.index}
                    className={`stem-density-cell${active ? " active" : ""}`}
                    style={{
                      width: `${widthPct}%`,
                      background: active ? lane.color : undefined,
                    }}
                    title={`${lane.name} · ${active ? "active" : "silent"} · ${formatTime(
                      s.startSec,
                    )}–${formatTime(s.endSec)}`}
                  />
                );
              })}
            </div>
          </div>
        ))}
        <PlayheadCursorOverlay total={total} className="on-timeline" />
      </div>
      <div className="tl-axis">
        <span>0:00</span>
        <span>{formatTime(total / 2)}</span>
        <span>{formatTime(total)}</span>
      </div>

      <p className="muted" style={{ fontSize: "0.8rem" }}>
        Fullest arrangement in <b>{fullest.label}</b> @ {formatTime(fullest.startSec)} (
        {fullest.activeStems?.length ?? 0} stems); sparsest in <b>{sparsest.label}</b> @{" "}
        {formatTime(sparsest.startSec)} ({sparsest.activeStems?.length ?? 0}).
      </p>
    </Collapsible>
  );
}
