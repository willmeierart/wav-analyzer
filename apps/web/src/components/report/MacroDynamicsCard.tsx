import { useMemo } from "react";
import type { LoudnessReport, Section, StructureReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { MultiLineChart, ChartLegend, type NamedSeries } from "../charts/MultiLineChart";
import { Sparkline } from "../previews";
import { GaugeIcon } from "../icons";
import { formatTime, round } from "../../lib/format";
import { sectionColor, sectionDisplayLabel } from "../../lib/sections";
import { curveMeanInRange, steppedSeries } from "../../lib/series";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface MacroDynamicsCardProps {
  loudness: LoudnessReport;
  structure: StructureReport;
}

interface SectionLoudness {
  section: Section;
  meanLufs: number;
}

/**
 * "Macro-dynamic trajectory" — the per-section mean loudness arc across the
 * arrangement (short-term LUFS averaged within each section), so the energy
 * journey and the contrast between the loudest body and the deepest breakdown
 * read at a glance.
 *
 * INFORMATIONAL ONLY. This is NOT a grade lever and does not imply "more
 * dynamics = better": a relentless club tool and a dynamic storytelling mix are
 * both valid — this just shows the shape of the energy over time.
 */
export function MacroDynamicsCard({ loudness, structure }: MacroDynamicsCardProps) {
  const { seek } = usePlaybackControls();

  const perSection: SectionLoudness[] = useMemo(
    () =>
      (structure.sections ?? [])
        .map((section) => ({
          section,
          meanLufs: curveMeanInRange(loudness.shortTermCurve, section.startSec, section.endSec),
        }))
        .filter((s) => Number.isFinite(s.meanLufs)),
    [structure.sections, loudness.shortTermCurve],
  );

  const arc = useMemo(
    () => steppedSeries(perSection.map((s) => s.section), (sec) => {
      const hit = perSection.find((p) => p.section.index === sec.index);
      return hit ? hit.meanLufs : NaN;
    }),
    [perSection],
  );

  if (perSection.length < 2) return null;

  const loudest = perSection.reduce((a, b) => (b.meanLufs > a.meanLufs ? b : a));
  const quietest = perSection.reduce((a, b) => (b.meanLufs < a.meanLufs ? b : a));
  const contrastLu = loudest.meanLufs - quietest.meanLufs;

  const values = perSection.map((s) => s.meanLufs);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;

  const overview = (
    <>
      <b>{round(contrastLu, 1)} LU</b> body↔breakdown swing
    </>
  );

  const preview = <Sparkline values={values} color="var(--mid)" />;

  const series: NamedSeries[] = [
    {
      id: "short-term",
      label: "Short-term",
      color: "var(--text-mute)",
      series: loudness.shortTermCurve,
      dashed: true,
      width: 1.2,
    },
    {
      id: "section-arc",
      label: "Section mean",
      color: "var(--mid)",
      series: arc,
      fill: true,
      width: 2,
    },
  ];

  return (
    <Collapsible
      title="Macro-dynamic trajectory"
      icon={<GaugeIcon />}
      kicker="dynamics · over time"
      overview={overview}
      preview={preview}
      storageKey="macro-dynamics"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        The energy arc of the arrangement: each section&apos;s mean short-term loudness
        (the bold step line) over the raw short-term curve (faint). It shows{" "}
        <b>where the track lifts and pulls back</b> and how far the loudest body sits
        above the deepest breakdown. Click to seek.
      </p>
      <p className="muted" style={{ marginTop: 0, fontSize: "0.8rem" }}>
        Informational only — this is not graded. A wide swing reads as a dynamic,
        storytelling arrangement; a tight one reads as a sustained, club-focused tool.
        Neither is inherently &ldquo;better&rdquo;.
      </p>

      <ChartLegend
        items={[
          { label: "Section mean", color: "var(--mid)" },
          { label: "Short-term", color: "var(--text-mute)", dashed: true },
        ]}
      />
      <div className="chart-frame">
        <MultiLineChart
          series={series}
          unit="LUFS"
          refLines={[
            { value: loudest.meanLufs, color: "var(--good)", label: "body" },
            { value: quietest.meanLufs, color: "var(--accent)", label: "breakdown" },
          ]}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Per-section loudness</div>
      <div className="stem-bands">
        {perSection.map(({ section, meanLufs }) => {
          const frac = (meanLufs - lo) / span;
          const pct = 12 + frac * 88; // floor so the quietest still reads as a bar
          const label = sectionDisplayLabel(section.label, section.grooveVariant);
          const isBody = section.index === loudest.section.index;
          const isBreak = section.index === quietest.section.index;
          return (
            <button
              type="button"
              className="stem-band as-button"
              key={section.index}
              onClick={() => seek(section.startSec)}
              title={`${label} · ${formatTime(section.startSec)}–${formatTime(
                section.endSec,
              )} · ${round(meanLufs)} LUFS${isBody ? " · loudest body" : ""}${
                isBreak ? " · deepest breakdown" : ""
              }`}
            >
              <span className="stem-band-label">
                {label}
                {isBody && <span className="chip good">body</span>}
                {isBreak && <span className="chip accent">breakdown</span>}
              </span>
              <div className="bar" style={{ flex: 1 }}>
                <span style={{ width: `${pct}%`, background: sectionColor(section.label) }} />
              </div>
              <span className="stem-band-val">{round(meanLufs)}</span>
            </button>
          );
        })}
      </div>

      <p className="muted" style={{ fontSize: "0.8rem" }}>
        Loudest body <b>{sectionDisplayLabel(loudest.section.label, loudest.section.grooveVariant)}</b> @{" "}
        {formatTime(loudest.section.startSec)} ({round(loudest.meanLufs)} LUFS) sits{" "}
        {round(contrastLu, 1)} LU above the deepest moment in{" "}
        <b>{sectionDisplayLabel(quietest.section.label, quietest.section.grooveVariant)}</b> @{" "}
        {formatTime(quietest.section.startSec)} ({round(quietest.meanLufs)} LUFS).
      </p>
    </Collapsible>
  );
}
