import { useMemo } from "react";
import type { Section, SectionLabel, TransientReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { LineChart } from "../charts/LineChart";
import { Sparkline } from "../previews";
import { GaugeIcon } from "../icons";
import { formatTime, round } from "../../lib/format";
import { sectionColor, sectionDisplayLabel } from "../../lib/sections";
import { steppedSeries } from "../../lib/series";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface RhythmDensityCardProps {
  transient: TransientReport;
  sections: Section[];
}

/**
 * "Rhythmic density over time" — per-section transient density (onsets/sec)
 * across the arrangement, so the busy passages and the sparse breakdowns read at
 * a glance. Purely descriptive. Only renders when per-section transient data is
 * present (analysis version ≥ 4).
 */
export function RhythmDensityCard({ transient, sections }: RhythmDensityCardProps) {
  const { seek } = usePlaybackControls();
  const perSection = transient.perSection ?? [];

  const labelFor = (index: number): SectionLabel =>
    sections.find((s) => s.index === index)?.label ?? "section";

  const curve = useMemo(
    () => steppedSeries(perSection, (p) => p.transientDensity),
    [perSection],
  );

  if (perSection.length < 2) return null;

  const densities = perSection.map((p) => p.transientDensity).filter((v) => Number.isFinite(v));
  const lo = Math.min(...densities);
  const hi = Math.max(...densities);
  const span = hi - lo || 1;
  const busiest = perSection.reduce((a, b) => (b.transientDensity > a.transientDensity ? b : a));

  const overview = (
    <>
      <b>{round(transient.transientDensity, 1)}/s</b> avg · peaks {round(busiest.transientDensity, 1)}/s
    </>
  );

  const preview = <Sparkline values={perSection.map((p) => p.transientDensity)} color="var(--accent-2)" />;

  return (
    <Collapsible
      title="Rhythmic density over time"
      icon={<GaugeIcon />}
      kicker="rhythm · over time"
      overview={overview}
      preview={preview}
      storageKey="rhythm-density"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        Transient density (detected onsets per second) per section — a read on how busy
        the rhythm is as the arrangement moves. Busy passages climb; sparse intros and
        breakdowns drop. Descriptive only. Click to seek.
      </p>

      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Onsets per second
      </div>
      <div className="chart-frame">
        <LineChart series={curve} color="var(--accent-2)" unit="/s" cursor onSeek={seek} />
      </div>

      <div className="section-subtitle">By section</div>
      <div className="stem-bands">
        {perSection.map((p) => {
          const label = labelFor(p.index);
          const frac = (p.transientDensity - lo) / span;
          const pct = 10 + frac * 90;
          return (
            <button
              type="button"
              className="stem-band as-button"
              key={p.index}
              onClick={() => seek(p.startSec)}
              title={`${label} · ${formatTime(p.startSec)}–${formatTime(p.endSec)} · ${round(
                p.transientDensity,
                2,
              )} onsets/s · ${p.descriptor}`}
            >
              <span className="stem-band-label">{sectionDisplayLabel(label)}</span>
              <div className="bar" style={{ flex: 1 }}>
                <span style={{ width: `${pct}%`, background: sectionColor(label) }} />
              </div>
              <span className="stem-band-val">{round(p.transientDensity, 1)}/s</span>
            </button>
          );
        })}
      </div>
    </Collapsible>
  );
}
