import { useMemo } from "react";
import type { StereoReport } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { MultiLineChart, ChartLegend, type NamedSeries } from "../charts/MultiLineChart";
import type { LineMarker } from "../charts/LineChart";
import { Sparkline } from "../previews";
import { StereoIcon } from "../icons";
import { formatTime } from "../../lib/format";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface BandStereoCardProps {
  stereo: StereoReport;
}

/** low → blue, mid → orange, high → pale (mirrors the waveform band palette). */
const BAND_STYLE: Record<string, { label: string; color: string }> = {
  low: { label: "Low", color: "#267aff" },
  mid: { label: "Mid", color: "#ff9628" },
  high: { label: "High", color: "#cfd8ff" },
};

// Mirror the analyzer's mono-safe fail edge for the LOW band (calibration §7:
// dips below 0.5 are flagged as a real low-end phase hazard).
const MONO_SAFE_EDGE = 0.5;

function bandStyle(band: string): { label: string; color: string } {
  return BAND_STYLE[band] ?? { label: band, color: "var(--accent)" };
}

/**
 * Cluster a dense list of dip timestamps into contiguous MOMENTS. The analyzer
 * emits one timestamp per 0.1 s window, so a single phasey passage shows up as
 * dozens of adjacent times; merging anything within `gapSec` collapses those
 * into the handful of real moments a human cares about.
 */
function clusterDips(times: number[], gapSec = 1.5): { start: number; end: number; mid: number }[] {
  const sorted = [...times].filter((t) => Number.isFinite(t)).sort((a, b) => a - b);
  const clusters: { start: number; end: number; mid: number }[] = [];
  for (const t of sorted) {
    const last = clusters[clusters.length - 1];
    if (last && t - last.end <= gapSec) {
      last.end = t;
      last.mid = (last.start + last.end) / 2;
    } else {
      clusters.push({ start: t, end: t, mid: t });
    }
  }
  return clusters;
}

/**
 * "Per-band stereo over time" — low/mid/high phase-correlation and width curves
 * across the arrangement, with the low-band mono-safety dips flagged. INFORMATIONAL:
 * it shows WHERE the low end (or any band) drifts out of mono compatibility, not a
 * grade. Only renders when the additive `bandCorrelationCurves` are present.
 */
export function BandStereoCard({ stereo }: BandStereoCardProps) {
  const { seek } = usePlaybackControls();
  const bands = stereo.bandCorrelationCurves ?? [];

  const dipClusters = useMemo(
    () => clusterDips(stereo.lowCorrDipTimes ?? []),
    [stereo.lowCorrDipTimes],
  );

  const corrSeries: NamedSeries[] = useMemo(
    () =>
      bands.map((b) => {
        const st = bandStyle(b.band);
        return {
          id: `corr-${b.band}`,
          label: st.label,
          color: st.color,
          series: b.correlation,
          width: b.band === "low" ? 2 : 1.5,
        };
      }),
    [bands],
  );

  const widthSeries: NamedSeries[] = useMemo(
    () =>
      bands.map((b) => {
        const st = bandStyle(b.band);
        return { id: `w-${b.band}`, label: st.label, color: st.color, series: b.width, width: 1.6 };
      }),
    [bands],
  );

  if (bands.length === 0) return null;

  const lowBand = bands.find((b) => b.band === "low");

  // Cap the rendered dip flags so a very phasey track doesn't paint a forest of
  // markers; the overview still reports the true total moment count.
  const dipMarkers: LineMarker[] = dipClusters
    .slice(0, 16)
    .map((c) => ({ time: c.mid, color: "var(--bad)", label: "mono dip" }));

  const monoSafe = dipClusters.length === 0;
  const overview = monoSafe ? (
    <>
      <b>low end mono-safe</b> across the arrangement
    </>
  ) : (
    <>
      <b>
        {dipClusters.length} low-end phase {dipClusters.length === 1 ? "dip" : "dips"}
      </b>{" "}
      · first @ {formatTime(dipClusters[0].start)}
    </>
  );

  const preview = lowBand ? (
    <Sparkline values={lowBand.correlation.values} color={BAND_STYLE.low.color} fill={false} />
  ) : undefined;

  const legend = bands.map((b) => ({ label: bandStyle(b.band).label, color: bandStyle(b.band).color }));

  return (
    <Collapsible
      title="Stereo by band over time"
      icon={<StereoIcon />}
      kicker="stereo · over time"
      overview={overview}
      preview={preview}
      storageKey="band-stereo"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        How each band&apos;s phase correlation and width evolve across the track. The{" "}
        <b>low band</b> should hug the top (≈ mono) for a translatable, club-safe low
        end; the mids and highs can open up. Dashed flags mark moments where the low
        band dips below the mono-safe edge ({MONO_SAFE_EDGE.toFixed(1)}). Click to seek.
      </p>

      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Correlation by band <span className="muted">(+1 = mono, 0 = wide, &lt; 0 = out of phase)</span>
      </div>
      <ChartLegend items={legend} />
      <div className="chart-frame">
        <MultiLineChart
          series={corrSeries}
          yMin={-1}
          yMax={1}
          refLines={[
            { value: MONO_SAFE_EDGE, color: "var(--warn)", label: "mono-safe" },
            { value: 0, color: "var(--text-mute)" },
          ]}
          markers={dipMarkers}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Width index by band</div>
      <ChartLegend items={legend} />
      <div className="chart-frame">
        <MultiLineChart series={widthSeries} yMin={0} cursor onSeek={seek} />
      </div>

      {!monoSafe && (
        <>
          <div className="section-subtitle">Low-end mono-safety flags</div>
          <p className="muted" style={{ marginTop: 0, fontSize: "0.8rem" }}>
            Moments where the sub/bass band drifts out of mono compatibility — check these
            for destructive low-frequency phase (a real translation hazard on club / mono
            systems). Informational, not part of the grade.
          </p>
          <div className="marker-row">
            {dipClusters.slice(0, 24).map((c, i) => (
              <button
                type="button"
                className="marker drop"
                key={`dip-${i}`}
                onClick={() => seek(c.start)}
                title="Click to seek to this low-end phase dip"
              >
                ● {formatTime(c.start)}
                {c.end - c.start > 0.3 ? `–${formatTime(c.end)}` : ""}
              </button>
            ))}
            {dipClusters.length > 24 && (
              <span className="muted">+{dipClusters.length - 24} more</span>
            )}
          </div>
        </>
      )}
    </Collapsible>
  );
}
