import { useId, useMemo, useRef, type PointerEvent as ReactPointerEvent } from "react";
import type { TimeSeries } from "@wav-analyzer/shared";
import { usePlayheadFrames } from "../../playback/PlayheadCursor";

export interface LineMarker {
  time: number;
  color: string;
  label?: string;
}

interface LineChartProps {
  series: TimeSeries;
  height?: number;
  color?: string;
  fill?: boolean;
  /** Force a y-domain; otherwise inferred from data. */
  yMin?: number;
  yMax?: number;
  /** Horizontal reference lines, e.g. a loudness target. */
  refLines?: { value: number; color?: string; label?: string }[];
  /** Vertical event markers (drops / builds). */
  markers?: LineMarker[];
  unit?: string;
  /**
   * Opt-in synced PLAYHEAD CURSOR. Only enable on charts whose x-axis is TIME
   * (energy / novelty / loudness / correlation), never on non-temporal charts.
   * The cursor maps the global playhead to this series' own time domain.
   */
  cursor?: boolean;
  /** When set, the chart becomes click-to-seek: maps the click x to a time. */
  onSeek?: (time: number) => void;
}

const W = 720; // virtual viewbox width; SVG scales responsively

/**
 * Compact responsive line chart for (time, value) series. Renders into a fixed
 * viewBox and scales to the container width via CSS, so it stays crisp.
 */
export function LineChart({
  series,
  height = 120,
  color = "var(--accent)",
  fill = true,
  yMin,
  yMax,
  refLines = [],
  markers = [],
  unit,
  cursor = false,
  onSeek,
}: LineChartProps) {
  const gid = useId().replace(/:/g, "");
  const cursorRef = useRef<SVGLineElement>(null);

  const geom = useMemo(() => {
    const { times, values } = series;
    const n = Math.min(times.length, values.length);
    if (n === 0) {
      return null;
    }
    const t0 = times[0];
    const t1 = times[n - 1];
    const tSpan = t1 - t0 || 1;

    let lo = yMin ?? Infinity;
    let hi = yMax ?? -Infinity;
    if (yMin === undefined || yMax === undefined) {
      for (let i = 0; i < n; i++) {
        const v = values[i];
        if (!Number.isFinite(v)) continue;
        if (yMin === undefined && v < lo) lo = v;
        if (yMax === undefined && v > hi) hi = v;
      }
      for (const r of refLines) {
        if (yMin === undefined && r.value < lo) lo = r.value;
        if (yMax === undefined && r.value > hi) hi = r.value;
      }
    }
    if (!Number.isFinite(lo)) lo = 0;
    if (!Number.isFinite(hi)) hi = 1;
    if (hi - lo < 1e-6) {
      hi += 1;
      lo -= 1;
    }
    const pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
    const ySpan = hi - lo;

    const x = (t: number) => ((t - t0) / tSpan) * W;
    const y = (v: number) => height - ((v - lo) / ySpan) * height;

    let line = "";
    for (let i = 0; i < n; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) continue;
      line += `${line ? "L" : "M"}${x(times[i]).toFixed(2)} ${y(v).toFixed(2)} `;
    }
    const area = line
      ? `${line}L${x(t1).toFixed(2)} ${height} L${x(t0).toFixed(2)} ${height} Z`
      : "";

    return { x, y, line, area, lo, hi, t0, t1 };
  }, [series, height, yMin, yMax, refLines]);

  // Synced playhead: position the cursor line imperatively each frame (no React
  // state), mapping the global playhead into THIS series' own time domain. Hooks
  // must run unconditionally, so this is a no-op when the cursor is disabled or
  // the playhead falls outside the charted range.
  usePlayheadFrames((f) => {
    const el = cursorRef.current;
    if (!el || !geom) return;
    const visible = cursor && f.hasTrack && (f.playing || f.time > 0.0001);
    if (!visible) {
      el.style.opacity = "0";
      return;
    }
    const xx = geom.x(f.time);
    if (xx < 0 || xx > W) {
      el.style.opacity = "0";
      return;
    }
    el.setAttribute("x1", xx.toFixed(2));
    el.setAttribute("x2", xx.toFixed(2));
    el.style.opacity = "1";
  });

  const seekFromPointer = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (!onSeek || !geom) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const frac = (e.clientX - rect.left) / rect.width;
    const clampedFrac = frac < 0 ? 0 : frac > 1 ? 1 : frac;
    onSeek(geom.t0 + clampedFrac * (geom.t1 - geom.t0));
  };

  if (!geom) {
    return <div className="muted">No data</div>;
  }

  return (
    <svg
      className={`chart${onSeek ? " seekable" : ""}`}
      viewBox={`0 0 ${W} ${height}`}
      height={height}
      preserveAspectRatio="none"
      role="img"
      onPointerDown={onSeek ? seekFromPointer : undefined}
    >
      <defs>
        <linearGradient id={`g-${gid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.35" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>

      {refLines.map((r, i) => {
        const yy = geom.y(r.value);
        return (
          <g key={`ref-${i}`}>
            <line
              x1={0}
              x2={W}
              y1={yy}
              y2={yy}
              stroke={r.color ?? "var(--text-mute)"}
              strokeWidth={1}
              strokeDasharray="4 4"
              opacity={0.6}
            />
            {r.label && (
              <text x={6} y={yy - 4} fill={r.color ?? "var(--text-faint)"} fontSize={11} fontFamily="var(--font-mono)">
                {r.label}
              </text>
            )}
          </g>
        );
      })}

      {fill && geom.area && <path d={geom.area} fill={`url(#g-${gid})`} />}
      <path d={geom.line} fill="none" stroke={color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" />

      {markers.map((m, i) => {
        const xx = geom.x(m.time);
        if (xx < 0 || xx > W) return null;
        return (
          <line
            key={`mk-${i}`}
            x1={xx}
            x2={xx}
            y1={0}
            y2={height}
            stroke={m.color}
            strokeWidth={1.5}
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
            opacity={0.85}
          />
        );
      })}

      {cursor && (
        <line
          ref={cursorRef}
          className="chart-cursor"
          x1={0}
          x2={0}
          y1={0}
          y2={height}
          vectorEffect="non-scaling-stroke"
          style={{ opacity: 0 }}
        />
      )}

      <text x={6} y={14} fill="var(--text-mute)" fontSize={11} fontFamily="var(--font-mono)">
        {geom.hi.toFixed(1)}
        {unit ? ` ${unit}` : ""}
      </text>
      <text x={6} y={height - 6} fill="var(--text-mute)" fontSize={11} fontFamily="var(--font-mono)">
        {geom.lo.toFixed(1)}
      </text>
    </svg>
  );
}
