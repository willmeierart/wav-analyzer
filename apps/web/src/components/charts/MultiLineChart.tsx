import { useId, useMemo, useRef, type PointerEvent as ReactPointerEvent } from "react";
import type { TimeSeries } from "@wav-analyzer/shared";
import { usePlayheadFrames } from "../../playback/PlayheadCursor";
import type { LineMarker } from "./LineChart";

/** One named curve on a shared (real-time) x-axis. */
export interface NamedSeries {
  id: string;
  label: string;
  color: string;
  series: TimeSeries;
  /** Draw dashed (e.g. a faint context curve behind bolder ones). */
  dashed?: boolean;
  /** Light gradient area under this curve. */
  fill?: boolean;
  /** Relative stroke weight (default 1.6). */
  width?: number;
}

interface MultiLineChartProps {
  series: NamedSeries[];
  height?: number;
  /** Force a y-domain; otherwise inferred from all series + refLines. */
  yMin?: number;
  yMax?: number;
  refLines?: { value: number; color?: string; label?: string }[];
  markers?: LineMarker[];
  unit?: string;
  /**
   * Opt-in synced PLAYHEAD CURSOR. Only enable on charts whose x-axis is TIME.
   * Maps the global playhead into the shared (absolute-seconds) time domain.
   */
  cursor?: boolean;
  /** When set, the chart becomes click-to-seek (maps click x → a time). */
  onSeek?: (time: number) => void;
}

const W = 720; // virtual viewbox width; SVG scales responsively

/**
 * Responsive multi-series line chart for several (time, value) curves that share
 * one real-time x-axis (e.g. low/mid/high band correlation, a section-mean arc
 * overlaid on the short-term curve). Mirrors {@link LineChart}'s fixed-viewBox
 * responsive SVG + single-driver imperative playhead so it stays consistent with
 * the rest of the report's time-aligned visualizations.
 */
export function MultiLineChart({
  series,
  height = 130,
  yMin,
  yMax,
  refLines = [],
  markers = [],
  unit,
  cursor = false,
  onSeek,
}: MultiLineChartProps) {
  const gid = useId().replace(/:/g, "");
  const cursorRef = useRef<SVGLineElement>(null);

  const geom = useMemo(() => {
    const prepared = series
      .map((s) => {
        const n = Math.min(s.series.times.length, s.series.values.length);
        return { def: s, times: s.series.times, values: s.series.values, n };
      })
      .filter((s) => s.n > 0);
    if (prepared.length === 0) return null;

    let t0 = Infinity;
    let t1 = -Infinity;
    for (const s of prepared) {
      if (s.times[0] < t0) t0 = s.times[0];
      if (s.times[s.n - 1] > t1) t1 = s.times[s.n - 1];
    }
    if (!Number.isFinite(t0) || !Number.isFinite(t1)) return null;
    const tSpan = t1 - t0 || 1;

    let lo = yMin ?? Infinity;
    let hi = yMax ?? -Infinity;
    if (yMin === undefined || yMax === undefined) {
      for (const s of prepared) {
        for (let i = 0; i < s.n; i++) {
          const v = s.values[i];
          if (!Number.isFinite(v)) continue;
          if (yMin === undefined && v < lo) lo = v;
          if (yMax === undefined && v > hi) hi = v;
        }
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

    const paths = prepared.map((s) => {
      let line = "";
      for (let i = 0; i < s.n; i++) {
        const v = s.values[i];
        if (!Number.isFinite(v)) continue;
        line += `${line ? "L" : "M"}${x(s.times[i]).toFixed(2)} ${y(v).toFixed(2)} `;
      }
      const area = line
        ? `${line}L${x(s.times[s.n - 1]).toFixed(2)} ${height} L${x(s.times[0]).toFixed(2)} ${height} Z`
        : "";
      return { def: s.def, line, area };
    });

    return { x, y, paths, lo, hi, t0, t1 };
  }, [series, height, yMin, yMax, refLines]);

  // Synced playhead: position the cursor line imperatively each frame (no React
  // state), mapping the global playhead into the shared time domain. Hooks must
  // run unconditionally, so this no-ops when disabled / off-range / no data.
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

  if (!geom) return <div className="muted">No data</div>;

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
        {geom.paths.map((p) => (
          <linearGradient key={p.def.id} id={`mg-${gid}-${p.def.id}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={p.def.color} stopOpacity="0.3" />
            <stop offset="100%" stopColor={p.def.color} stopOpacity="0" />
          </linearGradient>
        ))}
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

      {geom.paths.map((p) =>
        p.def.fill && p.area ? (
          <path key={`area-${p.def.id}`} d={p.area} fill={`url(#mg-${gid}-${p.def.id})`} />
        ) : null,
      )}
      {geom.paths.map((p) => (
        <path
          key={`line-${p.def.id}`}
          d={p.line}
          fill="none"
          stroke={p.def.color}
          strokeWidth={p.def.width ?? 1.6}
          strokeDasharray={p.def.dashed ? "5 4" : undefined}
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
          opacity={p.def.dashed ? 0.85 : 1}
        />
      ))}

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

/** Compact color-keyed legend row for the multi-line charts. */
export function ChartLegend({ items }: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="chart-legend">
      {items.map((it) => (
        <span className="chart-legend-item" key={it.label}>
          <span
            className="chart-legend-sw"
            style={{
              background: it.dashed
                ? `repeating-linear-gradient(90deg, ${it.color} 0 4px, transparent 4px 7px)`
                : it.color,
            }}
          />
          {it.label}
        </span>
      ))}
    </div>
  );
}
