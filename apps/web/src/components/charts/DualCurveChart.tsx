import { useId, useMemo, useRef } from "react";
import type { TimeSeries } from "@wav-analyzer/shared";
import { usePlayheadFrames } from "../../playback/PlayheadCursor";

interface DualCurveChartProps {
  /** The user's own track (drawn solid, accent). */
  target: TimeSeries;
  /** The reference track (drawn dashed, muted). */
  reference: TimeSeries;
  height?: number;
  yMin?: number;
  yMax?: number;
  unit?: string;
  /**
   * Re-base each series' x onto 0..1 (fraction of its own length) so two
   * different-length tracks line up structurally. The backend already
   * normalizes the energy curves; short-term loudness curves are normalized
   * here. Default true.
   */
  normalizeX?: boolean;
  /**
   * Opt-in synced PLAYHEAD CURSOR. Maps the global playhead (the active = user's
   * track) to its progress fraction on the shared 0..1 x-axis. Only meaningful
   * on time-aligned overlays.
   */
  cursor?: boolean;
}

const W = 720;

const TARGET_COLOR = "var(--accent)";
const REF_COLOR = "var(--mid)";

/**
 * Two (time, value) curves overlaid on a shared, length-normalized x-axis — the
 * target mix (solid accent) against the reference (dashed). Used for the
 * short-term loudness and arrangement-energy comparison overlays. Mirrors
 * {@link LineChart}'s fixed-viewBox responsive SVG + single-driver playhead.
 */
export function DualCurveChart({
  target,
  reference,
  height = 130,
  yMin,
  yMax,
  unit,
  normalizeX = true,
  cursor = false,
}: DualCurveChartProps) {
  const gid = useId().replace(/:/g, "");
  const cursorRef = useRef<SVGLineElement>(null);

  const geom = useMemo(() => {
    const prep = (s: TimeSeries) => {
      const n = Math.min(s.times.length, s.values.length);
      if (n === 0) return null;
      const t0 = s.times[0];
      const t1 = s.times[n - 1];
      const span = t1 - t0 || 1;
      return { times: s.times, values: s.values, n, t0, span };
    };
    const t = prep(target);
    const r = prep(reference);
    if (!t && !r) return null;

    let lo = yMin ?? Infinity;
    let hi = yMax ?? -Infinity;
    if (yMin === undefined || yMax === undefined) {
      for (const s of [t, r]) {
        if (!s) continue;
        for (let i = 0; i < s.n; i++) {
          const v = s.values[i];
          if (!Number.isFinite(v)) continue;
          if (yMin === undefined && v < lo) lo = v;
          if (yMax === undefined && v > hi) hi = v;
        }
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

    const path = (s: ReturnType<typeof prep>) => {
      if (!s) return "";
      let d = "";
      for (let i = 0; i < s.n; i++) {
        const v = s.values[i];
        if (!Number.isFinite(v)) continue;
        const fx = normalizeX ? (s.times[i] - s.t0) / s.span : s.times[i];
        const x = fx * W;
        const y = height - ((v - lo) / ySpan) * height;
        d += `${d ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)} `;
      }
      return d;
    };

    return { targetPath: path(t), refPath: path(r), lo, hi };
  }, [target, reference, height, yMin, yMax, normalizeX]);

  // Cursor maps the active (target) track's progress fraction onto the 0..1 x.
  usePlayheadFrames((f) => {
    const el = cursorRef.current;
    if (!el || !geom) return;
    const visible = cursor && f.hasTrack && f.duration > 0 && (f.playing || f.time > 0.0001);
    if (!visible) {
      el.style.opacity = "0";
      return;
    }
    const frac = Math.min(1, Math.max(0, f.time / f.duration));
    const xx = frac * W;
    el.setAttribute("x1", xx.toFixed(2));
    el.setAttribute("x2", xx.toFixed(2));
    el.style.opacity = "1";
  });

  if (!geom) return <div className="muted">No data</div>;

  return (
    <svg
      className="chart"
      viewBox={`0 0 ${W} ${height}`}
      height={height}
      preserveAspectRatio="none"
      role="img"
    >
      <defs>
        <linearGradient id={`dg-${gid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={TARGET_COLOR} stopOpacity="0.28" />
          <stop offset="100%" stopColor={TARGET_COLOR} stopOpacity="0" />
        </linearGradient>
      </defs>

      {geom.refPath && (
        <path
          d={geom.refPath}
          fill="none"
          stroke={REF_COLOR}
          strokeWidth={1.6}
          strokeDasharray="5 4"
          vectorEffect="non-scaling-stroke"
          opacity={0.95}
        />
      )}
      {geom.targetPath && (
        <path
          d={geom.targetPath}
          fill="none"
          stroke={TARGET_COLOR}
          strokeWidth={1.8}
          vectorEffect="non-scaling-stroke"
        />
      )}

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
