import type { CSSProperties } from "react";
import { clamp } from "../lib/format";

/**
 * Tiny, STATIC mini-graphics for collapsed-section previews.
 *
 * Every component here is pure SVG / CSS derived from arrays the cards already
 * have — no React state, no requestAnimationFrame, no playhead-cursor wiring.
 * They give each collapsed tile an informative visual at a glance; the full
 * interactive charts still mount only when the section is expanded. SVGs use a
 * fixed viewBox with `preserveAspectRatio="none"` so they stretch to the tile
 * width, with `vectorEffect="non-scaling-stroke"` keeping strokes crisp.
 */

/* --------------------------------------------------------------- helpers -- */

function polyPoints(values: number[], w: number, h: number, pad = 3): string {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return "";
  let min = Infinity;
  let max = -Infinity;
  for (const v of finite) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1;
  const n = values.length;
  const usable = h - pad * 2;
  return values
    .map((v, i) => {
      const x = n <= 1 ? 0 : (i / (n - 1)) * w;
      const safe = Number.isFinite(v) ? v : min;
      const y = h - pad - ((safe - min) / range) * usable;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

/* ------------------------------------------------------------ sparkline -- */

export function Sparkline({
  values,
  color = "var(--accent)",
  fill = true,
}: {
  values: number[];
  color?: string;
  fill?: boolean;
}) {
  const W = 100;
  const H = 40;
  const pts = polyPoints(values, W, H);
  if (!pts) return null;
  return (
    <svg className="mini-svg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden>
      {fill && (
        <polygon points={`0,${H} ${pts} ${W},${H}`} fill={color} opacity={0.16} stroke="none" />
      )}
      <polyline
        points={pts}
        fill="none"
        stroke={color}
        strokeWidth={1.6}
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

/** Two normalized curves overlaid on a shared scale (e.g. yours vs reference). */
export function DualSparkline({
  a,
  b,
  colorA = "var(--accent)",
  colorB = "var(--text-faint)",
}: {
  a: number[];
  b: number[];
  colorA?: string;
  colorB?: string;
}) {
  const W = 100;
  const H = 40;
  // Normalize both curves against their COMBINED range so the overlay is honest.
  const all = [...a, ...b].filter((v) => Number.isFinite(v));
  if (all.length === 0) return null;
  const min = Math.min(...all);
  const max = Math.max(...all);
  const range = max - min || 1;
  const toPts = (vals: number[]) => {
    const n = vals.length;
    const pad = 3;
    const usable = H - pad * 2;
    return vals
      .map((v, i) => {
        const x = n <= 1 ? 0 : (i / (n - 1)) * W;
        const safe = Number.isFinite(v) ? v : min;
        const y = H - pad - ((safe - min) / range) * usable;
        return `${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");
  };
  return (
    <svg className="mini-svg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden>
      <polyline
        points={toPts(b)}
        fill="none"
        stroke={colorB}
        strokeWidth={1.4}
        strokeDasharray="3 2"
        vectorEffect="non-scaling-stroke"
      />
      <polyline
        points={toPts(a)}
        fill="none"
        stroke={colorA}
        strokeWidth={1.6}
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

/* ------------------------------------------------------------- mini bars -- */

export interface MiniBarItem {
  /** 0..1 fill height. */
  value: number;
  color?: string;
  title?: string;
}

/** A compact row of vertical bars (sub-scores, energy shares, component scores). */
export function MiniBars({ items }: { items: MiniBarItem[] }) {
  if (items.length === 0) return null;
  return (
    <div className="mini-bars">
      {items.map((it, i) => (
        <span className="mini-bar" key={i} title={it.title}>
          <span
            className="mini-bar-fill"
            style={{
              height: `${clamp(it.value, 0, 1) * 100}%`,
              background: it.color ?? "var(--accent)",
            }}
          />
        </span>
      ))}
    </div>
  );
}

/* --------------------------------------------------------- proportion bar -- */

export interface SegmentItem {
  /** Relative flex weight (e.g. section duration, energy share). */
  frac: number;
  color: string;
  title?: string;
}

/** A single horizontal bar split into proportional colored segments — a
 *  shrunk section timeline / stacked energy-share bar. */
export function MiniSegments({ segments }: { segments: SegmentItem[] }) {
  if (segments.length === 0) return null;
  return (
    <div className="mini-segments">
      {segments.map((s, i) => (
        <span
          className="mini-segment"
          key={i}
          title={s.title}
          style={{
            flexGrow: Math.max(s.frac, 0.0001),
            background: `linear-gradient(180deg, ${s.color}, ${s.color}aa)`,
          }}
        />
      ))}
    </div>
  );
}

/* ----------------------------------------------------------------- meter -- */

/** A horizontal track with a needle — phase correlation, tempo stability, etc. */
export function MiniMeter({
  value,
  min = -1,
  max = 1,
  color = "var(--accent)",
  center = false,
}: {
  value: number;
  min?: number;
  max?: number;
  color?: string;
  /** Draw a faint center tick (useful for a −1..1 correlation scale). */
  center?: boolean;
}) {
  const pct = ((clamp(value, min, max) - min) / (max - min || 1)) * 100;
  return (
    <div className="mini-meter">
      <span className="mini-meter-track" />
      {center && <span className="mini-meter-center" />}
      <span className="mini-meter-needle" style={{ left: `${pct}%`, background: color }} />
    </div>
  );
}

/** A single horizontal fill bar with an optional inline caption (match %, etc.). */
export function MiniLevel({
  value,
  color = "var(--accent)",
  caption,
}: {
  value: number;
  color?: string;
  caption?: string;
}) {
  return (
    <div className="mini-level">
      <span className="mini-level-track">
        <span
          className="mini-level-fill"
          style={{ width: `${clamp(value, 0, 1) * 100}%`, background: color }}
        />
      </span>
      {caption && <span className="mini-level-cap">{caption}</span>}
    </div>
  );
}

/* ------------------------------------------------------- diverging bars -- */

export interface DivergeItem {
  /** −1..1 signed, tolerance-normalized magnitude (negative = below center). */
  magnitude: number;
  color?: string;
  title?: string;
}

/** A row of bars growing up/down from a center axis — the gap dashboard preview. */
export function MiniDiverging({ items }: { items: DivergeItem[] }) {
  if (items.length === 0) return null;
  return (
    <div className="mini-diverge">
      <span className="mini-diverge-axis" />
      <div className="mini-diverge-cols">
        {items.map((it, i) => {
          const m = clamp(it.magnitude, -1, 1);
          const h = Math.abs(m) * 50;
          const up = m >= 0;
          const pos: CSSProperties = up ? { bottom: "50%" } : { top: "50%" };
          return (
            <span className="mini-diverge-col" key={i} title={it.title}>
              <span
                className="mini-diverge-fill"
                style={{ height: `${h}%`, background: it.color ?? "var(--accent)", ...pos }}
              />
            </span>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ score badge -- */

/** Grade + score chip used in the Quality / match previews. */
export function ScoreBadge({
  grade,
  score,
  color,
}: {
  grade: string;
  score: number;
  color: string;
}) {
  return (
    <span className="mini-badge" style={{ borderColor: color, color }}>
      <span className="mini-badge-score">{Math.round(score)}</span>
      <span className="mini-badge-grade">{grade}</span>
    </span>
  );
}
