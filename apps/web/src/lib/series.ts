import type { TimeSeries } from "@wav-analyzer/shared";

/** A time span with a value — the minimal shape the section helpers need. */
export interface Span {
  startSec: number;
  endSec: number;
}

/**
 * Build a STAIR-STEP {@link TimeSeries} from per-span values: each span emits a
 * flat segment (two points at its start + end), so a line chart draws a held
 * level per section with vertical steps between them. Spans with a non-finite
 * value are skipped so gaps render honestly rather than as a slope to zero.
 */
export function steppedSeries<T extends Span>(
  spans: T[],
  valueOf: (span: T) => number,
): TimeSeries {
  const times: number[] = [];
  const values: number[] = [];
  for (const s of spans) {
    const v = valueOf(s);
    if (!Number.isFinite(v)) continue;
    times.push(s.startSec, s.endSec);
    values.push(v, v);
  }
  return { times, values };
}

/**
 * Mean of a {@link TimeSeries}' values whose sample time falls within
 * `[startSec, endSec)`. Returns `NaN` when the window holds no samples so
 * callers can skip empty sections rather than charting a misleading 0.
 */
export function curveMeanInRange(curve: TimeSeries, startSec: number, endSec: number): number {
  const { times, values } = curve;
  const n = Math.min(times.length, values.length);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < n; i++) {
    const t = times[i];
    if (t < startSec || t >= endSec) continue;
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    sum += v;
    count += 1;
  }
  return count > 0 ? sum / count : NaN;
}
