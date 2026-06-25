import { useEffect, useMemo, useRef, useState } from "react";
import type { WaveformPeaks } from "@wav-analyzer/shared";
import { clamp } from "../../lib/format";
import {
  PlayheadCursorOverlay,
  useSeekFromContainer,
} from "../../playback/PlayheadCursor";

interface StemWaveformProps {
  waveform: WaveformPeaks;
  height?: number;
}

/**
 * Static, playback-free per-stem waveform. It mirrors the main
 * {@link WaveformCanvas} aesthetic — the same fixed-hue, stacked low/mid/high
 * band model so a stem reads with the identical visual language — but stays
 * lightweight (no offscreen caches, bloom, playhead, or playback wiring) since
 * up to four of these render at once inside the deep-analysis card.
 *
 *   LOW  / bass → electric BLUE  (drawn nearest the centre line)
 *   MID         → warm AMBER
 *   HIGH / air  → bright CYAN    (the outer "sparkle" tips)
 */
type RGB = readonly [number, number, number];
const BAND_LOW: RGB = [46, 120, 255];
const BAND_MID: RGB = [255, 168, 56];
const BAND_HIGH: RGB = [120, 232, 255];

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

function bandColor(rgb: RGB, brightness: number): string {
  const k = clamp01(brightness);
  return `rgb(${Math.round(rgb[0] * k)}, ${Math.round(rgb[1] * k)}, ${Math.round(
    rgb[2] * k,
  )})`;
}

export function StemWaveform({ waveform, height = 76 }: StemWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const seekFromContainer = useSeekFromContainer();
  // The stem lane shares the main track's time axis (0 → track duration).
  const total = waveform.durationSec || 0;

  // Amplitude + per-band normalization (same percentile approach as the main
  // canvas) so quiet stems still fill the strip and each band hits full hue.
  const gains = useMemo(() => {
    const peak = waveform.peak ?? [];
    const pct = (arr: number[], p: number, floor: number, cap: number) => {
      const n = arr.length;
      if (n === 0) return 1;
      const sorted = Float32Array.from(arr).sort();
      const v = sorted[Math.min(n - 1, Math.floor(n * p))] || sorted[n - 1] || 0;
      const g = v > floor ? 1 / v : 1;
      return clamp(g, 1, cap);
    };
    return {
      amp: pct(peak, 0.995, 0.0001, 1e6),
      low: pct(waveform.low ?? [], 0.99, 0.02, 7),
      mid: pct(waveform.mid ?? [], 0.99, 0.02, 7),
      high: pct(waveform.high ?? [], 0.99, 0.02, 7),
    };
  }, [waveform]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r) setWidth(Math.floor(r.width));
    });
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0) return;
    const peak = waveform.peak ?? [];
    if (peak.length === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const Wd = Math.floor(width * dpr);
    const Hd = Math.floor(height * dpr);
    canvas.width = Wd;
    canvas.height = Hd;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Background gradient consistent with the main waveform module.
    const bg = ctx.createLinearGradient(0, 0, 0, Hd);
    bg.addColorStop(0, "#0c1019");
    bg.addColorStop(0.5, "#06080e");
    bg.addColorStop(1, "#0c1019");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, Wd, Hd);

    const cols = waveform.columns || peak.length;
    const low = waveform.low ?? [];
    const mid = waveform.mid ?? [];
    const high = waveform.high ?? [];
    const midD = Hd / 2;
    const maxBar = Hd / 2 - 3 * dpr;
    const minH = Math.max(1, dpr * 0.6);
    const ampCurve = 0.62;

    const LOW_EMPH = 1.2;
    const MID_EMPH = 1.0;
    const HIGH_EMPH = 1.25;

    for (let x = 0; x < Wd; x++) {
      const fA = (x / Wd) * cols;
      const fB = ((x + 1) / Wd) * cols;
      let pk = 0;
      let lo = 0;
      let md = 0;
      let hi = 0;
      const cA = clamp(Math.floor(fA), 0, cols - 1);
      const cB = clamp(Math.max(cA + 1, Math.ceil(fB)), cA + 1, cols);
      for (let c = cA; c < cB; c++) {
        if (peak[c] > pk) pk = peak[c];
        if ((low[c] ?? 0) > lo) lo = low[c];
        if ((mid[c] ?? 0) > md) md = mid[c];
        if ((high[c] ?? 0) > hi) hi = high[c];
      }
      if (pk <= 0) continue;

      const nLo = clamp01(lo * gains.low);
      const nMd = clamp01(md * gains.mid);
      const nHi = clamp01(hi * gains.high);
      const eLo = Math.pow(nLo, 1.25) * LOW_EMPH;
      const eMd = Math.pow(nMd, 1.25) * MID_EMPH;
      const eHi = Math.pow(nHi, 1.25) * HIGH_EMPH;
      const eSum = eLo + eMd + eHi;
      const sLo = eSum > 0 ? eLo / eSum : 1;
      const sMd = eSum > 0 ? eMd / eSum : 0;

      const amp = Math.pow(clamp01(pk * gains.amp), ampCurve);
      const barH = Math.max(minH, amp * maxBar);
      const lowH = sLo * barH;
      const midH = (sLo + sMd) * barH;
      const bright = 0.62 + 0.32 * amp;

      // LOW (blue) — innermost.
      ctx.fillStyle = bandColor(BAND_LOW, bright);
      ctx.fillRect(x, midD - lowH, 1, lowH);
      ctx.fillRect(x, midD, 1, lowH);
      // MID (amber).
      if (midH - lowH > 0) {
        ctx.fillStyle = bandColor(BAND_MID, bright);
        ctx.fillRect(x, midD - midH, 1, midH - lowH);
        ctx.fillRect(x, midD + lowH, 1, midH - lowH);
      }
      // HIGH (cyan) — outer tips.
      if (barH - midH > 0) {
        ctx.fillStyle = bandColor(BAND_HIGH, bright);
        ctx.fillRect(x, midD - barH, 1, barH - midH);
        ctx.fillRect(x, midD + midH, 1, barH - midH);
      }
    }

    // Centre seam to match the main module.
    ctx.fillStyle = "rgba(255,255,255,0.16)";
    ctx.fillRect(0, Math.round(midD) - 0, Wd, Math.max(1, dpr * 0.5));
  }, [waveform, width, height, gains]);

  return (
    <div
      className={`stem-wave${total > 0 ? " seekable" : ""}`}
      ref={wrapRef}
      onPointerDown={total > 0 ? (e) => seekFromContainer(e, total) : undefined}
      title={total > 0 ? "Click to seek" : undefined}
    >
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height }}
        aria-hidden
      />
      <PlayheadCursorOverlay total={total} className="on-stem" />
    </div>
  );
}
