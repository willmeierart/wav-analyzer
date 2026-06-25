import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type StructureReport,
  type WaveformPeaks,
} from "@wav-analyzer/shared";
import { PlayIcon, PauseIcon, PlusIcon, MinusIcon } from "./icons";
import { formatTimeMs, clamp } from "../lib/format";
import { sectionColor, hexToRgba } from "../lib/sections";
import {
  usePlaybackControls,
  usePlaybackState,
  usePlaybackTime,
  type PlaybackTrack,
} from "../playback/PlaybackContext";

interface WaveformCanvasProps {
  waveform: WaveformPeaks;
  structure: StructureReport;
  /** The playback track this waveform represents. Clicking binds it active. */
  track: PlaybackTrack;
  /** "full" = detail card (zoom + transport); "compact" = bottom player. */
  variant?: "full" | "compact";
}

const MIN_ZOOM = 1;
const MAX_ZOOM = 200;

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * Rekordbox / Mixed-In-Key-style MULTI-BAND colour model.
 *
 * The previous model collapsed each column to a SINGLE hue chosen by whichever
 * band dominated a low↔high "spectral tilt". On a bass-heavy track that hue is
 * always warm, so the mid/high content was rendered invisible — the whole
 * waveform read as a wall of orange even though the track is full of highs.
 *
 * This model instead gives each band a FIXED, vivid, distinctive colour and
 * STACKS the three bands as layered sub-regions of every bar, sized by that
 * band's per-column energy share. Because the bands are stacked rather than
 * averaged, a column with strong highs ALWAYS shows its high colour — even
 * when the bass is also strong — and the blend never washes out to grey/white.
 *
 *   LOW  / bass → electric BLUE  (the foundation, drawn nearest the centre)
 *   MID         → warm AMBER     (drawn in the middle of the bar)
 *   HIGH / air  → bright CYAN    (drawn at the outer tips — the "sparkle")
 */
type RGB = readonly [number, number, number];
const BAND_LOW: RGB = [46, 120, 255]; // electric blue — bass / sub
const BAND_MID: RGB = [255, 168, 56]; // warm amber/orange — mids
const BAND_HIGH: RGB = [120, 232, 255]; // bright cyan — highs / air

/**
 * Turn a fixed band colour into an "rgb(...)" string at a given brightness
 * (scales toward black, preserving hue against the dark background) with an
 * optional blend toward white (reserved for loud high transients so the cyan
 * tips can sparkle without ever turning the whole waveform white).
 */
function bandColor(rgb: RGB, brightness: number, white = 0): string {
  const w = clamp01(white);
  const k = clamp01(brightness);
  const r = (rgb[0] + (255 - rgb[0]) * w) * k;
  const g = (rgb[1] + (255 - rgb[1]) * w) * k;
  const b = (rgb[2] + (255 - rgb[2]) * w) * k;
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

/** Trace a rounded-rectangle path (handles for chips / playhead). */
function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = Math.max(0, Math.min(r, h / 2, w / 2));
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

/** A pleasant time-grid step (seconds) for the current visible duration. */
function niceTimeStep(visibleDur: number): number {
  const target = visibleDur / 8; // aim for ~8 gridlines across the view
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
  for (const s of steps) if (s >= target) return s;
  return 3600;
}

function mmss(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

/** Light 5-tap smoothing of an amplitude envelope (glossy, transient-safe). */
function smoothEnvelope(src: Float32Array): Float32Array {
  const n = src.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = src[i - 2 < 0 ? 0 : i - 2];
    const b = src[i - 1 < 0 ? 0 : i - 1];
    const c = src[i];
    const d = src[i + 1 >= n ? n - 1 : i + 1];
    const e = src[i + 2 >= n ? n - 1 : i + 2];
    // Weighted [1,2,3,2,1]/9 — mild, so transients widen slightly but survive.
    out[i] = (a + 2 * b + 3 * c + 2 * d + e) / 9;
  }
  return out;
}

export function WaveformCanvas({
  waveform,
  structure,
  track,
  variant = "full",
}: WaveformCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  const controls = usePlaybackControls();
  const playback = usePlaybackState();
  const engineTime = usePlaybackTime();

  const compact = variant === "compact";
  const height = compact ? 64 : 264;

  // This waveform is "live" only when it represents the active engine track;
  // otherwise it renders statically with no playhead and clicking re-selects it.
  const isActive = playback.track?.id === track.id;
  const isPlaying = isActive && playback.isPlaying;
  const ready = isActive && playback.status === "ready";
  const audioError = isActive && playback.status === "error" ? playback.error : null;
  const currentTime = isActive ? engineTime : 0;

  const duration = waveform.durationSec || structure.durationSec || playback.duration || 1;

  // Amplitude normalization: scale so the loudest column nearly fills the
  // height. A high percentile (not the absolute max) keeps a single transient
  // spike from crushing the rest of the track.
  const ampGain = useMemo(() => {
    const peak = waveform.peak;
    const n = peak.length;
    if (n === 0) return 1;
    const sorted = Float32Array.from(peak).sort();
    const p = sorted[Math.min(n - 1, Math.floor(n * 0.995))] || sorted[n - 1] || 0;
    return p > 0.0001 ? 1 / p : 1;
  }, [waveform]);

  // Per-band normalization so each band reaches full intensity on its own loud
  // moments (highs are naturally quieter than lows). Capped so near-silent
  // bands aren't amplified into noise.
  const bandGains = useMemo(() => {
    const gainFor = (arr: number[]) => {
      const n = arr.length;
      if (n === 0) return 1;
      const sorted = Float32Array.from(arr).sort();
      const p = sorted[Math.min(n - 1, Math.floor(n * 0.99))] || sorted[n - 1] || 0;
      const g = p > 0.02 ? 1 / p : 1;
      return clamp(g, 1, 7);
    };
    return {
      low: gainFor(waveform.low),
      mid: gainFor(waveform.mid),
      high: gainFor(waveform.high),
    };
  }, [waveform]);

  // ---- view state ---------------------------------------------------------
  const [zoom, setZoom] = useState(1);
  const [viewStart, setViewStart] = useState(0); // seconds at left edge
  const [size, setSize] = useState({ w: 0, h: height });

  // pointer-gesture bookkeeping (click vs drag)
  const pointerDownRef = useRef(false);
  const movedRef = useRef(false);
  const downXRef = useRef(0);

  // hover highlight (full view only): fraction 0..1 across the canvas, or null.
  const [hoverFrac, setHoverFrac] = useState<number | null>(null);

  // reset the view when a fresh waveform arrives
  useEffect(() => {
    setZoom(1);
    setViewStart(0);
  }, [waveform]);

  // ---- responsive sizing --------------------------------------------------
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r) setSize({ w: Math.floor(r.width), h: height });
    });
    ro.observe(el);
    setSize({ w: el.clientWidth, h: height });
    return () => ro.disconnect();
  }, [height]);

  // ---- zoom / scroll interactions -----------------------------------------
  const visibleDur = duration / zoom;

  const clampStart = useCallback(
    (start: number, z: number) => clamp(start, 0, Math.max(0, duration - duration / z)),
    [duration],
  );

  const applyZoom = useCallback(
    (factor: number, anchorTime: number) => {
      setZoom((prevZoom) => {
        const next = clamp(prevZoom * factor, MIN_ZOOM, MAX_ZOOM);
        setViewStart((prevStart) => {
          const prevVis = duration / prevZoom;
          const anchorFrac = (anchorTime - prevStart) / prevVis;
          const nextVis = duration / next;
          return clampStart(anchorTime - anchorFrac * nextVis, next);
        });
        return next;
      });
    },
    [duration, clampStart],
  );

  // Native (non-passive) wheel listener so we can preventDefault — only the
  // full detail view is zoomable; the compact player bar is not.
  useEffect(() => {
    if (compact) return;
    const el = canvasRef.current;
    if (!el) return;
    const handler = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const frac = (e.clientX - rect.left) / rect.width;
      const anchorTime = viewStart + frac * visibleDur;
      if (e.shiftKey) {
        setViewStart((s) => clampStart(s + (e.deltaY / rect.width) * visibleDur, zoom));
      } else {
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        applyZoom(factor, anchorTime);
      }
    };
    el.addEventListener("wheel", handler, { passive: false });
    return () => el.removeEventListener("wheel", handler);
  }, [compact, applyZoom, clampStart, viewStart, visibleDur, zoom]);

  const timeAtClientX = useCallback(
    (clientX: number) => {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return 0;
      const frac = clamp((clientX - rect.left) / rect.width, 0, 1);
      return clamp(viewStart + frac * visibleDur, 0, duration);
    },
    [viewStart, visibleDur, duration],
  );

  // ---- pointer: click-to-(seek/play) + drag-to-scrub → GLOBAL engine ------
  const onPointerDown = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      // Bind this waveform's track as the active engine track first.
      if (!isActive) {
        controls.setTrack(track, { autoPlay: false });
        return;
      }
      pointerDownRef.current = true;
      movedRef.current = false;
      downXRef.current = e.clientX;
      controls.beginScrub();
      controls.scrubTo(timeAtClientX(e.clientX));
    },
    [isActive, controls, track, timeAtClientX],
  );

  const onPointerMove = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      if (rect.width > 0) {
        setHoverFrac(clamp((e.clientX - rect.left) / rect.width, 0, 1));
      }
      if (!pointerDownRef.current) return;
      if (Math.abs(e.clientX - downXRef.current) > 4) movedRef.current = true;
      controls.scrubTo(timeAtClientX(e.clientX));
    },
    [controls, timeAtClientX],
  );

  const onPointerLeave = useCallback(() => setHoverFrac(null), []);

  const onPointerUp = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.currentTarget.releasePointerCapture(e.pointerId);
      if (!pointerDownRef.current) return;
      pointerDownRef.current = false;
      const t = timeAtClientX(e.clientX);
      // A drag resumes only if it was playing; a click plays from that point.
      if (movedRef.current) controls.endScrub(t);
      else controls.seek(t);
    },
    [controls, timeAtClientX],
  );

  const onPointerCancel = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!pointerDownRef.current) return;
      pointerDownRef.current = false;
      controls.endScrub(timeAtClientX(e.clientX));
    },
    [controls, timeAtClientX],
  );

  const onTogglePlay = useCallback(() => {
    if (!isActive) {
      controls.setTrack(track, { autoPlay: true });
    } else {
      controls.toggle();
    }
  }, [isActive, controls, track]);

  // auto-follow the playhead when it scrolls out of view (zoomed-in detail)
  useEffect(() => {
    if (!isPlaying || compact) return;
    if (currentTime < viewStart || currentTime > viewStart + visibleDur) {
      setViewStart(clampStart(currentTime - visibleDur * 0.15, zoom));
    }
  }, [currentTime, isPlaying, compact, viewStart, visibleDur, zoom, clampStart]);

  // ---- offscreen caches for the expensive STATIC render -------------------
  // The costly part of this visual — sampling thousands of columns, the stacked
  // multi-band bars, the per-bar sheen, and the layered neon-bloom blur — is
  // rendered ONCE into device-resolution offscreen canvases and only rebuilt
  // when a *static* input changes (data / size / zoom / scroll). Each animation
  // frame we merely blit those caches and paint the cheap dynamic layer (the
  // played-vs-unplayed clip, the playhead, hover, and a specular sweep). No
  // blur / bloom ever runs per frame, so playback stays a flat 60fps.
  const underRef = useRef<HTMLCanvasElement | null>(null); // bg + grid + beds
  const overRef = useRef<HTMLCanvasElement | null>(null); // seam + light + chips
  const waveBrightRef = useRef<HTMLCanvasElement | null>(null); // vivid (played)
  const waveDimRef = useRef<HTMLCanvasElement | null>(null); // desaturated (ahead)

  // Live values the per-frame compositor reads via refs, so its callback (and
  // thus the static cache) doesn't churn on every playhead tick.
  const currentTimeRef = useRef(0);
  currentTimeRef.current = currentTime;
  const hoverRef = useRef<number | null>(null);
  hoverRef.current = hoverFrac;
  const drawRef = useRef<() => void>(() => {});

  // Respect prefers-reduced-motion for the decorative specular sweep.
  const [reduceMotion, setReduceMotion] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setReduceMotion(mq.matches);
    sync();
    mq.addEventListener?.("change", sync);
    return () => mq.removeEventListener?.("change", sync);
  }, []);

  // ---- STATIC render → offscreen caches (heavy; rebuilt rarely) -----------
  useEffect(() => {
    if (size.w === 0) return;
    // Backstop: never throw if peaks are missing/empty (partial data).
    if (!Array.isArray(waveform.peak) || waveform.peak.length === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const W = size.w;
    const H = size.h;
    const Wd = Math.floor(W * dpr);
    const Hd = Math.floor(H * dpr);

    // Size the visible canvas (this clears it; the compositor repaints below).
    const canvas = canvasRef.current;
    if (canvas) {
      canvas.width = Wd;
      canvas.height = Hd;
      canvas.style.height = `${H}px`;
    }

    const mid = H / 2;
    const peak = waveform.peak;
    const low = waveform.low ?? [];
    const high = waveform.high ?? [];
    const midBand = waveform.mid ?? [];
    const cols = waveform.columns || peak.length;

    const viewEnd = viewStart + visibleDur;
    const colAtTime = (t: number) => (t / duration) * cols;
    const xAtTime = (t: number) => ((t - viewStart) / visibleDur) * W;

    const makeLayer = (): HTMLCanvasElement => {
      const c = document.createElement("canvas");
      c.width = Wd;
      c.height = Hd;
      return c;
    };

    // ===== UNDER cache: background + faint time grid + tinted section beds ==
    const under = makeLayer();
    const uctx = under.getContext("2d");
    if (!uctx) return;
    uctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const bg = uctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#0c1019");
    bg.addColorStop(0.5, "#06080e");
    bg.addColorStop(1, "#0c1019");
    uctx.fillStyle = bg;
    uctx.fillRect(0, 0, W, H);

    if (!compact) {
      // Faint time gridlines / minute ticks for orientation (very low alpha).
      const step = niceTimeStep(visibleDur);
      const first = Math.ceil(viewStart / step) * step;
      uctx.textBaseline = "bottom";
      uctx.font = "9px var(--font-mono), monospace";
      for (let t = first; t <= viewEnd; t += step) {
        const gx = Math.round(xAtTime(t)) + 0.5;
        uctx.fillStyle = "rgba(255,255,255,0.045)";
        uctx.fillRect(gx, 0, 1, H);
        uctx.fillStyle = "rgba(255,255,255,0.22)";
        uctx.fillText(mmss(t), gx + 4, H - 3);
      }

      // Tinted section beds — a soft vertical gradient so labels read against
      // a hint of section colour without painting a solid block.
      for (const s of structure.sections ?? []) {
        if (s.endSec < viewStart || s.startSec > viewEnd) continue;
        const x0 = xAtTime(s.startSec);
        const x1 = xAtTime(s.endSec);
        const col = sectionColor(s.label);
        const bed = uctx.createLinearGradient(0, 0, 0, H);
        bed.addColorStop(0, hexToRgba(col, 0.13));
        bed.addColorStop(0.5, hexToRgba(col, 0.03));
        bed.addColorStop(1, hexToRgba(col, 0.13));
        uctx.fillStyle = bed;
        uctx.fillRect(x0, 0, x1 - x0, H);
      }
    }

    // ===== crisp multi-band waveform, painted in DEVICE pixels =============
    // (band/peak math is byte-for-byte unchanged from before — only WHERE the
    // result lands changed: into reusable caches instead of the live canvas.)
    const layer = makeLayer();
    const lctx = layer.getContext("2d");
    if (!lctx) return;

    // A separate, sparse layer holding ONLY the bright high-transient tips,
    // composited back with a soft blur + additive blend for a bounded bloom.
    const glow = makeLayer();
    const gctx = glow.getContext("2d");

    const midD = Hd / 2;
    const maxBarD = Hd / 2 - 4 * dpr;
    const minH = Math.max(1, dpr * 0.6);

    // Perceptual amplitude curve (<1 lifts quieter detail) on top of the gain.
    const ampCurve = 0.62;
    const gL = bandGains.low;
    const gM = bandGains.mid;
    const gH = bandGains.high;

    // Editorial weighting of each band's contribution to its stacked colour
    // SHARE. The low band carries a touch of extra weight so bass-heavy
    // sections read clearly blue, while the high band is lifted slightly so its
    // cyan stays visible (the highs in this material are NOT sparse). Kept
    // close to 1 so no single band can hide the others.
    const LOW_EMPH = 1.2;
    const MID_EMPH = 1.0;
    const HIGH_EMPH = 1.25;

    // -- Pass 1: sample the source columns into per-device-column arrays. The
    // band/peak math is unchanged; we just buffer it so the amplitude envelope
    // can be lightly smoothed before drawing (glossy shape, not ragged spikes).
    const pkArr = new Float32Array(Wd);
    const meanArr = new Float32Array(Wd);
    const loArr = new Float32Array(Wd);
    const mdArr = new Float32Array(Wd);
    const hiArr = new Float32Array(Wd);

    for (let x = 0; x < Wd; x++) {
      const tA = viewStart + (x / Wd) * visibleDur;
      const tB = viewStart + ((x + 1) / Wd) * visibleDur;
      const fA = colAtTime(tA);
      const fB = colAtTime(tB);

      let pkMax = 0;
      let pkMean = 0;
      let loV = 0;
      let mdV = 0;
      let hiV = 0;

      if (fB - fA >= 1) {
        let cA = Math.floor(fA);
        let cB = Math.ceil(fB);
        cA = clamp(cA, 0, cols - 1);
        cB = clamp(cB, cA + 1, cols);
        let sum = 0;
        let count = 0;
        for (let c = cA; c < cB; c++) {
          const pc = peak[c];
          if (pc > pkMax) pkMax = pc;
          sum += pc;
          count++;
          if (low[c] > loV) loV = low[c];
          if (midBand[c] > mdV) mdV = midBand[c];
          if (high[c] > hiV) hiV = high[c];
        }
        pkMean = count ? sum / count : 0;
      } else {
        const fC = (fA + fB) / 2 - 0.5;
        const i0 = clamp(Math.floor(fC), 0, cols - 1);
        const i1 = clamp(i0 + 1, 0, cols - 1);
        const t = clamp01(fC - Math.floor(fC));
        const lerp = (a: number, b: number) => a + (b - a) * t;
        pkMax = lerp(peak[i0], peak[i1]);
        pkMean = pkMax;
        loV = lerp(low[i0], low[i1]);
        mdV = lerp(midBand[i0], midBand[i1]);
        hiV = lerp(high[i0], high[i1]);
      }

      pkArr[x] = pkMax;
      meanArr[x] = pkMean;
      loArr[x] = loV;
      mdArr[x] = mdV;
      hiArr[x] = hiV;
    }

    // Smooth ONLY the amplitude envelopes — band shares stay raw so the colour
    // stays crisp and legible while the silhouette reads as a continuous shape.
    const pkS = smoothEnvelope(pkArr);
    const meanS = smoothEnvelope(meanArr);

    // -- Pass 2: draw the stacked-band bars from the smoothed envelope.
    for (let x = 0; x < Wd; x++) {
      const pkMax = pkS[x];
      if (pkMax <= 0) continue;
      const pkMean = meanS[x];

      // Normalized per-band intensities.
      const lo = clamp01(loArr[x] * gL);
      const md = clamp01(mdArr[x] * gM);
      const hi = clamp01(hiArr[x] * gH);

      // Per-column energy SHARES — how the bar's height is divided between the
      // three stacked colour zones. A mild exponent sharpens the dominant
      // band(s) into clean colour, but every band with real energy keeps a
      // visible slice, so the highs are never hidden behind the bass.
      const eLo = Math.pow(lo, 1.25) * LOW_EMPH;
      const eMid = Math.pow(md, 1.25) * MID_EMPH;
      const eHi = Math.pow(hi, 1.25) * HIGH_EMPH;
      const eSum = eLo + eMid + eHi;
      const sLo = eSum > 0 ? eLo / eSum : 1;
      const sMid = eSum > 0 ? eMid / eSum : 0;
      const sHi = eSum > 0 ? eHi / eSum : 0;

      const ampPeak = Math.pow(clamp01(pkMax * ampGain), ampCurve);
      const ampCore = Math.pow(clamp01(pkMean * ampGain), ampCurve);

      // Bass punch: only strong when the column is BOTH low-dominant and loud,
      // so sustained mids/highs aren't inflated — kick/bass hits gain height.
      const bassPunch = Math.pow(sLo, 1.3) * ampPeak;
      const barAmp = clamp01(ampPeak + 0.26 * bassPunch);
      const barH = Math.max(minH, barAmp * maxBarD);
      const coreH = Math.max(minH, Math.min(barH, ampCore * maxBarD * 0.92));

      // Loud, high-rich columns let the cyan tips sparkle toward white — never
      // the whole bar, only the high zone of a genuinely bright transient.
      const highSparkle =
        clamp01((sHi - 0.4) / 0.6) * clamp01((ampPeak - 0.45) / 0.55);

      // Cumulative stack boundaries (centre → tips): LOW nearest the centre,
      // then MID, then HIGH at the outer edge.
      const f1 = sLo;
      const f2 = sLo + sMid;

      // Draw the three stacked colour zones for a given half-height `Hh`,
      // mirrored above & below the centre line, at the supplied brightness.
      const stack = (Hh: number, bright: number) => {
        const lowH = f1 * Hh;
        const midH = f2 * Hh;
        // LOW (blue) — innermost band, from the centre outward.
        if (lowH > 0) {
          lctx.fillStyle = bandColor(BAND_LOW, bright);
          lctx.fillRect(x, midD - lowH, 1, lowH);
          lctx.fillRect(x, midD, 1, lowH);
        }
        // MID (amber) — middle band.
        if (midH - lowH > 0) {
          lctx.fillStyle = bandColor(BAND_MID, bright);
          lctx.fillRect(x, midD - midH, 1, midH - lowH);
          lctx.fillRect(x, midD + lowH, 1, midH - lowH);
        }
        // HIGH (cyan) — outer tips, with optional sparkle toward white.
        if (Hh - midH > 0) {
          lctx.fillStyle = bandColor(
            BAND_HIGH,
            bright * (1 + 0.15 * highSparkle),
            highSparkle,
          );
          lctx.fillRect(x, midD - Hh, 1, Hh - midH);
          lctx.fillRect(x, midD + midH, 1, Hh - midH);
        }
      };

      // Peak envelope — dimmer outline over the full bar height.
      stack(barH, 0.5 + 0.35 * ampPeak);
      // RMS-style core — brighter, saturated body laid over the envelope.
      stack(coreH, 0.7 + 0.3 * ampCore);

      // Seed the bloom layer with just the cyan high-zone tip of a genuinely
      // loud, high-rich transient. Alpha is bounded by `highSparkle` so the
      // bloom can never wash the waveform out.
      if (gctx && highSparkle > 0.12) {
        const tipH = Math.max(minH, barH * sHi);
        gctx.fillStyle = `rgba(150, 238, 255, ${(0.42 * highSparkle).toFixed(3)})`;
        gctx.fillRect(x, midD - barH, 1, tipH);
        gctx.fillRect(x, midD + (barH - tipH), 1, tipH);
      }
    }

    // Per-bar depth: a single source-atop gradient tints ONLY the existing
    // waveform pixels — darkening the outer tips and adding a glossy sheen at
    // the centre, giving every bar dimensionality in one cheap pass.
    lctx.globalCompositeOperation = "source-atop";
    const sheen = lctx.createLinearGradient(0, 0, 0, Hd);
    sheen.addColorStop(0.0, "rgba(0,0,0,0.34)");
    sheen.addColorStop(0.16, "rgba(0,0,0,0.05)");
    sheen.addColorStop(0.46, "rgba(255,255,255,0.10)");
    sheen.addColorStop(0.5, "rgba(255,255,255,0.20)");
    sheen.addColorStop(0.54, "rgba(255,255,255,0.10)");
    sheen.addColorStop(0.84, "rgba(0,0,0,0.05)");
    sheen.addColorStop(1.0, "rgba(0,0,0,0.34)");
    lctx.fillStyle = sheen;
    lctx.fillRect(0, 0, Wd, Hd);
    lctx.globalCompositeOperation = "source-over";

    // ===== waveBright cache: layered NEON BLOOM + crisp wave + tip sparkle ==
    // The luminous look comes from compositing two blurred copies of the wave
    // additively BEHIND the crisp one. This is the single most expensive step,
    // and because it lives in the cache it runs once — never per frame.
    const waveBright = makeLayer();
    const wctx = waveBright.getContext("2d");
    if (!wctx) return;
    wctx.globalCompositeOperation = "lighter";
    wctx.filter = `blur(${Math.max(3, 4 * dpr)}px)`; // wide, soft halo
    wctx.globalAlpha = 0.32;
    wctx.drawImage(layer, 0, 0);
    wctx.filter = `blur(${Math.max(1.5, 2 * dpr)}px)`; // tight inner glow
    wctx.globalAlpha = 0.3;
    wctx.drawImage(layer, 0, 0);
    wctx.filter = "none";
    wctx.globalAlpha = 1;
    wctx.globalCompositeOperation = "source-over";
    wctx.drawImage(layer, 0, 0); // crisp wave on top of its own glow
    if (gctx) {
      // Bounded sparkle bloom on the loud high transients.
      wctx.globalCompositeOperation = "lighter";
      wctx.filter = `blur(${Math.max(1, 2 * dpr)}px)`;
      wctx.globalAlpha = 0.6;
      wctx.drawImage(glow, 0, 0);
      wctx.filter = "none";
      wctx.globalAlpha = 1;
      wctx.globalCompositeOperation = "source-over";
    }

    // ===== waveDim cache: the UNPLAYED look — desaturated + darkened ========
    // A genuine saturate()/brightness() pass (not just a veil) so the part of
    // the track ahead of the playhead reads calm and recessed, while the played
    // part stays vivid. Built once from the bright cache.
    const waveDim = makeLayer();
    const dctx = waveDim.getContext("2d");
    if (!dctx) return;
    dctx.filter = "saturate(0.42) brightness(0.6)";
    dctx.drawImage(waveBright, 0, 0);
    dctx.filter = "none";

    // ===== OVER cache: seam + lighting/vignette + dividers + label chips ====
    const over = makeLayer();
    const octx = over.getContext("2d");
    if (!octx) return;
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // center seam: a clean, slightly brighter mirror axis
    const seam = octx.createLinearGradient(0, mid - 3, 0, mid + 3);
    seam.addColorStop(0, "rgba(140,190,255,0)");
    seam.addColorStop(0.5, "rgba(165,205,255,0.16)");
    seam.addColorStop(1, "rgba(140,190,255,0)");
    octx.fillStyle = seam;
    octx.fillRect(0, mid - 3, W, 6);
    octx.fillStyle = "rgba(255,255,255,0.22)";
    octx.fillRect(0, mid - 0.5, W, 1);

    // Depth & lighting: a gentle top-down key light + corner vignette so the
    // module reads as a three-dimensional, premium panel rather than a flat
    // strip. Drawn over the wave but under the labels so text stays crisp.
    if (!compact) {
      const light = octx.createLinearGradient(0, 0, 0, H);
      light.addColorStop(0, "rgba(255,255,255,0.07)");
      light.addColorStop(0.12, "rgba(255,255,255,0.02)");
      light.addColorStop(0.5, "rgba(255,255,255,0)");
      light.addColorStop(1, "rgba(0,0,0,0.12)");
      octx.fillStyle = light;
      octx.fillRect(0, 0, W, H);
      const vg = octx.createRadialGradient(
        W / 2, H / 2, Math.min(W, H) * 0.18,
        W / 2, H / 2, Math.max(W, H) * 0.72,
      );
      vg.addColorStop(0, "rgba(0,0,0,0)");
      vg.addColorStop(0.7, "rgba(0,0,0,0.05)");
      vg.addColorStop(1, "rgba(0,0,0,0.34)");
      octx.fillStyle = vg;
      octx.fillRect(0, 0, W, H);
    }

    if (!compact) {
      for (const s of structure.sections ?? []) {
        if (s.endSec < viewStart || s.startSec > viewEnd) continue;
        const x0 = xAtTime(s.startSec);
        const x1 = xAtTime(s.endSec);
        const col = sectionColor(s.label);

        // Divider line at the section start — fades at top & bottom edges.
        const div = octx.createLinearGradient(0, 0, 0, H);
        div.addColorStop(0, hexToRgba(col, 0));
        div.addColorStop(0.5, hexToRgba(col, 0.55));
        div.addColorStop(1, hexToRgba(col, 0));
        octx.fillStyle = div;
        octx.fillRect(Math.round(x0) + 0.5, 0, 1, H);

        // Small, semi-transparent rounded chip: LABEL + faint %.
        const label = s.label.toUpperCase();
        const pct = `${Math.round(s.confidence * 100)}%`;
        octx.font = "600 9.5px var(--font-mono), monospace";
        const labelW = octx.measureText(label).width;
        octx.font = "9px var(--font-mono), monospace";
        const pctW = octx.measureText(pct).width;
        const padX = 6;
        const gap = 5;
        const chipW = padX * 2 + labelW + gap + pctW;
        const chipH = 15;
        const chipX = x0 + 5;
        const chipY = 5;
        if (x1 - x0 > chipW + 12) {
          roundRectPath(octx, chipX, chipY, chipW, chipH, 4);
          octx.fillStyle = "rgba(8,11,18,0.55)";
          octx.fill();
          octx.lineWidth = 1;
          octx.strokeStyle = hexToRgba(col, 0.55);
          octx.stroke();
          octx.textBaseline = "middle";
          octx.font = "600 9.5px var(--font-mono), monospace";
          octx.fillStyle = col;
          octx.fillText(label, chipX + padX, chipY + chipH / 2 + 0.5);
          octx.font = "9px var(--font-mono), monospace";
          octx.fillStyle = "rgba(255,255,255,0.5)";
          octx.fillText(pct, chipX + padX + labelW + gap, chipY + chipH / 2 + 0.5);
        }
      }

      // build / drop markers — subtle ticks with a small bottom caption.
      const drawMarker = (t: number, color: string, glyph: string) => {
        if (t < viewStart || t > viewEnd) return;
        const x = xAtTime(t);
        octx.fillStyle = color;
        octx.fillRect(Math.round(x) - 0.5, 0, 1, H);
        octx.font = "700 8.5px var(--font-mono), monospace";
        octx.textBaseline = "bottom";
        octx.fillText(glyph, x + 3, H - 14);
      };
      for (const t of structure.builds ?? []) drawMarker(t, "rgba(255,178,62,0.8)", "BUILD");
      for (const t of structure.drops ?? []) drawMarker(t, "rgba(255,93,108,0.85)", "DROP");
    }

    underRef.current = under;
    waveBrightRef.current = waveBright;
    waveDimRef.current = waveDim;
    overRef.current = over;

    // Paint immediately with the freshly built caches.
    drawRef.current();
  }, [waveform, structure, size, viewStart, visibleDur, duration, compact, ampGain, bandGains]);

  // ---- DYNAMIC compositor: blit caches + cheap played/playhead layer ------
  // Runs every animation frame during playback (the engine re-renders us each
  // frame via the time context). It does NO sampling and NO blur — just a few
  // drawImage()s and a handful of vector ops, which is what keeps it at 60fps.
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const under = underRef.current;
    const over = overRef.current;
    const wb = waveBrightRef.current;
    const wd = waveDimRef.current;
    if (!under || !over || !wb || !wd) return;

    const dpr = window.devicePixelRatio || 1;
    const W = size.w;
    const H = size.h;
    const Wd = canvas.width;
    const Hd = canvas.height;
    const viewEnd = viewStart + visibleDur;
    const t = currentTimeRef.current;

    // -- composite cached device-pixel layers 1:1 --
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, Wd, Hd);
    ctx.drawImage(under, 0, 0);

    if (isActive) {
      // PLAYED vs UNPLAYED: dim/desaturated everywhere, then clip the vivid
      // copy up to the playhead so the played portion glows and the part ahead
      // recedes — the look that makes playback feel alive.
      ctx.drawImage(wd, 0, 0);
      const playedXd = Math.round(clamp01((t - viewStart) / visibleDur) * Wd);
      if (playedXd > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, playedXd, Hd);
        ctx.clip();
        ctx.drawImage(wb, 0, 0);
        ctx.restore();
      }
    } else {
      // Inactive tracks render fully vivid (no playhead context).
      ctx.drawImage(wb, 0, 0);
    }

    ctx.drawImage(over, 0, 0);

    // -- cheap vector overlays, in CSS pixels --
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const hf = hoverRef.current;
    if (!compact && hf != null) {
      const hx = Math.round(hf * W) + 0.5;
      ctx.fillStyle = "rgba(255,255,255,0.12)";
      ctx.fillRect(hx, 0, 1, H);
    }

    // Subtle SPECULAR SWEEP — a soft diagonal highlight that drifts across the
    // module while playing. Decorative only, so it's gated on reduced-motion.
    if (isActive && isPlaying && !reduceMotion) {
      const period = 4200;
      const phase = (performance.now() % period) / period;
      const cx = (-0.25 + phase * 1.5) * W;
      const bw = Math.max(60, W * 0.13);
      const sweep = ctx.createLinearGradient(cx - bw, 0, cx + bw, H);
      sweep.addColorStop(0, "rgba(255,255,255,0)");
      sweep.addColorStop(0.5, "rgba(190,220,255,0.05)");
      sweep.addColorStop(1, "rgba(255,255,255,0)");
      ctx.globalCompositeOperation = "lighter";
      ctx.fillStyle = sweep;
      ctx.fillRect(0, 0, W, H);
      ctx.globalCompositeOperation = "source-over";
    }

    // ---- playhead: luminous progress glow + crisp line + elegant handle ---
    if (isActive && t >= viewStart && t <= viewEnd) {
      const x = ((t - viewStart) / visibleDur) * W;

      // Luminous gradient right at the transition — energy at the playhead.
      const gw = 30;
      const trans = ctx.createLinearGradient(x - gw, 0, x + gw, 0);
      trans.addColorStop(0, "rgba(110,190,255,0)");
      trans.addColorStop(0.5, "rgba(150,215,255,0.2)");
      trans.addColorStop(1, "rgba(110,190,255,0)");
      ctx.globalCompositeOperation = "lighter";
      ctx.fillStyle = trans;
      ctx.fillRect(x - gw, 0, gw * 2, H);
      ctx.globalCompositeOperation = "source-over";

      const px = Math.round(x) + 0.5;
      ctx.save();
      ctx.shadowColor = "rgba(130,200,255,0.6)";
      ctx.shadowBlur = 8;
      ctx.fillStyle = "rgba(255,255,255,0.96)";
      ctx.fillRect(px - 0.5, 0, 1, H);
      ctx.restore();
      // Rounded handle tabs top & bottom.
      ctx.fillStyle = "#ffffff";
      roundRectPath(ctx, x - 4, 0, 8, 7, 2);
      ctx.fill();
      roundRectPath(ctx, x - 4, H - 7, 8, 7, 2);
      ctx.fill();
    }
  }, [size, viewStart, visibleDur, compact, isActive, isPlaying, reduceMotion]);
  drawRef.current = draw;

  // Repaint the cheap dynamic layer on every playhead tick / hover / view
  // change. During playback the engine bumps `currentTime` each frame, so this
  // effectively runs at 60fps — but only the lightweight compositor, never the
  // heavy static render above.
  useEffect(() => {
    draw();
  }, [draw, currentTime, hoverFrac]);

  // ---- render -------------------------------------------------------------
  if (compact) {
    return (
      <div className="waveform-wrap compact" ref={wrapRef}>
        <canvas
          ref={canvasRef}
          className="waveform-canvas compact"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
          style={{ width: "100%", height: size.h }}
        />
      </div>
    );
  }

  return (
    <div>
      <div className="waveform-wrap" ref={wrapRef}>
        <canvas
          ref={canvasRef}
          className="waveform-canvas"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
          onPointerLeave={onPointerLeave}
          style={{ width: "100%", height: size.h }}
        />
      </div>

      <div className="transport">
        <button
          type="button"
          className="play-btn"
          onClick={onTogglePlay}
          disabled={isActive && !ready && playback.status === "decoding"}
          title={audioError ?? (ready ? "Play / pause" : "Decoding audio…")}
          aria-label={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? <PauseIcon /> : <PlayIcon />}
        </button>

        <div className="time">
          <b>{formatTimeMs(currentTime)}</b> / {formatTimeMs(duration)}
        </div>

        {audioError && <span className="muted">{audioError}</span>}

        <div className="zoom-controls">
          <button
            type="button"
            className="btn icon"
            onClick={() => applyZoom(1 / 1.5, viewStart + visibleDur / 2)}
            disabled={zoom <= MIN_ZOOM}
            aria-label="Zoom out"
          >
            <MinusIcon />
          </button>
          <span className="zlabel">{zoom.toFixed(zoom < 10 ? 1 : 0)}×</span>
          <button
            type="button"
            className="btn icon"
            onClick={() => applyZoom(1.5, viewStart + visibleDur / 2)}
            disabled={zoom >= MAX_ZOOM}
            aria-label="Zoom in"
          >
            <PlusIcon />
          </button>
        </div>
      </div>
    </div>
  );
}
