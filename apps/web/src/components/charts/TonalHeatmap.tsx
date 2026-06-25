import { useEffect, useMemo, useRef, useState } from "react";
import type { Section, Transition } from "@wav-analyzer/shared";
import {
  PlayheadCursorOverlay,
  useSeekFromContainer,
} from "../../playback/PlayheadCursor";
import { sectionColor, sectionDisplayLabel } from "../../lib/sections";
import { formatTime, clamp } from "../../lib/format";

/**
 * Flagship time × frequency-band TONAL HEATMAP.
 *
 * Reads the per-section spectral fingerprint stamped by the structure pass
 * (`features.bandShares` + `features.mudRatio`) and renders a Rekordbox-grade,
 * playhead-synced map of how the tonal balance — and specifically the 250-500 Hz
 * LOW-MID MUD — evolves across the track. Frequency bands run vertically (air at
 * the top, sub at the bottom); sections run along the time axis. A dedicated MUD
 * LANE underneath colours each section cool→hot on the exact clean↔muddy scale
 * the grader uses, so a producer can see at a glance "the drop is where it muds
 * up". The expensive cell render is cached into a device-resolution offscreen
 * canvas (rebuilt only on data/size change); the playhead is a cheap HTML
 * overlay, and hover reveals the full band breakdown at that moment.
 */

interface TonalHeatmapProps {
  sections: Section[];
  durationSec: number;
  transitions?: Transition[];
}

// Display order: high frequencies on top, lows at the bottom (spectrogram-like).
const BAND_ROWS: { id: string; label: string }[] = [
  { id: "air", label: "Air" },
  { id: "presence", label: "Pres" },
  { id: "high_mid", label: "Hi-mid" },
  { id: "mid", label: "Mid" },
  { id: "low_mid", label: "Lo-mid" },
  { id: "bass", label: "Bass" },
  { id: "sub", label: "Sub" },
];

// Mirror the grader's mud thresholds (quality.py) so the lane reads exactly like
// the score: clean inside [0.7, 1.6], muddy toward 2.6, thin/hollow below 0.7.
const MUD_HOLLOW_LO = 0.7;
const MUD_GOOD = 1.6;
const MUD_FAIL = 2.6;

const LABEL_GUTTER = 52; // px reserved on the left for band labels
const ROW_H = 19; // px per band row
const SECTION_BAR_H = 7; // top section-colour strip
const MUD_LANE_H = 30; // bottom cool→hot mud lane
const GAP = 6;

type RGB = [number, number, number];

/** Inferno-ish sequential ramp (dark → purple → magenta → orange → pale gold). */
function inferno(t: number): RGB {
  const stops: [number, RGB][] = [
    [0.0, [10, 9, 22]],
    [0.22, [54, 18, 88]],
    [0.45, [130, 32, 100]],
    [0.65, [212, 70, 66]],
    [0.82, [244, 140, 44]],
    [1.0, [250, 226, 144]],
  ];
  const x = clamp(t, 0, 1);
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const [t0, c0] = stops[i - 1];
      const [t1, c1] = stops[i];
      const f = (x - t0) / (t1 - t0 || 1);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

/** Cool(clean)→hot(muddy) colour for a low-mid/mid mud ratio. */
function mudColor(ratio: number): RGB {
  if (ratio <= 0) return [40, 46, 60];
  if (ratio < MUD_HOLLOW_LO) {
    // Hollow / thin low-mid: a muted steel blue (a departure, but a mild one).
    const f = clamp(ratio / MUD_HOLLOW_LO, 0, 1);
    return [Math.round(58 + 10 * f), Math.round(96 + 20 * f), Math.round(140 + 10 * f)];
  }
  if (ratio <= MUD_GOOD) return [52, 217, 155]; // clean band → green
  // Muddy ramp: green → amber → red as the ratio climbs to the fail edge.
  const f = clamp((ratio - MUD_GOOD) / (MUD_FAIL - MUD_GOOD), 0, 1);
  const green: RGB = [52, 217, 155];
  const amber: RGB = [255, 178, 62];
  const red: RGB = [255, 93, 108];
  const lerp = (a: RGB, b: RGB, k: number): RGB => [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
  return f < 0.5 ? lerp(green, amber, f / 0.5) : lerp(amber, red, (f - 0.5) / 0.5);
}

const rgb = (c: RGB) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

/** CSS colour for a low-mid/mid mud ratio — shared with the collapsed preview. */
export function mudCss(ratio: number): string {
  return rgb(mudColor(ratio));
}

function mudVerdict(ratio: number): string {
  if (ratio <= 0) return "—";
  if (ratio < MUD_HOLLOW_LO) return "thin / scooped low-mid";
  if (ratio <= MUD_GOOD) return "clean low-mid";
  if (ratio <= MUD_FAIL) return "getting muddy";
  return "muddy / boxy";
}

export function TonalHeatmap({ sections, durationSec, transitions = [] }: TonalHeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const seekFromContainer = useSeekFromContainer();
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);

  const total = durationSec || sections[sections.length - 1]?.endSec || 1;
  const gridH = BAND_ROWS.length * ROW_H;
  const height = SECTION_BAR_H + gridH + GAP + MUD_LANE_H;

  const hasData = useMemo(
    () =>
      sections.some(
        (s) => s.features?.bandShares && Object.keys(s.features.bandShares).length > 0,
      ),
    [sections],
  );

  // Global max band share across all cells, for contrast normalization.
  const maxShare = useMemo(() => {
    let m = 0;
    for (const s of sections) {
      const bs = s.features?.bandShares;
      if (!bs) continue;
      for (const row of BAND_ROWS) {
        const v = bs[row.id] ?? 0;
        if (v > m) m = v;
      }
    }
    return m || 1;
  }, [sections]);

  // Responsive width.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w) setWidth(Math.floor(w));
    });
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  // STATIC render → device-resolution canvas (rebuilt only on data/size change).
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0 || !hasData) return;
    const dpr = window.devicePixelRatio || 1;
    const W = width;
    const H = height;
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
    canvas.style.height = `${H}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const plotX = LABEL_GUTTER;
    const plotW = Math.max(1, W - LABEL_GUTTER);
    const xAt = (t: number) => plotX + (clamp(t, 0, total) / total) * plotW;
    const gridTop = SECTION_BAR_H;
    const mudTop = gridTop + gridH + GAP;

    // Background bed for the plot area.
    ctx.fillStyle = "rgba(6,8,14,0.9)";
    ctx.fillRect(plotX, 0, plotW, H);

    for (const s of sections) {
      const x0 = xAt(s.startSec);
      const x1 = xAt(s.endSec);
      const w = Math.max(1, x1 - x0);
      const bs = s.features?.bandShares ?? {};

      // Top section-colour strip.
      ctx.fillStyle = sectionColor(s.label);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x0, 0, w, SECTION_BAR_H);
      ctx.globalAlpha = 1;

      // Band-share heatmap cells (high → low, top → bottom).
      for (let r = 0; r < BAND_ROWS.length; r++) {
        const share = bs[BAND_ROWS[r].id] ?? 0;
        const t = Math.pow(clamp(share / maxShare, 0, 1), 0.72);
        ctx.fillStyle = rgb(inferno(t));
        ctx.fillRect(x0, gridTop + r * ROW_H, w, ROW_H);
      }

      // Mud lane (cool→hot by mud ratio).
      const ratio = s.features?.mudRatio ?? 0;
      ctx.fillStyle = rgb(mudColor(ratio));
      ctx.fillRect(x0, mudTop, w, MUD_LANE_H);
      if (w > 34 && ratio > 0) {
        ctx.fillStyle = ratio > MUD_GOOD ? "rgba(8,10,16,0.92)" : "rgba(255,255,255,0.92)";
        ctx.font = "600 10px var(--font-mono), monospace";
        ctx.textBaseline = "middle";
        ctx.textAlign = "center";
        ctx.fillText(`${ratio.toFixed(2)}x`, (x0 + x1) / 2, mudTop + MUD_LANE_H / 2);
      }

      // Section divider.
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.fillRect(Math.round(x0) + 0.5, 0, 1, H);
    }
    ctx.textAlign = "left";

    // Emphasise the LOW-MID row (the mud band) with a hairline frame.
    const lowMidIdx = BAND_ROWS.findIndex((b) => b.id === "low_mid");
    if (lowMidIdx >= 0) {
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX + 0.5, gridTop + lowMidIdx * ROW_H + 0.5, plotW - 1, ROW_H - 1);
    }

    // Band labels in the left gutter.
    ctx.font = "9.5px var(--font-mono), monospace";
    ctx.textBaseline = "middle";
    for (let r = 0; r < BAND_ROWS.length; r++) {
      const isMud = BAND_ROWS[r].id === "low_mid";
      ctx.fillStyle = isMud ? "rgba(255,210,150,0.95)" : "rgba(160,170,190,0.8)";
      ctx.fillText(BAND_ROWS[r].label, 6, gridTop + r * ROW_H + ROW_H / 2);
    }
    ctx.fillStyle = "rgba(255,210,150,0.95)";
    ctx.font = "600 9.5px var(--font-mono), monospace";
    ctx.fillText("MUD", 6, mudTop + MUD_LANE_H / 2);

    // Drop transition pins along the top strip.
    for (const tr of transitions) {
      if (tr.kind === "build") continue;
      const x = xAt(tr.timeSec);
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x - 3.5, SECTION_BAR_H + 2);
      ctx.lineTo(x + 3.5, SECTION_BAR_H + 2);
      ctx.closePath();
      ctx.fill();
    }
  }, [sections, width, height, gridH, total, maxShare, hasData, transitions]);

  if (!hasData) {
    return (
      <div className="muted" style={{ padding: "10px 2px" }}>
        Per-section tonal data isn&apos;t available for this (older) report — re-run the
        analysis to populate the tonal-over-time heatmap.
      </div>
    );
  }

  const hoverSection =
    hover != null ? sections.find((s) => hover >= s.startSec && hover < s.endSec) : undefined;
  const hoverLeftPct =
    hoverSection != null
      ? (((hoverSection.startSec + hoverSection.endSec) / 2) / total) * 100
      : 0;

  return (
    <div className="tonal-heatmap">
      <div
        ref={wrapRef}
        className="tonal-heatmap-plot seekable"
        style={{ position: "relative" }}
        onPointerDown={(e) => seekFromContainer(e, total)}
        onPointerMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = (e.clientX - rect.left - LABEL_GUTTER) / Math.max(1, rect.width - LABEL_GUTTER);
          setHover(clamp(frac, 0, 1) * total);
        }}
        onPointerLeave={() => setHover(null)}
        title="Click to seek"
      >
        <canvas ref={canvasRef} style={{ width: "100%", height, display: "block" }} />
        {/* Playhead overlay is offset to start after the label gutter so it
            aligns with the time-mapped plot area. */}
        <div
          className="tonal-heatmap-cursor-clip"
          style={{
            position: "absolute",
            left: LABEL_GUTTER,
            right: 0,
            top: 0,
            bottom: 0,
            pointerEvents: "none",
          }}
        >
          <PlayheadCursorOverlay total={total} className="on-timeline" />
        </div>
      </div>

      {hoverSection && (
        <div className="tonal-heatmap-tip" style={{ left: `calc(${LABEL_GUTTER}px + (100% - ${LABEL_GUTTER}px) * ${hoverLeftPct / 100})` }}>
          <div className="tip-head">
            <span
              className="tip-dot"
              style={{ background: sectionColor(hoverSection.label) }}
            />
            <b>{sectionDisplayLabel(hoverSection.label, hoverSection.grooveVariant)}</b>
            <span className="tip-time">
              {formatTime(hoverSection.startSec)}–{formatTime(hoverSection.endSec)}
            </span>
          </div>
          <div className="tip-mud">
            <span style={{ color: rgb(mudColor(hoverSection.features?.mudRatio ?? 0)) }}>
              ● {(hoverSection.features?.mudRatio ?? 0).toFixed(2)}x low-mid/mid
            </span>
            <span className="tip-verdict">{mudVerdict(hoverSection.features?.mudRatio ?? 0)}</span>
          </div>
          <div className="tip-bands">
            {[...BAND_ROWS].map((b) => {
              const share = hoverSection.features?.bandShares?.[b.id] ?? 0;
              return (
                <div className="tip-band" key={b.id}>
                  <span className="tip-band-label">{b.label}</span>
                  <span className="tip-band-track">
                    <span
                      className="tip-band-fill"
                      style={{
                        width: `${clamp(share / maxShare, 0, 1) * 100}%`,
                        background: rgb(inferno(Math.pow(clamp(share / maxShare, 0, 1), 0.72))),
                      }}
                    />
                  </span>
                  <span className="tip-band-val">{(share * 100).toFixed(0)}%</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="tonal-heatmap-axis">
        <span>0:00</span>
        <span>{formatTime(total / 2)}</span>
        <span>{formatTime(total)}</span>
      </div>

      <div className="tonal-heatmap-legends">
        <div className="hm-legend">
          <span className="hm-legend-label">Band energy</span>
          <span className="hm-legend-bar hm-legend-inferno" />
          <span className="hm-legend-ends">
            <span>low</span>
            <span>high</span>
          </span>
        </div>
        <div className="hm-legend">
          <span className="hm-legend-label">Low-mid mud</span>
          <span className="hm-legend-bar hm-legend-mud" />
          <span className="hm-legend-ends">
            <span>clean</span>
            <span>muddy</span>
          </span>
        </div>
      </div>
    </div>
  );
}
