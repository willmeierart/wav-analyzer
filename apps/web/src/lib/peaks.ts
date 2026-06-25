import type { StructureReport, WaveformPeaks } from "@wav-analyzer/shared";

/**
 * Client-side 3-band peak extraction for tracks we don't already have
 * server-computed peaks for (reference / history previews picked from a list).
 *
 * The server produces rich peaks for the analyzed/detail track; for ad-hoc
 * previews we derive a comparable `WaveformPeaks` straight from the decoded
 * AudioBuffer so the bottom player can render a real waveform for ANY source.
 *
 * Band split uses cheap one-pole IIR low-passes (single O(n) pass each):
 *   low   = LP(200 Hz)
 *   mid   = LP(3.2 kHz) − LP(200 Hz)
 *   high  = signal − LP(3.2 kHz)
 * Absolute scale doesn't matter — WaveformCanvas re-normalizes each band by a
 * high percentile before colouring.
 */

const TWO_PI = Math.PI * 2;

/** In-place one-pole low-pass. `out` may alias nothing important; size == input. */
function lowpass(
  input: Float32Array,
  sampleRate: number,
  cutoffHz: number,
  out: Float32Array,
): void {
  const dt = 1 / sampleRate;
  const rc = 1 / (TWO_PI * cutoffHz);
  const a = dt / (rc + dt);
  let y = 0;
  for (let i = 0; i < input.length; i++) {
    y += a * (input[i] - y);
    out[i] = y;
  }
}

export function peaksFromAudioBuffer(
  buffer: AudioBuffer,
  columns = 1600,
): WaveformPeaks {
  const sr = buffer.sampleRate;
  const n = buffer.length;
  const ch = buffer.numberOfChannels;

  // Down-mix to mono.
  const mono = new Float32Array(n);
  for (let c = 0; c < ch; c++) {
    const d = buffer.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += d[i];
  }
  if (ch > 1) for (let i = 0; i < n; i++) mono[i] /= ch;

  const lowSig = new Float32Array(n);
  const lowMidSig = new Float32Array(n);
  lowpass(mono, sr, 200, lowSig);
  lowpass(mono, sr, 3200, lowMidSig);

  const cols = Math.max(1, Math.min(columns, n));
  const peak = new Array<number>(cols).fill(0);
  const low = new Array<number>(cols).fill(0);
  const mid = new Array<number>(cols).fill(0);
  const high = new Array<number>(cols).fill(0);

  const per = n / cols;
  for (let x = 0; x < cols; x++) {
    const s = Math.floor(x * per);
    const e = Math.min(n, Math.floor((x + 1) * per));
    let pk = 0;
    let lo = 0;
    let md = 0;
    let hi = 0;
    for (let i = s; i < e; i++) {
      const a = Math.abs(mono[i]);
      if (a > pk) pk = a;
      const l = Math.abs(lowSig[i]);
      if (l > lo) lo = l;
      const m = Math.abs(lowMidSig[i] - lowSig[i]);
      if (m > md) md = m;
      const h = Math.abs(mono[i] - lowMidSig[i]);
      if (h > hi) hi = h;
    }
    peak[x] = pk;
    low[x] = lo;
    mid[x] = md;
    high[x] = hi;
  }

  return {
    columns: cols,
    durationSec: buffer.duration,
    sampleRate: sr,
    peak,
    low,
    mid,
    high,
  };
}

/** A minimal structure report (no sections/markers) for preview-only tracks. */
export function emptyStructure(durationSec: number): StructureReport {
  return {
    durationSec,
    sections: [],
    energyCurve: { times: [], values: [] },
    noveltyCurve: { times: [], values: [] },
    drops: [],
    builds: [],
    form: "",
    assessments: [],
  };
}
