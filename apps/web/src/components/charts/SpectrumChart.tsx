import { useId, useMemo } from "react";
import type { SpectrumCurve } from "@wav-analyzer/shared";

interface SpectrumChartProps {
  spectrum: SpectrumCurve;
  target?: SpectrumCurve;
  height?: number;
}

const W = 720;
const PAD_L = 4;
const PAD_B = 16;
const GRID_HZ = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];

const hzLabel = (hz: number): string =>
  hz >= 1000 ? `${hz / 1000}k` : `${hz}`;

/**
 * Long-term spectrum on a log-frequency axis with an optional genre target
 * curve overlaid. Magnitudes are in dB.
 */
export function SpectrumChart({ spectrum, target, height = 200 }: SpectrumChartProps) {
  const gid = useId().replace(/:/g, "");
  const plotH = height - PAD_B;

  const geom = useMemo(() => {
    const freqs = spectrum.freqs;
    const n = Math.min(freqs.length, spectrum.db.length);
    if (n === 0) return null;

    const fMin = Math.max(20, freqs[0] || 20);
    const fMax = freqs[n - 1] || 20000;
    const logMin = Math.log10(fMin);
    const logMax = Math.log10(fMax);
    const logSpan = logMax - logMin || 1;

    let lo = Infinity;
    let hi = -Infinity;
    const scan = (arr: number[]) => {
      for (const v of arr) {
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    };
    scan(spectrum.db);
    if (target) scan(target.db);
    if (!Number.isFinite(lo)) lo = -60;
    if (!Number.isFinite(hi)) hi = 0;
    const pad = (hi - lo) * 0.1 || 3;
    lo -= pad;
    hi += pad;
    const ySpan = hi - lo;

    const x = (hz: number) =>
      PAD_L + ((Math.log10(Math.max(hz, fMin)) - logMin) / logSpan) * (W - PAD_L);
    const y = (db: number) => plotH - ((db - lo) / ySpan) * plotH;

    const toPath = (curve: SpectrumCurve): string => {
      const m = Math.min(curve.freqs.length, curve.db.length);
      let d = "";
      for (let i = 0; i < m; i++) {
        const v = curve.db[i];
        if (!Number.isFinite(v)) continue;
        d += `${d ? "L" : "M"}${x(curve.freqs[i]).toFixed(2)} ${y(v).toFixed(2)} `;
      }
      return d;
    };

    const specPath = toPath(spectrum);
    const area = specPath
      ? `${specPath}L${x(fMax).toFixed(2)} ${plotH} L${x(fMin).toFixed(2)} ${plotH} Z`
      : "";

    return {
      x,
      y,
      specPath,
      area,
      targetPath: target ? toPath(target) : "",
      lo,
      hi,
      fMin,
      fMax,
    };
  }, [spectrum, target, plotH]);

  if (!geom) return <div className="muted">No spectrum data</div>;

  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} height={height} preserveAspectRatio="none" role="img">
      <defs>
        <linearGradient id={`sg-${gid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.32" />
          <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
        </linearGradient>
      </defs>

      {GRID_HZ.map((hz) => {
        if (hz < geom.fMin || hz > geom.fMax) return null;
        const xx = geom.x(hz);
        return (
          <g key={hz}>
            <line x1={xx} x2={xx} y1={0} y2={plotH} stroke="var(--border-soft)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
            <text x={xx} y={height - 4} fill="var(--text-mute)" fontSize={10} fontFamily="var(--font-mono)" textAnchor="middle">
              {hzLabel(hz)}
            </text>
          </g>
        );
      })}

      {geom.area && <path d={geom.area} fill={`url(#sg-${gid})`} />}

      {geom.targetPath && (
        <path
          d={geom.targetPath}
          fill="none"
          stroke="var(--mid)"
          strokeWidth={1.6}
          strokeDasharray="5 4"
          vectorEffect="non-scaling-stroke"
          opacity={0.95}
        />
      )}

      <path d={geom.specPath} fill="none" stroke="var(--accent)" strokeWidth={1.8} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
