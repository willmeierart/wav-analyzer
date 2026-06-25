import type { StereoReport } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { LineChart } from "../charts/LineChart";
import { MiniMeter } from "../previews";
import { StereoIcon } from "../icons";
import { round, clamp } from "../../lib/format";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface StereoCardProps {
  stereo: StereoReport;
}

/** Collapsed headline: stereo width (read from correlation) + mono-safety. */
function stereoOverview(stereo: StereoReport) {
  const width = stereo.isMono
    ? "mono"
    : stereo.correlation < 0
      ? "out-of-phase"
      : stereo.correlation > 0.6
        ? "narrow"
        : stereo.correlation > 0.3
          ? "moderate width"
          : "wide";
  const mono = stereo.monoCompatible ? "mono-safe" : "mono issues";
  return (
    <>
      <b>{width}</b> · {mono}
    </>
  );
}

export function StereoCard({ stereo }: StereoCardProps) {
  const { seek } = usePlaybackControls();
  const needlePct = ((clamp(stereo.correlation, -1, 1) + 1) / 2) * 100;
  const corrTone =
    stereo.correlation < 0 ? "bad" : stereo.correlation < 0.3 ? "warn" : "good";
  const corrColor =
    corrTone === "bad" ? "var(--bad)" : corrTone === "warn" ? "var(--warn)" : "var(--good)";

  // Collapsed preview: a compact phase-correlation needle on a −1..+1 scale.
  const preview = <MiniMeter value={stereo.correlation} min={-1} max={1} color={corrColor} center />;

  return (
    <Collapsible
      title="Stereo Image"
      icon={<StereoIcon />}
      kicker="phase · measured"
      overview={stereoOverview(stereo)}
      preview={preview}
      storageKey="stereo"
    >
      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Phase correlation
      </div>
      <div className="meter">
        <div className="meter-needle" style={{ left: `${needlePct}%` }} />
      </div>
      <div className="meter-scale">
        <span>-1 (out of phase)</span>
        <span>0 (wide)</span>
        <span>+1 (mono)</span>
      </div>

      <div className="metric-grid" style={{ marginTop: 16 }}>
        <Metric label="Correlation" value={round(stereo.correlation, 2)} tone={corrTone} />
        <Metric label="Width Index" value={round(stereo.widthIndex, 2)} />
        <Metric label="Mid Energy" value={round(stereo.midEnergyDb)} unit="dB" />
        <Metric label="Side Energy" value={round(stereo.sideEnergyDb)} unit="dB" />
        <Metric
          label="Bass Corr."
          value={round(stereo.bassCorrelation, 2)}
          tone={stereo.bassMonoSafe ? "good" : "warn"}
        />
        <Metric
          label="Bass Mono-safe"
          value={stereo.bassMonoSafe ? "yes" : "no"}
          tone={stereo.bassMonoSafe ? "good" : "bad"}
        />
        <Metric
          label="Mono Compatible"
          value={stereo.monoCompatible ? "yes" : "no"}
          tone={stereo.monoCompatible ? "good" : "warn"}
        />
        <Metric label="Channels" value={stereo.isMono ? "mono" : "stereo"} />
        <Metric
          label="DC Offset L"
          value={stereo.dcOffset[0] !== undefined ? stereo.dcOffset[0].toExponential(1) : "—"}
        />
        <Metric
          label="DC Offset R"
          value={stereo.dcOffset[1] !== undefined ? stereo.dcOffset[1].toExponential(1) : "—"}
        />
      </div>

      <div className="section-subtitle">Per-band width</div>
      <table className="table">
        <thead>
          <tr>
            <th>Band</th>
            <th>Width</th>
            <th>Correlation</th>
          </tr>
        </thead>
        <tbody>
          {stereo.bandWidth.map((b) => (
            <tr key={b.band}>
              <td style={{ textTransform: "capitalize" }}>{b.band}</td>
              <td>{round(b.width, 2)}</td>
              <td>{round(b.correlation, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <div className="section-subtitle">Correlation over time</div>
      <div className="chart-frame">
        <LineChart
          series={stereo.correlationCurve}
          color="var(--accent-2)"
          yMin={-1}
          yMax={1}
          refLines={[{ value: 0, color: "var(--text-mute)" }]}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={stereo.assessments} />
    </Collapsible>
  );
}
