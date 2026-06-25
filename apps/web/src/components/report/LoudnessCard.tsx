import type { LoudnessReport } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { LineChart } from "../charts/LineChart";
import { Sparkline } from "../previews";
import { GaugeIcon } from "../icons";
import { round } from "../../lib/format";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface LoudnessCardProps {
  loudness: LoudnessReport;
}

/** Collapsed headline: integrated loudness + a macro-dynamics read from the LRA,
 *  flagging clipping when present. */
function loudnessOverview(loudness: LoudnessReport) {
  const lra = loudness.loudnessRangeLu;
  const dyn =
    lra >= 9
      ? "wide macro-dynamics"
      : lra >= 6
        ? "healthy macro-dynamics"
        : lra >= 3
          ? "moderate dynamics"
          : "compressed / loud";
  const clipping = loudness.clippingSampleCount > 0;
  return (
    <>
      <b>{round(loudness.integratedLufs)} LUFS</b> · {dyn}
      {clipping ? " · clipping" : ""}
    </>
  );
}

export function LoudnessCard({ loudness }: LoudnessCardProps) {
  const { seek } = usePlaybackControls();
  const clipping = loudness.clippingSampleCount > 0;
  const truePeakTone =
    loudness.truePeakDbtp > -0.1 ? "bad" : loudness.truePeakDbtp > -1 ? "warn" : "good";

  // Collapsed preview: a mini short-term loudness sparkline.
  const preview = <Sparkline values={loudness.shortTermCurve.values} color="var(--mid)" />;

  return (
    <Collapsible
      title="Loudness & Dynamics"
      icon={<GaugeIcon />}
      kicker="EBU R128 · measured"
      overview={loudnessOverview(loudness)}
      preview={preview}
      storageKey="loudness"
    >
      <div className="metric-grid">
        <Metric label="Integrated" value={round(loudness.integratedLufs)} unit="LUFS" />
        <Metric
          label="True Peak"
          value={round(loudness.truePeakDbtp, 2)}
          unit="dBTP"
          tone={truePeakTone}
        />
        <Metric label="LRA" value={round(loudness.loudnessRangeLu)} unit="LU" />
        <Metric label="Sample Peak" value={round(loudness.samplePeakDbfs, 2)} unit="dBFS" />
        <Metric label="PLR" value={round(loudness.plrDb)} unit="dB" />
        <Metric label="PSR" value={round(loudness.psrDb)} unit="dB" />
        <Metric label="DR (TT)" value={round(loudness.dynamicRangeDr)} unit="dB" />
        <Metric label="Crest" value={round(loudness.crestFactorDb)} unit="dB" />
        <Metric label="Momentary Max" value={round(loudness.momentaryMaxLufs)} unit="LUFS" />
        <Metric label="Short-term Max" value={round(loudness.shortTermMaxLufs)} unit="LUFS" />
        <Metric
          label="Clipping"
          value={clipping ? loudness.clippingSampleCount.toLocaleString() : "none"}
          unit={clipping ? "smp" : undefined}
          tone={clipping ? "bad" : "good"}
        />
        <Metric
          label="Clip Regions"
          value={loudness.clippingRegions}
          tone={loudness.clippingRegions > 0 ? "warn" : undefined}
        />
      </div>

      <div className="section-subtitle">Short-term loudness</div>
      <div className="chart-frame">
        <LineChart
          series={loudness.shortTermCurve}
          color="var(--mid)"
          unit="LUFS"
          refLines={[
            { value: loudness.integratedLufs, color: "var(--accent)", label: "integrated" },
            { value: -14, color: "var(--text-mute)", label: "stream -14" },
          ]}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={loudness.assessments} />
    </Collapsible>
  );
}
