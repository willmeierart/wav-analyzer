import type { SpectralReport } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { AssessmentList } from "../AssessmentList";
import { SpectrumChart } from "../charts/SpectrumChart";
import { Sparkline } from "../previews";
import { SpectrumIcon } from "../icons";
import { formatHz, round } from "../../lib/format";

interface SpectrumCardProps {
  spectral: SpectralReport;
}

/** Collapsed headline: tonal character + spectral tilt. */
function spectrumOverview(spectral: SpectralReport) {
  const character = spectral.tonalDescriptors[0] ?? "balanced";
  return (
    <>
      <b>{character}</b> · {round(spectral.tiltDbPerOct)} dB/oct
    </>
  );
}

export function SpectrumCard({ spectral }: SpectrumCardProps) {
  const maxShare = Math.max(...spectral.bands.map((b) => b.share), 0.0001);

  // Collapsed preview: a miniature LTAS curve sparkline.
  const preview = <Sparkline values={spectral.spectrum.db} color="var(--accent)" />;

  return (
    <Collapsible
      title="Spectral Balance"
      icon={<SpectrumIcon />}
      kicker="long-term · measured"
      overview={spectrumOverview(spectral)}
      preview={preview}
      storageKey="spectrum"
    >
      <div className="chart-frame">
        <SpectrumChart spectrum={spectral.spectrum} target={spectral.targetCurve} height={200} />
      </div>
      <div className="legend" style={{ borderTop: "none", paddingLeft: 0, background: "transparent" }}>
        <span className="legend-group">
          <span className="legend-sw" style={{ background: "var(--accent)" }} /> mix spectrum
        </span>
        <span className="legend-group">
          <span
            className="legend-sw"
            style={{ background: "var(--mid)", borderRadius: 2, height: 3, width: 18 }}
          />{" "}
          genre target
        </span>
      </div>

      <div className="section-subtitle">Band energy</div>
      <div className="stack" style={{ gap: 9 }}>
        {spectral.bands.map((band) => (
          <div key={band.id} className="subscore-head" style={{ gap: 12 }}>
            <span className="subscore-label" style={{ minWidth: 90, fontSize: 12 }}>
              {band.label}
            </span>
            <div className="bar" style={{ flex: 1 }}>
              <span
                style={{
                  width: `${(band.share / maxShare) * 100}%`,
                  background: "linear-gradient(90deg, var(--low), var(--mid))",
                }}
              />
            </div>
            <span
              style={{ fontFamily: "var(--font-mono)", fontSize: 12, minWidth: 64, textAlign: "right" }}
            >
              {round(band.energyDb)} dB
            </span>
          </div>
        ))}
      </div>

      <div className="metric-grid" style={{ marginTop: 16 }}>
        <Metric label="Centroid" value={formatHz(spectral.spectralCentroidHz)} />
        <Metric label="Rolloff" value={formatHz(spectral.spectralRolloffHz)} />
        <Metric label="Tilt" value={round(spectral.tiltDbPerOct)} unit="dB/oct" />
        <Metric label="Flatness" value={round(spectral.spectralFlatness, 3)} />
        <Metric
          label="Target Dev."
          value={round(spectral.targetDeviationDb)}
          unit="dB"
          tone={spectral.targetDeviationDb > 4 ? "warn" : "good"}
        />
        <Metric
          label="Sub-rumble"
          value={round(spectral.subRumbleDb)}
          unit="dB"
          tone={spectral.subRumbleDb > -30 ? "warn" : undefined}
        />
      </div>

      {spectral.tonalDescriptors.length > 0 && (
        <>
          <div className="section-subtitle">Tonal character</div>
          <div className="chips">
            {spectral.tonalDescriptors.map((d) => (
              <span className="chip accent" key={d}>
                {d}
              </span>
            ))}
          </div>
        </>
      )}

      <div className="section-subtitle">Assessments</div>
      <AssessmentList assessments={spectral.assessments} />
    </Collapsible>
  );
}
