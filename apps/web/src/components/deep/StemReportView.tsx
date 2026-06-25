import type { StemMetric, StemReport } from "@wav-analyzer/shared";
import { StemWaveform } from "./StemWaveform";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { MiniSegments } from "../previews";
import { formatHz, round } from "../../lib/format";

interface StemReportViewProps {
  stems: StemReport;
  /** When the track is a reference (gold standard), drop prescriptive framing
   *  (e.g. "recommendations", warn coloring) and keep only descriptive readouts. */
  isReference?: boolean;
}

/**
 * Accent color per separated stem (htdemucs: drums/bass/vocals/other). The
 * Demucs "vocals" stem is the lead/melody element in instrumental electronic
 * music, so it surfaces as "Lead / Melody" — never "Vocals". The backend may
 * also send an already-friendly display name; in that case the raw name is used
 * verbatim (the fallback below), so the UI always renders the backend's name.
 */
const STEM_META: Record<string, { label: string; color: string }> = {
  drums: { label: "Drums", color: "#ff5d6c" },
  bass: { label: "Bass", color: "#267aff" },
  vocals: { label: "Lead / Melody", color: "#34d99b" },
  other: { label: "Other / harmony", color: "#ff9628" },
};

function stemMeta(name: string): { label: string; color: string } {
  return STEM_META[name] ?? { label: name, color: "#7c5cff" };
}

function StemRow({ stem }: { stem: StemMetric }) {
  const meta = stemMeta(stem.name);
  const share = Math.max(0, Math.min(100, stem.energySharePct));
  const maxBand = Math.max(...stem.bands.map((b) => b.sharePct), 0.0001);

  return (
    <div className="stem-row" style={{ borderLeftColor: meta.color }}>
      <div className="stem-row-head">
        <span className="stem-dot" style={{ background: meta.color }} />
        <span className="stem-name">{meta.label}</span>
        <span className="stem-share-text">
          <b>{round(share, 1)}%</b> of mix energy
        </span>
        <span className="stem-share-bar" aria-hidden>
          <span style={{ width: `${share}%`, background: meta.color }} />
        </span>
      </div>

      <StemWaveform waveform={stem.waveform} />

      <div className="metric-grid stem-metric-grid">
        <Metric label="Level" value={round(stem.levelDb)} unit="dB" />
        <Metric label="Peak" value={round(stem.peakDb)} unit="dB" />
        <Metric label="Crest" value={round(stem.crestDb)} unit="dB" />
        <Metric label="Centroid" value={formatHz(stem.centroidHz)} />
      </div>

      <div className="stem-bands">
        {stem.bands.map((b) => (
          <div className="stem-band" key={b.id} title={`${b.label}: ${round(b.db)} dB`}>
            <span className="stem-band-label">{b.label}</span>
            <span className="bar">
              <span
                style={{
                  width: `${(b.sharePct / maxBand) * 100}%`,
                  background: meta.color,
                }}
              />
            </span>
            <span className="stem-band-val">{round(b.sharePct, 0)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Stem separation read: stacked per-stem waveforms (drums/bass/vocals/other),
 * each with its energy-share %, key metrics and a per-stem band spectrum — plus
 * the precise low-mid "mud" localization and any cross-stem masking collisions.
 */
export function StemReportView({ stems, isReference = false }: StemReportViewProps) {
  const dominant = [...stems.stems].sort((a, b) => b.energySharePct - a.energySharePct)[0];
  const mudStem = stems.mud?.stem ? stemMeta(stems.mud.stem).label : null;
  const overview = (
    <>
      <b>{stems.stems.length} stems</b>
      {dominant ? ` · ${stemMeta(dominant.name).label} dominant` : ""}
      {mudStem ? ` · low-mid from ${mudStem}` : ""}
    </>
  );
  const meta = (
    <>
      <span className="chip">{stems.model}</span>
      <span className="chip">{(stems.sampleRate / 1000).toFixed(1)} kHz</span>
    </>
  );

  // Collapsed preview: a stacked energy-share bar, one segment per stem.
  const preview = (
    <MiniSegments
      segments={stems.stems.map((s) => ({
        frac: Math.max(s.energySharePct, 0.0001),
        color: stemMeta(s.name).color,
        title: `${stemMeta(s.name).label}: ${round(s.energySharePct, 0)}%`,
      }))}
    />
  );

  return (
    <Collapsible
      variant="panel"
      title="Stems"
      overview={overview}
      preview={preview}
      meta={meta}
      storageKey="deep-stems"
    >
      <div className="stem-list">
        {stems.stems.map((s) => (
          <StemRow key={s.name} stem={s} />
        ))}
      </div>

      {stems.mud && (
        <div className={`deep-callout${isReference ? "" : " warn"}`}>
          <div className="deep-callout-title">
            {isReference ? "Low-mid energy localization" : "Low-mid mud localization"}
          </div>
          <p>
            {stems.mud.stem ? (
              <>
                <b>{stemMeta(stems.mud.stem).label}</b> supplies{" "}
                <b>{round(stems.mud.lowMidContribPct, 0)}%</b> of the mix&apos;s
                250–500&nbsp;Hz energy.{" "}
              </>
            ) : (
              <>Low-mid energy could not be localized to a single stem. </>
            )}
            {stems.mud.note}
          </p>
        </div>
      )}

      {stems.masking.length > 0 && (
        <div className="deep-subsection">
          <div className="section-subtitle" style={{ marginTop: 4 }}>
            {isReference ? "Frequency overlaps" : "Masking recommendations"}
          </div>
          <div className="masking-list">
            {stems.masking.map((m) => (
              <div className="masking-row" key={m.bandId}>
                <div className="masking-head">
                  <span className="chip accent">{m.bandLabel}</span>
                  <div className="masking-stems">
                    {m.stems.map((s) => {
                      const meta = stemMeta(s);
                      return (
                        <span className="stem-tag" key={s}>
                          <span className="stem-dot sm" style={{ background: meta.color }} />
                          {meta.label}
                        </span>
                      );
                    })}
                  </div>
                </div>
                <p className="masking-note">{m.note}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </Collapsible>
  );
}
