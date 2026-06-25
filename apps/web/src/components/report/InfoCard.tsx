import type { AudioInfo } from "@wav-analyzer/shared";
import { Metric } from "../Card";
import { Collapsible } from "../Collapsible";
import { InfoIcon } from "../icons";
import { formatTime, round } from "../../lib/format";

interface InfoCardProps {
  info: AudioInfo;
  processingSec: number;
}

export function InfoCard({ info, processingSec }: InfoCardProps) {
  const channelLabel =
    info.channels === 1 ? "Mono" : info.channels === 2 ? "Stereo" : `${info.channels} ch`;

  const overview = (
    <>
      <b>{formatTime(info.durationSec)}</b> · {(info.sampleRate / 1000).toFixed(1)} kHz ·{" "}
      {channelLabel}
    </>
  );

  // Collapsed preview: a compact single-row strip of the key source facts
  // (codec already encodes the bit depth, so it's not repeated).
  const preview = (
    <div className="preview-facts">
      <span className="preview-fact">
        <b>{formatTime(info.durationSec)}</b>
      </span>
      <span className="preview-fact">
        <b>{(info.sampleRate / 1000).toFixed(1)}</b> kHz
      </span>
      <span className="preview-fact">
        <b>{channelLabel}</b>
      </span>
      <span className="preview-fact">
        <b>{info.codec}</b>
      </span>
    </div>
  );

  return (
    <Collapsible
      title="File"
      icon={<InfoIcon />}
      kicker="source"
      overview={overview}
      preview={preview}
      storageKey="info"
    >
      <div className="dz-file" style={{ marginBottom: 14 }}>
        <span className="fname" title={info.filename} style={{ wordBreak: "break-all" }}>
          {info.filename}
        </span>
      </div>
      <div className="metric-grid">
        <Metric label="Duration" value={formatTime(info.durationSec)} />
        <Metric label="Sample Rate" value={(info.sampleRate / 1000).toFixed(1)} unit="kHz" />
        <Metric label="Channels" value={channelLabel} />
        <Metric
          label="Bit Depth"
          value={info.bitDepth !== null ? `${info.bitDepth}` : "—"}
          unit={info.bitDepth !== null ? "bit" : undefined}
        />
        <Metric label="Codec" value={info.codec} />
        <Metric label="Processed in" value={round(processingSec, 2)} unit="s" />
      </div>
    </Collapsible>
  );
}
