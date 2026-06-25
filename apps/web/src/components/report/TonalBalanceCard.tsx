import type { StructureReport, Transition } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { MiniSegments } from "../previews";
import { TonalHeatmap, mudCss } from "../charts/TonalHeatmap";
import { SpectrumIcon } from "../icons";
import { formatTime } from "../../lib/format";

interface TonalBalanceCardProps {
  structure: StructureReport;
}

const MUD_GOOD = 1.6;
const MUD_FAIL = 2.6;

/**
 * Flagship "tonal balance over time" card — wraps the {@link TonalHeatmap} in
 * the standard collapsible pattern. The collapsed preview is a shrunk MUD LANE
 * (cool→hot per section), and the overview names the muddiest moment so the
 * takeaway reads at a glance before the card is even opened.
 */
export function TonalBalanceCard({ structure }: TonalBalanceCardProps) {
  const sections = structure.sections ?? [];
  const muddy = sections
    .map((s) => ({ s, mud: s.features?.mudRatio ?? 0 }))
    .filter((x) => x.mud > 0);
  const worst = muddy.reduce(
    (acc, x) => (x.mud > acc.mud ? x : acc),
    { s: sections[0], mud: 0 },
  );

  const overview =
    worst.mud > MUD_GOOD ? (
      <>
        muddiest in the <b>{worst.s?.label}</b> @ {formatTime(worst.s?.startSec ?? 0)} ·{" "}
        {worst.mud.toFixed(2)}x
      </>
    ) : muddy.length > 0 ? (
      <>
        <b>clean low-mids</b> across the arrangement (peak {worst.mud.toFixed(2)}x)
      </>
    ) : (
      <>per-section tonal map</>
    );

  const preview =
    muddy.length > 0 ? (
      <MiniSegments
        segments={sections.map((s) => ({
          frac: Math.max(s.endSec - s.startSec, 0.0001),
          color: mudCss(s.features?.mudRatio ?? 0),
          title: `${s.label} · ${formatTime(s.startSec)}–${formatTime(s.endSec)} · ${(
            s.features?.mudRatio ?? 0
          ).toFixed(2)}x low-mid/mid`,
        }))}
      />
    ) : undefined;

  const transitions: Transition[] = structure.transitions ?? [];

  return (
    <Collapsible
      title="Tonal balance over time"
      icon={<SpectrumIcon />}
      kicker="tonal · over time"
      overview={overview}
      preview={preview}
      storageKey="tonal-heatmap"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        How the frequency balance evolves across the track. Each column is a section;
        bands run high (top) to low (bottom). The <b>MUD lane</b> shows the 250-500 Hz
        low-mid energy against the core mids — green is clean, hot red is muddy (the
        grade judges mud in the loud body sections, so a muddy drop can&apos;t hide
        behind a clean intro). Hover for the full band breakdown; click to seek.
      </p>
      <TonalHeatmap
        sections={sections}
        durationSec={structure.durationSec}
        transitions={transitions}
      />
      <p className="muted" style={{ fontSize: "0.8rem" }}>
        Clean low-mid/mid sits ≤ {MUD_GOOD.toFixed(1)}x; a section reads boxy/muddy as it
        climbs toward {MUD_FAIL.toFixed(1)}x. Below ~0.7x reads thin / scooped.
      </p>
    </Collapsible>
  );
}
