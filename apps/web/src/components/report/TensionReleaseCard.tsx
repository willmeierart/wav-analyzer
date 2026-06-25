import { useMemo } from "react";
import type { StructureReport, Transition, TransitionKind } from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { LineChart, type LineMarker } from "../charts/LineChart";
import { MiniBars } from "../previews";
import { StructureIcon } from "../icons";
import { formatTime, round } from "../../lib/format";
import { curveMeanInRange } from "../../lib/series";
import { usePlaybackControls } from "../../playback/PlaybackContext";

interface TensionReleaseCardProps {
  structure: StructureReport;
}

const TRANSITION_STYLE: Record<TransitionKind, { color: string; glyph: string; verb: string }> = {
  drop: { color: "var(--bad)", glyph: "●", verb: "drop" },
  lift: { color: "var(--warn)", glyph: "↗", verb: "lift" },
  build: { color: "var(--warn)", glyph: "▲", verb: "build" },
};

function transitionStyle(kind: TransitionKind) {
  return TRANSITION_STYLE[kind] ?? TRANSITION_STYLE.drop;
}

/**
 * "Build / drop slope & tension-release" — the energy ramp into each detected
 * transition, sized by the measured energy lift across the boundary
 * (`Transition.stepDb`). It answers "how hard does each drop hit?" by reading
 * the steepness of the build → release the structure pass already detected.
 * Only renders when discrete transitions are present.
 */
export function TensionReleaseCard({ structure }: TensionReleaseCardProps) {
  const { seek } = usePlaybackControls();

  const transitions: Transition[] = useMemo(
    () => (structure.transitions ?? []).filter((t) => Number.isFinite(t.timeSec)),
    [structure.transitions],
  );

  // Pre/post energy around each boundary contextualizes the lift (the release).
  const rows = useMemo(
    () =>
      transitions.map((t) => {
        const pre = curveMeanInRange(structure.energyCurve, t.timeSec - 6, t.timeSec);
        const post = curveMeanInRange(structure.energyCurve, t.timeSec, t.timeSec + 6);
        return { t, pre, post };
      }),
    [transitions, structure.energyCurve],
  );

  if (transitions.length === 0) return null;

  const stepValues = transitions
    .map((t) => t.stepDb)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const maxStep = stepValues.length > 0 ? Math.max(...stepValues, 1) : 0;
  const biggest = rows.reduce<{ t: Transition; pre: number; post: number } | null>(
    (acc, r) =>
      typeof r.t.stepDb === "number" && (!acc || r.t.stepDb > (acc.t.stepDb ?? -Infinity)) ? r : acc,
    null,
  );

  const markers: LineMarker[] = transitions.map((t) => ({
    time: t.timeSec,
    color: transitionStyle(t.kind).color,
    label: t.kind,
  }));

  const overview =
    biggest && typeof biggest.t.stepDb === "number" ? (
      <>
        biggest {transitionStyle(biggest.t.kind).verb} <b>+{round(biggest.t.stepDb)} dB</b> @{" "}
        {formatTime(biggest.t.timeSec)}
      </>
    ) : (
      <>
        <b>{transitions.length}</b> transition{transitions.length === 1 ? "" : "s"}
      </>
    );

  const preview =
    stepValues.length > 0 ? (
      <MiniBars
        items={transitions.map((t) => ({
          value: typeof t.stepDb === "number" ? Math.max(0.06, t.stepDb / maxStep) : 0.06,
          color: transitionStyle(t.kind).color,
          title: `${t.kind} @ ${formatTime(t.timeSec)}${
            typeof t.stepDb === "number" ? ` · +${round(t.stepDb)} dB` : ""
          }`,
        }))}
      />
    ) : undefined;

  return (
    <Collapsible
      title="Build / drop tension-release"
      icon={<StructureIcon />}
      kicker="structure · over time"
      overview={overview}
      preview={preview}
      storageKey="tension-release"
    >
      <p className="muted" style={{ marginTop: 0 }}>
        Each detected build / drop, sized by the <b>energy lift across the boundary</b> —
        the steepness of the tension-release. Markers sit on the energy curve at the exact
        moments the structure pass flagged; click to seek to any of them.
      </p>

      <div className="section-subtitle" style={{ marginTop: 0 }}>
        Energy with transition moments
      </div>
      <div className="chart-frame">
        <LineChart
          series={structure.energyCurve}
          color="var(--mid)"
          unit="dB"
          markers={markers}
          cursor
          onSeek={seek}
        />
      </div>

      <div className="section-subtitle">Tension-release by moment</div>
      <div className="stem-bands">
        {rows.map(({ t, pre, post }, i) => {
          const st = transitionStyle(t.kind);
          const hasStep = typeof t.stepDb === "number" && Number.isFinite(t.stepDb);
          const pct = hasStep && maxStep > 0 ? Math.max(6, ((t.stepDb as number) / maxStep) * 100) : 0;
          const ctx =
            Number.isFinite(pre) && Number.isFinite(post)
              ? ` · ${round(pre)} → ${round(post)} dB`
              : "";
          return (
            <button
              type="button"
              className="stem-band as-button"
              key={`tr-${i}`}
              onClick={() => seek(t.timeSec)}
              title={`${st.verb} @ ${formatTime(t.timeSec)} · ${Math.round(
                t.confidence * 100,
              )}% confidence${hasStep ? ` · +${round(t.stepDb as number)} dB lift` : ""}${ctx}`}
            >
              <span className="stem-band-label" style={{ color: st.color }}>
                {st.glyph} {st.verb}
                <span className="chip">{formatTime(t.timeSec)}</span>
              </span>
              <div className="bar" style={{ flex: 1 }}>
                <span style={{ width: `${pct}%`, background: st.color }} />
              </div>
              <span className="stem-band-val">{hasStep ? `+${round(t.stepDb as number)}` : "—"}</span>
            </button>
          );
        })}
      </div>
      {stepValues.length === 0 && (
        <p className="muted" style={{ fontSize: "0.8rem" }}>
          This (older) report records the transition moments but not their energy-lift
          magnitude — re-run the analysis to populate the per-transition step sizes.
        </p>
      )}
    </Collapsible>
  );
}
