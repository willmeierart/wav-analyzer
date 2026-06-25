import { useCallback, useEffect, useRef, useState } from "react";
import type {
  CounterfactualReport,
  CounterfactualSuggestion,
} from "@wav-analyzer/shared";
import { Collapsible } from "../Collapsible";
import { AlertIcon, GaugeIcon } from "../icons";
import { round, scoreColor } from "../../lib/format";
import { ApiError, computeCounterfactuals } from "../../api/client";

interface WhatWouldHelpCardProps {
  /**
   * sha256 of the source audio (the same key history/deep use). Required to
   * compute on the SERVER-STORED audio without a re-upload. When null there's no
   * way to fetch the audio, so the card invites the user to re-upload.
   */
  fileHash: string | null;
  /** Stable track identity — changing it resets the card to idle. */
  trackKey: string;
}

type Phase = "idle" | "running" | "done" | "error";

/** Format a metric value with its unit (e.g. "2.10x", "-14.0 dB", "0.18"). */
function fmtMetric(value: number, unit: string): string {
  const digits = unit === "dB" ? 1 : 2;
  const num = round(value, digits);
  if (!unit) return num;
  return unit === "dB" ? `${num} ${unit}` : `${num}${unit}`;
}

/** One measured corrective-move suggestion rendered as a before -> after. */
function SuggestionRow({ s }: { s: CounterfactualSuggestion }) {
  const subDelta = s.subScoreAfter - s.subScoreBefore;
  const improved = subDelta > 0.05;
  const afterColor = scoreColor(s.subScoreAfter);
  return (
    <div className="cf-suggestion">
      <div className="cf-suggestion-head">
        <span className="cf-issue">{s.issue}</span>
        <span className="cf-move" title={s.paramDetails}>
          {s.move}
        </span>
      </div>

      <div className="cf-deltas">
        <div className="cf-delta">
          <span className="cf-delta-label">{s.metric}</span>
          <span className="cf-delta-values">
            <span className="cf-before">{fmtMetric(s.before, s.unit)}</span>
            <span className="cf-arrow" aria-hidden>
              →
            </span>
            <span className="cf-after">{fmtMetric(s.after, s.unit)}</span>
          </span>
        </div>

        <div className="cf-delta">
          <span className="cf-delta-label">{s.subScore} sub-score</span>
          <span className="cf-delta-values">
            <span className="cf-before">{round(s.subScoreBefore, 0)}</span>
            <span className="cf-arrow" aria-hidden>
              →
            </span>
            <span className="cf-after" style={{ color: afterColor }}>
              {round(s.subScoreAfter, 0)}
            </span>
            {improved && (
              <span className="cf-gain" style={{ color: "var(--good)" }}>
                +{round(subDelta, 1)}
              </span>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}

/**
 * "What would help" — an ON-DEMAND, hallucination-safe card that, for the
 * user's own track, applies ONE targeted corrective DSP move per top flagged
 * issue, re-runs the relevant fast analysis server-side, and shows the MEASURED
 * before -> after for the affected metric + quality sub-score. Every number is
 * measured; the move language is technique-suggestive, not prescriptive. It is
 * auxiliary and never changes the base grade, so it stays opt-in (it costs CPU).
 */
export function WhatWouldHelpCard({ fileHash, trackKey }: WhatWouldHelpCardProps) {
  // Start in the loading state when we already have a hash to compute against —
  // the auto-run effect below fires immediately, so there's no idle flash.
  const [phase, setPhase] = useState<Phase>(() => (fileHash ? "running" : "idle"));
  const [report, setReport] = useState<CounterfactualReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(
    async (force = false) => {
      if (!fileHash) return;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setPhase("running");
      setError(null);
      try {
        const result = await computeCounterfactuals(fileHash, {
          force,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setReport(result);
        setPhase("done");
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : "Could not compute what would help.",
        );
        setPhase("error");
      }
    },
    [fileHash],
  );

  // Auto-run on open for the user's OWN track (this card is never rendered for
  // references — they're suppressed server-side anyway), so the measured "what
  // would help" appears with NO manual click. The endpoint caches by content
  // hash, so the first view computes once and every repeat view is served
  // instantly from that cache. Re-runs when the track (trackKey) or its hash
  // changes; resetting + aborting here keeps a stale result from lingering and
  // makes navigating away mid-compute race-safe (the in-flight request aborts).
  useEffect(() => {
    abortRef.current?.abort();
    setReport(null);
    setError(null);
    if (fileHash) {
      void run();
    } else {
      setPhase("idle");
    }
    return () => abortRef.current?.abort();
  }, [trackKey, fileHash, run]);

  const count = report?.suggestions.length ?? 0;
  const overview =
    phase === "done"
      ? count > 0
        ? `${count} measured corrective move${count === 1 ? "" : "s"}`
        : "No fixable issues flagged"
      : "Measured estimates of corrective moves";

  return (
    <Collapsible
      title="What would help"
      icon={<GaugeIcon />}
      kicker="on-demand · measured"
      overview={overview}
      storageKey="counterfactuals"
      className="cf-card"
    >
      <p className="cf-intro">
        For your track&apos;s top flagged issues, we apply one targeted corrective
        move to your audio, re-run the analysis, and show the{" "}
        <b>measured</b> before&nbsp;→&nbsp;after. These are estimates of what each
        single technique would do — measured, not promised — so treat them as
        techniques to try.
      </p>

      {phase === "idle" && !fileHash && (
        <div className="cf-actions">
          <p className="muted" style={{ margin: 0 }}>
            This runs on the originally uploaded audio. Re-upload this track to
            compute what would help.
          </p>
        </div>
      )}

      {(phase === "running" || (phase === "idle" && !!fileHash)) && (
        <div className="deep-status">
          <span className="spinner" />
          <span>Applying corrective moves and re-measuring…</span>
        </div>
      )}

      {phase === "error" && (
        <div className="cf-actions">
          <div className="error-banner" role="alert">
            <AlertIcon />
            <span>{error}</span>
          </div>
          <button type="button" className="btn" onClick={() => run()}>
            Try again
          </button>
        </div>
      )}

      {phase === "done" && report && (
        <>
          {count > 0 ? (
            <div className="cf-list">
              {report.suggestions.map((s, i) => (
                <SuggestionRow key={i} s={s} />
              ))}
            </div>
          ) : (
            <p className="muted">
              {report.note ||
                "None of the corrective-move issues are flagged for this track — nothing to project."}
            </p>
          )}
          {count > 0 && report.note && <p className="cf-note">{report.note}</p>}
          <div className="cf-actions">
            <button type="button" className="btn ghost" onClick={() => run(true)}>
              Recompute
            </button>
          </div>
        </>
      )}
    </Collapsible>
  );
}
