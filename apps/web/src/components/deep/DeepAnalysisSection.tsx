import { useCallback, useEffect, useRef, useState } from "react";
import type { DeepAnalysisReport, DeepJobState } from "@wav-analyzer/shared";
import {
  ApiError,
  getDeepResult,
  pollDeepJob,
  startDeepJob,
  startDeepJobByHash,
} from "../../api/client";
import { Card } from "../Card";
import { AlertIcon, SpectrumIcon } from "../icons";
import { round, scoreColor } from "../../lib/format";
import { StemReportView } from "./StemReportView";
import { StoryReportView } from "./StoryReportView";
import { StemDensityCard } from "./StemDensityCard";
import { CohesionReportView } from "./CohesionReportView";
import { EmbeddingReportView } from "./EmbeddingReportView";

interface DeepAnalysisSectionProps {
  /**
   * Stable identity of the track on screen. Changing it resets the section, so
   * navigating between tracks never shows a stale deep result.
   */
  trackKey: string;
  /** The live uploaded File, when present — required to START a new deep job. */
  file: File | null;
  /** sha256 of the source audio, when known (e.g. recalled history) — lets us
   *  recall a cached deep result instantly without re-running the slow pass. */
  fileHash: string | null;
  /** Whether the server has an LLM configured (gates the opt-in story-AI toggle). */
  llmAvailable: boolean;
  /** True when the viewed track is a library reference (gold standard). Drops
   *  every judgment-flavored deep surface (refined-quality grade/recommendations,
   *  prescriptive mud/masking framing) so a reference reads as descriptive only. */
  isReference?: boolean;
}

type Phase = "idle" | "checking" | "running" | "done" | "error";

/** Callbacks the shared run helper uses to push live state back to the section. */
interface DeepRunSinks {
  isCurrent: () => boolean;
  setPhase: (p: Phase) => void;
  setStage: (s: string | null) => void;
  setProgress: (p: number | null) => void;
  setReport: (r: DeepAnalysisReport) => void;
  setError: (msg: string) => void;
}

/**
 * Shared probe → start → poll routine, used by BOTH the automatic run (on every
 * track view) and the manual force re-run. It is pure w.r.t. React state: the
 * caller owns the AbortController + monotonic seq guard and exposes them via
 * {@link DeepRunSinks.isCurrent}, so a superseded/aborted run never commits.
 *
 * `useLlm` is passed explicitly: automatic runs ALWAYS pass `false` (local
 * Demucs + CLAP only, no token cost). Only an explicit manual re-run may pass
 * `true` to opt into the LLM story rephrase.
 */
async function executeDeepRun(
  opts: {
    file: File | null;
    hash: string | null;
    force: boolean;
    useLlm: boolean;
    signal: AbortSignal;
  },
  sinks: DeepRunSinks,
): Promise<void> {
  const { file, hash, force, useLlm, signal } = opts;
  const { isCurrent } = sinks;
  try {
    // 1) Instant path: a cached current-version result for this content hash.
    // Skipped when forcing a recompute (the user wants to bypass the cache).
    if (!force && hash) {
      sinks.setPhase("checking");
      const cached = await getDeepResult(hash, signal);
      if (!isCurrent()) return;
      if (cached) {
        sinks.setReport(cached);
        sinks.setPhase("done");
        return;
      }
    }

    // 2) Queue + poll the slow job. Prefer a live File (fresh upload); else run
    // on the server-stored audio by content hash (recalled / reference).
    let job: DeepJobState;
    if (file) {
      sinks.setPhase("running");
      sinks.setStage("Uploading");
      job = await startDeepJob(file, useLlm, signal, { force });
    } else if (hash) {
      sinks.setPhase("running");
      sinks.setStage("Starting");
      job = await startDeepJobByHash(hash, { useLlm, force }, signal);
    } else {
      sinks.setPhase("error");
      sinks.setError(
        "Deep analysis needs the audio. Re-upload this track from the library to run it.",
      );
      return;
    }
    if (!isCurrent()) return;
    sinks.setStage(job.stage || "Queued");

    const result = await pollDeepJob(job.jobId, {
      signal,
      onProgress: (s) => {
        if (!isCurrent()) return;
        sinks.setStage(s.stage || s.status);
        sinks.setProgress(Number.isFinite(s.progress) ? s.progress : null);
      },
    });
    if (!isCurrent()) return;
    sinks.setReport(result);
    sinks.setPhase("done");
  } catch (err) {
    if (!isCurrent()) return;
    if (err instanceof DOMException && err.name === "AbortError") return;
    sinks.setPhase("error");
    sinks.setError(
      err instanceof ApiError
        ? err.message
        : err instanceof Error
          ? err.message
          : "Deep analysis failed.",
    );
  }
}

/**
 * Additive "Deep analysis (ML)" section. The fast report is never touched. It
 * now runs AUTOMATICALLY whenever a track's Analysis view is shown: it probes
 * the by-hash cache first (instant when present) and, on a miss, kicks off the
 * slow local Demucs + CLAP job and streams live stage/progress. The models are
 * local (no token cost), so auto-running is free — but the optional LLM story
 * rephrase DOES cost tokens, so automatic runs ALWAYS pass `useLlm=false`. The
 * LLM rephrase stays a separate, explicit manual opt-in (a forced re-run).
 */
export function DeepAnalysisSection({
  trackKey,
  file,
  fileHash,
  llmAvailable,
  isReference = false,
}: DeepAnalysisSectionProps) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [report, setReport] = useState<DeepAnalysisReport | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [stage, setStage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [useLlm, setUseLlm] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  // Monotonic guard so a superseded async run can never commit its result.
  const seqRef = useRef(0);

  // Open a fresh run slot: abort any in-flight run, mint a new AbortController +
  // seq, and return both plus an `isCurrent()` the helper uses to discard stale
  // commits. Centralizing this keeps the auto-effect and manual buttons in sync.
  const beginRun = useCallback(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++seqRef.current;
    setError(null);
    setProgress(null);
    setStage(null);
    const sinks: DeepRunSinks = {
      isCurrent: () => !controller.signal.aborted && seq === seqRef.current,
      setPhase,
      setStage,
      setProgress,
      setReport,
      setError,
    };
    return { controller, sinks };
  }, []);

  // AUTO-RUN. Keyed on the track identity (trackKey) plus the inputs a run needs
  // (fileHash, file), so it fires exactly once per track and re-fires only when
  // the track — or a late-arriving reference hash — changes. Switching tracks
  // aborts the prior run cleanly. Re-renders that don't change these deps never
  // re-fire, so a single in-flight job is never double-started. Automatic runs
  // are always useLlm=false (local models only — no token cost).
  useEffect(() => {
    const { controller, sinks } = beginRun();
    setReport(null);

    // No audio yet: nothing to probe or run. For references the content hash is
    // fetched asynchronously, so this effect re-fires once it lands. Until then
    // (or when there is genuinely no audio) sit in a graceful idle state.
    if (!file && !fileHash) {
      setPhase("idle");
      return () => controller.abort();
    }

    void executeDeepRun(
      {
        file,
        hash: fileHash,
        force: false,
        useLlm: false,
        signal: controller.signal,
      },
      sinks,
    );

    return () => controller.abort();
  }, [trackKey, fileHash, file, beginRun]);

  // Manual run, used for the force re-run and the error/idle fallback trigger.
  // `withLlm` opts into the token-costing LLM story rephrase — only ever from an
  // explicit click, never automatically.
  const run = useCallback(
    ({ force = false, withLlm = false }: { force?: boolean; withLlm?: boolean } = {}) => {
      const { controller, sinks } = beginRun();
      // A fresh upload may already know its hash from the prior result, letting
      // a forced re-run recompute from server-stored audio without the File.
      const hash = fileHash ?? report?.fileHash ?? null;
      void executeDeepRun(
        {
          file,
          hash,
          force,
          useLlm: llmAvailable ? withLlm : false,
          signal: controller.signal,
        },
        sinks,
      );
    },
    [beginRun, file, fileHash, report, llmAvailable],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    seqRef.current += 1;
    setPhase(report ? "done" : "idle");
    setProgress(null);
    setStage(null);
  }, [report]);

  const pct = progress === null ? null : Math.round(progress * 100);

  return (
    <Card
      title="Deep analysis (ML)"
      icon={<SpectrumIcon />}
      kicker="automatic · stem separation"
      className="deep-card span-2"
    >
      {/* ---- IDLE: graceful fallback ------------------------------------- */}
      {/* Deep analysis now runs automatically when a track is shown, so this
          state only appears when there's no audio to run on, or after a manual
          cancel — it offers a way to (re)trigger rather than the old opt-in. */}
      {phase === "idle" && (
        <div className="deep-intro">
          <p className="deep-intro-lead">
            Deep analysis runs automatically: Demucs separates the mix into
            drums / bass / lead·melody / other, then per-stem metrics, a track story,
            a cohesion read and CLAP learned-perception descriptors are derived.
            It takes <b>~1–2&nbsp;min</b> and is cached, so a re-view is instant.
          </p>
          {file || fileHash ? (
            <div className="deep-intro-actions">
              <button type="button" className="btn primary" onClick={() => run()}>
                Run deep analysis · stem separation ~1–2 min
              </button>
            </div>
          ) : (
            <p className="muted" style={{ margin: "10px 2px 0" }}>
              Tip: deep analysis runs on the originally uploaded audio. Re-upload
              this track from the library to run it.
            </p>
          )}
        </div>
      )}

      {/* ---- CHECKING: quiet cache probe -------------------------------- */}
      {phase === "checking" && (
        <div className="deep-status">
          <span className="spinner" />
          <span>Checking for a cached deep analysis…</span>
        </div>
      )}

      {/* ---- RUNNING: live, non-frozen progress ------------------------- */}
      {phase === "running" && (
        <div className="deep-running">
          <div className="deep-status">
            <span className="spinner" />
            <span>{stage ?? "Working"}…</span>
          </div>
          {pct !== null ? (
            <div className="progress" aria-label={`${pct}%`}>
              <span style={{ width: `${pct}%` }} />
            </div>
          ) : (
            <div className="progress indeterminate" aria-hidden>
              <span />
            </div>
          )}
          <p className="muted" style={{ margin: 0 }}>
            Separating stems and computing embeddings on the server — this is the
            slow, heavy pass. You can keep using the rest of the report meanwhile.
          </p>
          <button type="button" className="btn ghost" onClick={cancel}>
            Cancel
          </button>
        </div>
      )}

      {/* ---- ERROR ------------------------------------------------------ */}
      {phase === "error" && (
        <div className="deep-running">
          <div className="error-banner" role="alert">
            <AlertIcon />
            <span>{error}</span>
          </div>
          <button type="button" className="btn" onClick={() => run()}>
            Try again
          </button>
        </div>
      )}

      {/* ---- DONE: the rendered report ---------------------------------- */}
      {phase === "done" && report && (
        <>
          <DeepReportBody report={report} isReference={isReference} />
          <div className="deep-rerun">
            <button
              type="button"
              className="btn ghost"
              onClick={() => run({ force: true, withLlm: useLlm })}
              title="Recompute the deep layer from the server-stored audio, ignoring the cache"
            >
              Re-run · recompute from stored audio
            </button>
            {llmAvailable && (
              <label
                className="ai-toggle-mini"
                title="Re-run the deep pass with the AI rewriting the deterministic track-story prose (separate, opt-in token cost — never applied automatically)"
              >
                <input
                  type="checkbox"
                  checked={useLlm}
                  onChange={(e) => setUseLlm(e.target.checked)}
                />
                <span>Apply AI to track story on re-run</span>
              </label>
            )}
            <span className="muted">
              Bypasses the cache — use after tweaking the deep layer.
            </span>
          </div>
        </>
      )}
    </Card>
  );
}

/** The rendered DeepAnalysisReport: refined quality, stems, story, cohesion, embeddings. */
function DeepReportBody({
  report,
  isReference,
}: {
  report: DeepAnalysisReport;
  isReference: boolean;
}) {
  return (
    <div className="deep-report">
      <div className="deep-report-head">
        <span className="chip">v{report.deepAnalysisVersion}</span>
        <span className="chip">{round(report.processingSec, 1)} s</span>
        <span className="muted">Cached by content hash — re-views are instant.</span>
      </div>

      {/* The deep-refined quality is a grade + recommendations (a verdict), so
          it's omitted entirely for references — they're descriptive exemplars. */}
      {!isReference && report.quality && (
        <div className="deep-callout refined">
          <div className="deep-callout-title">
            Deep-refined quality
            <span
              className="refined-grade"
              style={{ color: scoreColor(report.quality.overallScore) }}
            >
              {report.quality.grade} · {Math.round(report.quality.overallScore)}
            </span>
          </div>
          <p>
            The fast tonal-mud quality score, sharpened with the precise per-stem
            mud / masking localization below. The fast report&apos;s score is left
            unchanged.
          </p>
          {report.quality.recommendations.length > 0 && (
            <ul className="recommendations" style={{ marginTop: 10 }}>
              {report.quality.recommendations.slice(0, 4).map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      <StemReportView stems={report.stems} isReference={isReference} />
      <StoryReportView story={report.story} />
      <StemDensityCard story={report.story} />
      <CohesionReportView cohesion={report.cohesion} />
      <EmbeddingReportView embeddings={report.embeddings} isReference={isReference} />
    </div>
  );
}
