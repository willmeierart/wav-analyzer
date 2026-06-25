import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BAND_COLORS,
  type AnalysisReport,
  type ComparisonReport,
  type JobState,
} from "@wav-analyzer/shared";
import {
  analyze,
  analyzeViaJob,
  compare,
  compareWithReference,
  getConfig,
  getHistoryReport,
  getReferenceDeepHash,
  getReferenceReport,
  health,
  historyAudioUrl,
  reevalTarget,
  referenceAudioUrl,
  resolveHistoryIdByHash,
  ApiError,
  type CompareTarget,
} from "./api/client";
import { Upload } from "./components/Upload";
import { BatchQueue, type BatchItem } from "./components/BatchQueue";
import { ReferenceUpload } from "./components/ReferenceUpload";
import { CompareReferencePicker } from "./components/CompareReferencePicker";
import { ReferenceLibrary } from "./components/ReferenceLibrary";
import { GenreTargetSelect } from "./components/GenreTargetSelect";
import { HistoryPanel } from "./components/HistoryPanel";
import { MixRatingControl } from "./components/MixLabelControl";
import { ReferenceNotes } from "./components/ReferenceNotes";
import { ComparisonView } from "./components/ComparisonView";
import { WaveformCanvas } from "./components/WaveformCanvas";
import { PlayerBar } from "./components/PlayerBar";
import {
  usePlaybackControls,
  usePlaybackState,
  type PlaybackTrack,
} from "./playback/PlaybackContext";
import { Card } from "./components/Card";
import { CollapsibleGroup, ExpandCollapseAll } from "./components/Collapsible";
import { useAppRouter, type Route } from "./useAppRouter";
import { AssessmentList } from "./components/AssessmentList";
import { WaveIcon } from "./components/icons";
import { InfoCard } from "./components/report/InfoCard";
import { QualityCard } from "./components/report/QualityCard";
import { WhatWouldHelpCard } from "./components/report/WhatWouldHelpCard";
import { LoudnessCard } from "./components/report/LoudnessCard";
import { SpectrumCard } from "./components/report/SpectrumCard";
import { StereoCard } from "./components/report/StereoCard";
import { StructureCard } from "./components/report/StructureCard";
import { TonalBalanceCard } from "./components/report/TonalBalanceCard";
import { MusicalCard } from "./components/report/MusicalCard";
import { TransientCard } from "./components/report/TransientCard";
import { BandStereoCard } from "./components/report/BandStereoCard";
import { MacroDynamicsCard } from "./components/report/MacroDynamicsCard";
import { TensionReleaseCard } from "./components/report/TensionReleaseCard";
import { RhythmDensityCard } from "./components/report/RhythmDensityCard";
import { DeepAnalysisSection } from "./components/deep/DeepAnalysisSection";

type HealthState = "pending" | "ok" | "down";
type Page = "home" | "detail";
type View = "analyze" | "compare";

/** Files above this size use the async job endpoint with progress polling. */
const ASYNC_THRESHOLD_BYTES = 48 * 1024 * 1024;

/** How many critique tracks to analyze in parallel in a multi-file batch.
 * Analysis is CPU-heavy server-side, so we cap concurrency rather than firing
 * every file at once — mirrors the reference library's ingest pump. */
const BATCH_CONCURRENCY = 2;

/** Max attempts (1 initial + up to 3 retries) per batch item before giving up.
 * The dev API runs under uvicorn `--reload`: any backend edit restarts the
 * process and WIPES the in-memory job store, so an in-flight async job id 404s
 * as "Job not found" (and sync requests drop their connection) until the new
 * process is up. Each attempt starts FRESH — a brand-new job / request — so we
 * transparently ride out a mid-batch restart instead of failing the track. */
const BATCH_MAX_ATTEMPTS = 4;

/** Hard ceiling on a single attempt. Generous (real masters analyze in tens of
 * seconds, even minutes for long files), but bounds a hung job / wedged worker
 * so an item can't spin forever — on timeout we abort that attempt and start a
 * fresh one (then ultimately fail with a clear message). */
const BATCH_ATTEMPT_TIMEOUT_MS = 6 * 60 * 1000;

/** abort-aware delay used for retry backoff. Rejects with AbortError if the
 * item's controller fires (cancel/remove) while we're waiting to retry. */
const delay = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const id = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(id);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });

/** A transient failure is one a fresh attempt can recover from: the engine
 * restarting (its in-memory job store is wiped, so an in-flight job id 404s),
 * a dropped connection (network error, status 0), or a gateway hiccup while a
 * new worker boots. Real failures (415 unsupported, 413 too large, 500 bad
 * audio) are NOT retried — they'd just fail the same way. */
function isTransientBatchError(err: unknown): boolean {
  if (err instanceof ApiError) {
    return (
      err.status === 0 ||
      err.status === 404 ||
      err.status === 502 ||
      err.status === 503 ||
      err.status === 504
    );
  }
  return false;
}

/** Map a final (post-retry) batch failure to a clear, actionable message. */
function friendlyBatchError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 404) {
      return "The analysis engine restarted before this track finished — retry it.";
    }
    if (err.status === 0) {
      return "Lost connection to the analysis engine — retry this track.";
    }
    if (err.status === 502 || err.status === 503 || err.status === 504) {
      return "The analysis engine is unavailable right now — retry this track.";
    }
    return err.message;
  }
  if (err instanceof Error) return err.message;
  return "Analysis failed.";
}

let batchKeySeq = 0;
const nextBatchKey = () => `batch-${Date.now()}-${batchKeySeq++}`;

const rgb = (c: readonly [number, number, number]) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

/**
 * A report is only safe to render once every section the UI reads is present
 * AND the waveform peaks have arrived. Reference reports are computed lazily on
 * the server on first request, so a fresh click can briefly return a partial /
 * still-processing shape — rendering against that previously blanked the page.
 */
function isRenderableReport(r: AnalysisReport | null): r is AnalysisReport {
  return (
    !!r &&
    !!r.info &&
    !!r.waveform &&
    Array.isArray(r.waveform.peak) &&
    r.waveform.peak.length > 0 &&
    Array.isArray(r.waveform.low) &&
    Array.isArray(r.waveform.mid) &&
    Array.isArray(r.waveform.high) &&
    !!r.structure &&
    !!r.quality &&
    !!r.loudness &&
    !!r.spectral &&
    !!r.stereo &&
    !!r.musical &&
    Array.isArray(r.summary)
  );
}

export function App() {
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [stage, setStage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [healthState, setHealthState] = useState<HealthState>("pending");

  // Top-level navigation: the HOME/landing page (upload + genre target +
  // reference library + history) vs the DETAIL page (a single track's full
  // analysis). Plain state switching — no router dependency.
  const [page, setPage] = useState<Page>("home");

  // Within the DETAIL page: the single-track "Analyze" report vs the
  // reference-track "Compare" view.
  const [view, setView] = useState<View>("analyze");

  // Reference-library selection: the ticked subset whose averaged spectrum is
  // the genre target. Empty => the built-in synthetic curve (the default).
  const [selectedRefIds, setSelectedRefIds] = useState<string[]>([]);

  // Built-in genre preset id (overridden when references are selected; null =>
  // built-in default curve).
  const [genreTargetId, setGenreTargetId] = useState<string | null>(null);

  // App config + AI narrative toggle. `useLlm` defaults on but only matters
  // (and the toggle only renders) when the server reports an LLM is available.
  const [llmAvailable, setLlmAvailable] = useState(false);
  const [useLlm, setUseLlm] = useState(true);

  // History recall: bumped after each analysis to reload the HistoryPanel.
  // `recalledId` marks that the current report came from saved history (so we
  // play its cached audio URL rather than a live File).
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);
  const [recalledId, setRecalledId] = useState<string | null>(null);

  // sha256 of the current detail track's source audio, when known (recalled
  // history rows carry it). Lets the opt-in deep section recall a cached deep
  // result instantly; null for fresh uploads / references (a job computes it).
  const [deepFileHash, setDeepFileHash] = useState<string | null>(null);

  // When a library reference is opened in the Analyze view, its id drives the
  // unified player's source (the cached reference audio URL). Mirrors
  // `recalledId` for history items; only one of the two is set at a time.
  const [refViewId, setRefViewId] = useState<string | null>(null);

  // Reference-track comparison state (independent of single-track analysis).
  const [comparison, setComparison] = useState<ComparisonReport | null>(null);
  const [referenceName, setReferenceName] = useState<string | null>(null);
  const [cmpBusy, setCmpBusy] = useState(false);
  const [cmpProgress, setCmpProgress] = useState<number | null>(null);
  const [cmpStage, setCmpStage] = useState<string | null>(null);
  const [cmpError, setCmpError] = useState<string | null>(null);

  // True while a reference/history report is being fetched (and possibly
  // lazily computed) on the server — gates the report view so it never renders
  // against an in-flight / partial result.
  const [reportLoading, setReportLoading] = useState(false);

  // True while a RECALLED track is being re-evaluated against the currently
  // selected reference-average / genre target (a cheap, target-only server
  // recompute — see the re-eval effect below). Drives a subtle inline spinner so
  // the user knows the tonal target / grade is being refreshed for the new
  // selection without blocking the rest of the report.
  const [reevaling, setReevaling] = useState(false);

  // Multi-file critique batch: when several tracks are uploaded at once we stay
  // on HOME and analyze them through a concurrency-limited pump, showing
  // per-file progress. The single-file flow (one upload) is untouched and still
  // navigates straight to the detail page.
  const [batch, setBatch] = useState<BatchItem[]>([]);
  // Scheduling state lives in refs so the pump never reads stale closures:
  // `batchPendingRef` is the work queue, `batchActiveRef` the in-flight count,
  // and `batchControllersRef` maps each item to its abort controller.
  const batchPendingRef = useRef<BatchItem[]>([]);
  const batchActiveRef = useRef(0);
  const batchControllersRef = useRef<Map<string, AbortController>>(new Map());

  const abortRef = useRef<AbortController | null>(null);
  const cmpAbortRef = useRef<AbortController | null>(null);
  // Monotonic token: every report-producing action bumps it, and async
  // handlers only commit their result if they're still the latest request.
  // This kills the race where a slow first-click resolves after a newer one.
  const reportSeqRef = useRef(0);

  // Late-bound handle to the URL router's push/replace. The report-producing
  // actions below are declared BEFORE the router (which reconciles via them),
  // so they reach it through this ref — populated once the router is created.
  const navRef = useRef<{
    push: (route: Route) => void;
    replace: (route: Route) => void;
  } | null>(null);

  // Global playback engine. App only consumes the stable controls (so it never
  // re-renders on the 60 fps playhead) plus the active track (to reserve space
  // for the docked player bar — a rare, discrete change).
  const playback = usePlaybackControls();
  const { track: activeTrack } = usePlaybackState();

  // The single "detail" track shown on the Analyze/Compare report. The bottom
  // player is LOCKED to this track: whenever the loaded report changes (new
  // analysis, history recall, or reference "View analysis"), it becomes active.
  const detailTrack = useMemo<PlaybackTrack | null>(() => {
    if (!report) return null;
    const id = recalledId
      ? `history:${recalledId}`
      : refViewId
        ? `reference:${refViewId}`
        : file
          ? `upload:${file.name}:${file.size}:${file.lastModified}`
          : `report:${report.info.filename}`;
    return {
      id,
      title: report.info.filename,
      kind: "detail",
      file: file ?? null,
      src: file
        ? null
        : recalledId
          ? historyAudioUrl(recalledId)
          : refViewId
            ? referenceAudioUrl(refViewId)
            : null,
      waveform: report.waveform,
      structure: report.structure,
    };
  }, [report, file, recalledId, refViewId]);

  useEffect(() => {
    if (detailTrack) playback.setTrack(detailTrack);
  }, [detailTrack, playback]);

  useEffect(() => {
    let active = true;
    const probe = async () => {
      const ok = await health();
      if (active) setHealthState(ok ? "ok" : "down");
    };
    void probe();
    const id = setInterval(probe, 15000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getConfig(controller.signal)
      .then((cfg) => setLlmAvailable(cfg.llmAvailable))
      .catch(() => {
        // Config unavailable (e.g. engine offline) — hide the AI toggle.
        if (!controller.signal.aborted) setLlmAvailable(false);
      });
    return () => controller.abort();
  }, []);

  // Reset everything back to the HOME/landing view. Bumping the sequence token
  // and aborting in-flight fetches means a late response can't re-open a report
  // behind us. This is the single source of truth for "return home" and is
  // wired to BOTH the browser Back button (via popstate) and the in-app back
  // button — so neither ever unloads the SPA.
  const backToList = useCallback(() => {
    abortRef.current?.abort();
    cmpAbortRef.current?.abort();
    reportSeqRef.current += 1;
    setPage("home");
    setView("analyze");
    setReport(null);
    setReportLoading(false);
    setRefViewId(null);
    setRecalledId(null);
    setDeepFileHash(null);
    setFile(null);
    setFileName(null);
    setError(null);
    setComparison(null);
    setReferenceName(null);
    setCmpError(null);
    if (typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  const runAnalysis = useCallback(
    async (selected: File, refIds: string[] = selectedRefIds) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++reportSeqRef.current;

      setView("analyze");
      setReportLoading(false);
      setFile(selected);
      setFileName(selected.name);
      setRecalledId(null);
      setRefViewId(null);
      setDeepFileHash(null);
      setError(null);
      setReport(null);
      // A new primary track invalidates any prior comparison.
      cmpAbortRef.current?.abort();
      setComparison(null);
      setReferenceName(null);
      setCmpError(null);
      setBusy(true);
      setProgress(0);
      setStage("Uploading");

      try {
        let result: AnalysisReport;
        // The async job path can't carry a corpus target, so when references
        // are selected we always use the synchronous endpoint (which does).
        if (refIds.length === 0 && selected.size > ASYNC_THRESHOLD_BYTES) {
          setProgress(null);
          result = await analyzeViaJob(selected, {
            signal: controller.signal,
            onProgress: (job: JobState) => {
              setStage(job.stage || job.status);
              setProgress(Number.isFinite(job.progress) ? job.progress : null);
            },
          });
        } else {
          result = await analyze(selected, {
            signal: controller.signal,
            targetReferenceIds: refIds,
            // Server precedence: references > genre preset > built-in default,
            // so the preset only takes effect when nothing is ticked.
            genreTargetId: refIds.length === 0 ? genreTargetId ?? undefined : undefined,
            useLlm: llmAvailable ? useLlm : undefined,
            onProgress: (frac) => {
              setProgress(frac);
              setStage(frac >= 1 ? "Analyzing" : "Uploading");
            },
          });
        }
        if (seq !== reportSeqRef.current) return;
        setReport(result);
        // The backend now stamps `fileHash` on every fresh analysis. Adopt it so
        // the deep section probes the by-hash cache (and instantly RECALLS a
        // cached deep result) instead of always re-queuing the slow pass when a
        // track whose deep result is already cached at the current version is
        // re-viewed. Older reports without a hash leave deep at idle (null).
        setDeepFileHash(result.fileHash ?? null);
        setStage(null);
        // A finished analysis opens its dedicated detail page.
        setPage("detail");
        // The server auto-saves every analysis — reload the history panel.
        setHistoryRefreshKey((k) => k + 1);
        // Land on a real `/track/:id` so refresh/deep-link stays on this track.
        // The autosave (deduped by content hash) completes before `/api/analyze`
        // returns, so its history id is resolvable now; we keep the live `File`
        // for playback and only stamp the URL (a Back-able entry from HOME).
        if (result.fileHash) {
          void resolveHistoryIdByHash(result.fileHash).then((id) => {
            if (id && seq === reportSeqRef.current) {
              navRef.current?.push({ kind: "track", id });
            }
          });
        }
      } catch (err) {
        if (seq !== reportSeqRef.current) return;
        if (err instanceof DOMException && err.name === "AbortError") {
          // user cancelled — leave UI in idle state silently
        } else if (err instanceof ApiError) {
          setError(err.message);
        } else if (err instanceof Error) {
          setError(err.message);
        } else {
          setError("Unexpected error during analysis.");
        }
      } finally {
        setBusy(false);
        setProgress(null);
        abortRef.current = null;
      }
    },
    [selectedRefIds, genreTargetId, llmAvailable, useLlm],
  );

  /* ----------------------------------------- multi-file critique batch ---- */

  const setBatchItem = useCallback(
    (key: string, patch: Partial<BatchItem>) => {
      setBatch((prev) =>
        prev.map((it) => (it.key === key ? { ...it, ...patch } : it)),
      );
    },
    [],
  );

  // Analyze ONE batch item with built-in resilience to a backend reload. Each
  // attempt runs the SAME single-file path (sync endpoint, or the async job for
  // large files with no corpus target) from scratch — so a retry always submits
  // a BRAND-NEW job rather than re-polling a job id the restarted process has
  // forgotten ("Job not found"). Transient failures (job-not-found 404, dropped
  // connection, gateway hiccup) back off and start over up to BATCH_MAX_ATTEMPTS;
  // real failures (unsupported/too-large/bad-audio) surface immediately.
  const runBatchItem = useCallback(
    async (item: BatchItem, controller: AbortController): Promise<AnalysisReport> => {
      // The async job path can't carry a corpus target, so files are only sent
      // through it when no references are selected (matching runAnalysis).
      const useAsync =
        item.refIds.length === 0 && item.file.size > ASYNC_THRESHOLD_BYTES;

      let lastErr: unknown;
      for (let attempt = 1; attempt <= BATCH_MAX_ATTEMPTS; attempt++) {
        // Each attempt gets its OWN controller so a per-attempt timeout can
        // abort just this try (and we then start fresh) without tripping the
        // master controller, which stays reserved for a real user cancel.
        const attemptController = new AbortController();
        const onMasterAbort = () => attemptController.abort();
        if (controller.signal.aborted) attemptController.abort();
        else controller.signal.addEventListener("abort", onMasterAbort, { once: true });
        let timedOut = false;
        const timer = setTimeout(() => {
          timedOut = true;
          attemptController.abort();
        }, BATCH_ATTEMPT_TIMEOUT_MS);

        try {
          if (useAsync) {
            return await analyzeViaJob(item.file, {
              signal: attemptController.signal,
              onProgress: (job: JobState) =>
                setBatchItem(item.key, {
                  status: "analyzing",
                  stage: job.stage || job.status,
                  progress: Number.isFinite(job.progress) ? job.progress : null,
                  error: undefined,
                }),
            });
          }
          return await analyze(item.file, {
            signal: attemptController.signal,
            targetReferenceIds: item.refIds,
            genreTargetId:
              item.refIds.length === 0
                ? item.genreTargetId ?? undefined
                : undefined,
            useLlm: llmAvailable ? item.useLlm : undefined,
            onProgress: (frac) =>
              setBatchItem(item.key, {
                status: "analyzing",
                progress: frac,
                stage: frac >= 1 ? "Analyzing" : "Uploading",
                error: undefined,
              }),
          });
        } catch (err) {
          // The MASTER signal firing means the user cancelled/removed this item
          // — final, never retried. (Check the master signal, not the error,
          // since a timeout abort surfaces as the same AbortError.)
          if (controller.signal.aborted) {
            throw new DOMException("Aborted", "AbortError");
          }
          // Our own timeout aborted this attempt → treat as a retryable stall.
          lastErr = timedOut
            ? new ApiError(
                "Timed out waiting for the analysis engine.",
                504,
              )
            : err;
          // A user abort that somehow isn't the master signal: still bail out.
          if (
            !timedOut &&
            err instanceof DOMException &&
            err.name === "AbortError"
          ) {
            throw err;
          }
          // Out of attempts, or a non-recoverable error → surface it.
          if (attempt >= BATCH_MAX_ATTEMPTS || !isTransientBatchError(lastErr)) {
            throw lastErr;
          }
          // The engine is most likely mid-reload (its job store was wiped) or
          // wedged. Show a reconnecting note, back off, then start the whole
          // attempt over — a fresh analyze()/analyzeViaJob() submits a NEW job.
          const backoff = Math.min(1500 * 2 ** (attempt - 1), 8000);
          setBatchItem(item.key, {
            status: "analyzing",
            progress: null,
            stage: `Engine restarted — retrying (${attempt}/${BATCH_MAX_ATTEMPTS - 1})…`,
            error: undefined,
          });
          // Propagates AbortError if the item is cancelled during backoff.
          await delay(backoff, controller.signal);
        } finally {
          clearTimeout(timer);
          controller.signal.removeEventListener("abort", onMasterAbort);
        }
      }
      throw lastErr ?? new ApiError("Analysis failed.", 0);
    },
    [llmAvailable, setBatchItem],
  );

  // Concurrency-limited pump: keep up to BATCH_CONCURRENCY analyses in flight,
  // pulling from the ref-backed queue. The server auto-saves each finished
  // analysis to history with content-hash dedupe. One slow/bad file never
  // blocks the others, and a mid-batch engine restart is retried per item
  // rather than nuking the whole queue.
  const pumpBatch = useCallback(() => {
    while (
      batchActiveRef.current < BATCH_CONCURRENCY &&
      batchPendingRef.current.length > 0
    ) {
      const item = batchPendingRef.current.shift()!;
      batchActiveRef.current += 1;
      setBatchItem(item.key, {
        status: "analyzing",
        progress: 0,
        stage: "Uploading",
        error: undefined,
      });

      const controller = new AbortController();
      batchControllersRef.current.set(item.key, controller);

      runBatchItem(item, controller)
        .then((result) => {
          setBatchItem(item.key, {
            status: "done",
            progress: 1,
            stage: null,
            report: result,
            error: undefined,
          });
          // The server auto-saved this analysis — reload the history panel so
          // the finished track also shows up there.
          setHistoryRefreshKey((k) => k + 1);
        })
        .catch((err) => {
          // A cancelled/removed item was aborted on purpose — drop silently.
          if (err instanceof DOMException && err.name === "AbortError") return;
          setBatchItem(item.key, {
            status: "error",
            progress: null,
            stage: null,
            error: friendlyBatchError(err),
          });
        })
        .finally(() => {
          batchControllersRef.current.delete(item.key);
          batchActiveRef.current -= 1;
          pumpBatch();
        });
    }
  }, [runBatchItem, setBatchItem]);

  // Snapshot the current target/AI settings onto each item at enqueue time so a
  // later change to the genre target or AI toggle can't retroactively alter an
  // already-queued batch (and so retries reuse the original settings).
  const runBatch = useCallback(
    (files: File[]) => {
      const items: BatchItem[] = files.map((file) => ({
        key: nextBatchKey(),
        file,
        name: file.name,
        status: "queued",
        progress: null,
        refIds: selectedRefIds,
        genreTargetId,
        useLlm,
      }));
      setBatch((prev) => [...prev, ...items]);
      batchPendingRef.current.push(...items);
      pumpBatch();
    },
    [selectedRefIds, genreTargetId, useLlm, pumpBatch],
  );

  // Open a finished batch item's full analysis on the detail page, reusing its
  // in-memory report + live File (so playback, deep analysis, and compare all
  // work without a re-upload). Mirrors the tail of runAnalysis. The batch list
  // is left intact so the user can return and open the others.
  const openBatchItem = useCallback(
    (item: BatchItem) => {
      if (!item.report) return;
      abortRef.current?.abort();
      cmpAbortRef.current?.abort();
      reportSeqRef.current += 1;

      setView("analyze");
      setReportLoading(false);
      setFile(item.file);
      setFileName(item.report.info.filename);
      setRecalledId(null);
      setRefViewId(null);
      setDeepFileHash(item.report.fileHash ?? null);
      setError(null);
      setComparison(null);
      setReferenceName(null);
      setCmpError(null);
      setReport(item.report);
      setPage("detail");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
      // Stamp a real `/track/:id` (the batch item was auto-saved to history) so
      // refresh/deep-link stays on this track; the live `File` drives playback.
      const seq = reportSeqRef.current;
      if (item.report.fileHash) {
        void resolveHistoryIdByHash(item.report.fileHash).then((id) => {
          if (id && seq === reportSeqRef.current) {
            navRef.current?.push({ kind: "track", id });
          }
        });
      }
    },
    [],
  );

  const retryBatchItem = useCallback(
    (key: string) => {
      setBatch((prev) => {
        const item = prev.find((it) => it.key === key);
        if (item) {
          batchPendingRef.current.push({
            ...item,
            status: "queued",
            progress: null,
            error: undefined,
            report: undefined,
          });
        }
        return prev.map((it) =>
          it.key === key
            ? { ...it, status: "queued", progress: null, error: undefined }
            : it,
        );
      });
      pumpBatch();
    },
    [pumpBatch],
  );

  // Cancel an in-flight/queued item (abort + remove) or remove a finished one.
  const dismissBatchItem = useCallback((key: string) => {
    batchControllersRef.current.get(key)?.abort();
    batchControllersRef.current.delete(key);
    batchPendingRef.current = batchPendingRef.current.filter(
      (it) => it.key !== key,
    );
    setBatch((prev) => prev.filter((it) => it.key !== key));
  }, []);

  const clearFinishedBatch = useCallback(() => {
    setBatch((prev) =>
      prev.filter(
        (it) => it.status === "queued" || it.status === "analyzing",
      ),
    );
  }, []);

  const onRecall = useCallback(async (id: string, fileHashHint: string | null = null) => {
    abortRef.current?.abort();
    cmpAbortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++reportSeqRef.current;

    setView("analyze");
    setDeepFileHash(fileHashHint);
    // Show the detail page in its loading state. The URL is owned by the
    // caller/router (a click pushes `/track/:id`; a popstate/deep-link is
    // already there), so this loader never pushes history itself.
    setPage("detail");
    setError(null);
    setComparison(null);
    setReferenceName(null);
    setCmpError(null);
    setReport(null);
    setReportLoading(true);
    try {
      const recalled = await getHistoryReport(id, controller.signal);
      if (controller.signal.aborted || seq !== reportSeqRef.current) return;
      if (!isRenderableReport(recalled)) {
        setRecalledId(null);
        // Nothing renderable — fall back to HOME so the notice is visible, and
        // normalize the URL so a refresh doesn't re-hit the dead track.
        setPage("home");
        navRef.current?.replace({ kind: "home" });
        setError("This saved analysis isn't ready yet — try again in a moment.");
        return;
      }
      setReport(recalled);
      // Prefer the hash carried by the saved report itself (authoritative);
      // fall back to the history-row hint passed in. Either way the deep section
      // can recall a cached deep result for this track without re-separating.
      setDeepFileHash(recalled.fileHash ?? fileHashHint ?? null);
      // Recalled reports have no original File — play the cached audio URL.
      setFile(null);
      setFileName(recalled.info.filename);
      setRecalledId(id);
      setRefViewId(null);
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      if (controller.signal.aborted || seq !== reportSeqRef.current) return;
      if (err instanceof DOMException && err.name === "AbortError") return;
      setRecalledId(null);
      setPage("home");
      navRef.current?.replace({ kind: "home" });
      setError(err instanceof Error ? err.message : "Could not recall that analysis.");
    } finally {
      if (seq === reportSeqRef.current) setReportLoading(false);
    }
  }, []);

  // Open a library reference track's FULL analysis in the Analyze view — the
  // same complete report a normal upload/history-recall produces, with its
  // cached audio wired into the unified waveform player. Mirrors `onRecall`.
  //
  // The server computes + caches a reference's report lazily on first request,
  // so the FIRST click on a never-viewed entry can be slow or briefly return a
  // partial shape. We await with cancellation, ignore superseded responses, and
  // refuse to render anything that isn't a complete report.
  const onViewReference = useCallback(async (id: string) => {
    abortRef.current?.abort();
    cmpAbortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++reportSeqRef.current;

    setView("analyze");
    setDeepFileHash(null);
    // Show the detail page in its loading state. The URL (`/reference/:id`) is
    // owned by the caller/router, so this loader never pushes history itself.
    setPage("detail");
    setError(null);
    setComparison(null);
    setReferenceName(null);
    setCmpError(null);
    setReport(null);
    setReportLoading(true);
    try {
      const rep = await getReferenceReport(id, controller.signal);
      if (controller.signal.aborted || seq !== reportSeqRef.current) return;
      if (!isRenderableReport(rep)) {
        setRefViewId(null);
        // Nothing renderable — fall back to HOME so the notice is visible, and
        // normalize the URL so a refresh doesn't re-hit the unready reference.
        setPage("home");
        navRef.current?.replace({ kind: "home" });
        setError(
          "This reference is still being prepared. Give it a moment and click View analysis again.",
        );
        return;
      }
      setReport(rep);
      // No live File — the player streams the reference's cached audio URL.
      setFile(null);
      setFileName(rep.info.filename);
      setRecalledId(null);
      setRefViewId(id);
      // References store a transcoded WAV (no persisted hash), so fetch its
      // content hash so the deep section can probe/run deep on the stored audio
      // without a re-upload. Best-effort: failure just leaves deep opt-in idle.
      getReferenceDeepHash(id, controller.signal)
        .then((h) => {
          if (controller.signal.aborted || seq !== reportSeqRef.current) return;
          setDeepFileHash(h);
        })
        .catch(() => {});
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      if (controller.signal.aborted || seq !== reportSeqRef.current) return;
      if (err instanceof DOMException && err.name === "AbortError") return;
      setRefViewId(null);
      setPage("home");
      navRef.current?.replace({ kind: "home" });
      setError(err instanceof Error ? err.message : "Could not open that reference's analysis.");
    } finally {
      if (seq === reportSeqRef.current) setReportLoading(false);
    }
  }, []);

  // Reconcile the app to a URL the browser navigated to (initial load / deep
  // link / Back / Forward). The loaders above never push history, so this is
  // the single place the URL drives state: HOME resets, a `/track/:id` hydrates
  // by fetching the saved report from the server (so refresh stays on the
  // track), and `/reference/:id` opens the library reference. Loads are
  // race-safe via the existing seq/abort token, so Back mid-load can't error.
  const handleRoute = useCallback(
    (route: Route) => {
      if (route.kind === "home") {
        backToList();
      } else if (route.kind === "track") {
        void onRecall(route.id);
      } else {
        void onViewReference(route.id);
      }
    },
    [backToList, onRecall, onViewReference],
  );

  const router = useAppRouter(handleRoute);
  // Expose push/replace to the report-producing actions declared above.
  navRef.current = { push: router.push, replace: router.replace };
  const goBack = router.goBack;

  // Click wrappers: push the real path FIRST (Back-able entry from HOME), then
  // load. Browser Back/Forward go through `handleRoute` instead (no push).
  const openHistory = useCallback(
    (id: string, fileHashHint: string | null = null) => {
      router.push({ kind: "track", id });
      void onRecall(id, fileHashHint);
    },
    [router, onRecall],
  );
  const openReference = useCallback(
    (id: string) => {
      router.push({ kind: "reference", id });
      void onViewReference(id);
    },
    [router, onViewReference],
  );

  // Recall-vs-reference re-evaluation: when viewing a track RECALLED from history
  // and the user has a tonal target selected (a reference average, or a genre
  // preset when nothing is ticked), re-evaluate the recalled track's tonal target
  // against that selection so its target curve, targetDeviation and tonal
  // sub-score reflect the chosen references — not the (default/stored) target it
  // was originally analyzed against. This is the cheap server path (stored
  // spectrum re-scored against the new target; no audio reload), and it matches
  // what a fresh analyze against the same references would produce.
  //
  // Guards: references (gold standards) are never re-evaluated; a freshly
  // uploaded track already analyzes against the selection (recalledId is null
  // there), so this is recall-only; and with NO selection we leave the stored
  // report untouched (the trustworthy default — existing behavior). It re-runs
  // whenever the selection changes while a recalled track is in view.
  useEffect(() => {
    // `refViewId !== null` === a library reference is in view (the `isReference`
    // derived flag is declared later in render, so test the source directly).
    if (!recalledId || refViewId !== null || reportLoading) return;
    const hasSelection = selectedRefIds.length > 0 || !!genreTargetId;
    if (!hasSelection) return;

    const controller = new AbortController();
    const seq = reportSeqRef.current;
    let active = true;
    setReevaling(true);
    reevalTarget(recalledId, {
      targetReferenceIds: selectedRefIds,
      // Server precedence mirrors analyze: references > genre preset > default,
      // so the preset only applies when nothing is ticked.
      genreTargetId:
        selectedRefIds.length === 0 ? genreTargetId ?? undefined : undefined,
      signal: controller.signal,
    })
      .then((updated) => {
        if (!active || controller.signal.aborted) return;
        if (seq !== reportSeqRef.current) return; // a newer report won the race
        if (!isRenderableReport(updated)) return;
        setReport(updated);
      })
      .catch(() => {
        // Best-effort: a failed re-eval simply leaves the stored report's
        // default-target evaluation in place rather than blocking the view.
      })
      .finally(() => {
        if (active && seq === reportSeqRef.current) setReevaling(false);
      });

    return () => {
      active = false;
      controller.abort();
      setReevaling(false);
    };
  }, [recalledId, refViewId, reportLoading, selectedRefIds, genreTargetId]);

  const reanalyzeWithTarget = useCallback(() => {
    if (file) void runAnalysis(file, selectedRefIds);
  }, [file, selectedRefIds, runAnalysis]);

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    setBusy(false);
    setStage(null);
    setProgress(null);
  }, []);

  // Identity of the current track for a comparison. Prefers reusing an
  // already-computed report (a recalled history id, or the content hash of a
  // freshly-analyzed track) so a track WITHOUT a live `File` (recalled from
  // history / never re-uploaded) can still be compared. The raw `File` is only
  // the fallback when no server-side identity is available.
  const compareTarget = useMemo<CompareTarget>(
    () => ({ file, historyId: recalledId, fileHash: deepFileHash }),
    [file, recalledId, deepFileHash],
  );
  const hasCompareTarget = !!(file || recalledId || deepFileHash);

  const runComparison = useCallback(
    async (reference: File) => {
      if (!hasCompareTarget) return;
      cmpAbortRef.current?.abort();
      const controller = new AbortController();
      cmpAbortRef.current = controller;

      setReferenceName(reference.name);
      setCmpError(null);
      setComparison(null);
      setCmpBusy(true);
      setCmpProgress(0);
      setCmpStage("Uploading");

      try {
        const res = await compare(compareTarget, reference, {
          signal: controller.signal,
          onProgress: (frac) => {
            setCmpProgress(frac);
            setCmpStage(frac >= 1 ? "Analyzing both tracks" : "Uploading");
          },
        });
        // Keep the target's full single-track report in sync with the diff.
        setReport(res.target);
        setComparison(res.comparison);
        setCmpStage(null);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          // user cancelled — leave UI idle silently
        } else if (err instanceof Error) {
          setCmpError(err.message);
        } else {
          setCmpError("Unexpected error during comparison.");
        }
      } finally {
        setCmpBusy(false);
        setCmpProgress(null);
        cmpAbortRef.current = null;
      }
    },
    [hasCompareTarget, compareTarget],
  );

  // Compare the uploaded target mix against an EXISTING library reference (by
  // id): the reference's cached report is reused server-side (no re-upload, no
  // re-separation) and the SAME structured diff is rendered. Mirrors
  // `runComparison`, only the request differs. Opt-in LLM stays OFF here so a
  // passive compare never incurs a surprise paid call.
  const runComparisonWithReference = useCallback(
    async (referenceId: string, refName: string) => {
      if (!hasCompareTarget) return;
      cmpAbortRef.current?.abort();
      const controller = new AbortController();
      cmpAbortRef.current = controller;

      setReferenceName(refName);
      setCmpError(null);
      setComparison(null);
      setCmpBusy(true);
      setCmpProgress(0);
      setCmpStage("Uploading");

      try {
        const res = await compareWithReference(compareTarget, referenceId, {
          signal: controller.signal,
          onProgress: (frac) => {
            setCmpProgress(frac);
            setCmpStage(frac >= 1 ? "Analyzing your track" : "Uploading");
          },
        });
        // Keep the target's full single-track report in sync with the diff.
        setReport(res.target);
        setComparison(res.comparison);
        setCmpStage(null);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          // user cancelled — leave UI idle silently
        } else if (err instanceof Error) {
          setCmpError(err.message);
        } else {
          setCmpError("Unexpected error during comparison.");
        }
      } finally {
        setCmpBusy(false);
        setCmpProgress(null);
        cmpAbortRef.current = null;
      }
    },
    [hasCompareTarget, compareTarget],
  );

  const cancelComparison = useCallback(() => {
    cmpAbortRef.current?.abort();
    setCmpBusy(false);
    setCmpStage(null);
    setCmpProgress(null);
  }, []);

  const clearComparison = useCallback(() => {
    cmpAbortRef.current?.abort();
    setComparison(null);
    setReferenceName(null);
    setCmpError(null);
  }, []);

  // The detail track is a library REFERENCE (gold standard) when it was opened
  // via "View analysis" from the library — `refViewId` is the single source of
  // truth (it's set only on that path and cleared on every other). A reference
  // is a descriptive exemplar, never something to judge/grade/recommend against,
  // so this boolean neutralizes every judgment-flavored surface and gates the
  // Compare affordance below.
  const isReference = refViewId !== null;

  return (
    <div className={`app ${activeTrack ? "has-player" : ""}`}>
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark">
            <WaveIcon size={22} />
          </span>
          <div>
            <div className="brand-title">WAV Analyzer</div>
            <div className="brand-sub">mixdown &amp; arrangement intelligence</div>
          </div>
        </div>
        <div className="header-status" title={`Analysis engine: ${healthState}`}>
          <span className={`dot ${healthState}`} />
          {healthState === "ok"
            ? "engine online"
            : healthState === "down"
              ? "engine offline"
              : "checking engine…"}
        </div>
      </header>

      {page === "home" && (
        <>
          <Upload
            onFile={runAnalysis}
            onFiles={runBatch}
            busy={busy}
            progress={progress}
            stage={stage}
            error={error}
            fileName={fileName}
            onCancel={cancel}
            showAiToggle={llmAvailable}
            useLlm={useLlm}
            onUseLlmChange={setUseLlm}
          />

          <BatchQueue
            items={batch}
            onOpen={openBatchItem}
            onRetry={retryBatchItem}
            onDismiss={dismissBatchItem}
            onClearFinished={clearFinishedBatch}
          />

          <div className="analysis-controls" style={{ marginTop: 18 }}>
            <GenreTargetSelect
              value={genreTargetId}
              onChange={setGenreTargetId}
              overridden={selectedRefIds.length > 0}
              disabled={busy}
            />
          </div>

          <div className="layout-split" style={{ marginTop: 18 }}>
            <ReferenceLibrary
              selectedIds={selectedRefIds}
              onSelectionChange={setSelectedRefIds}
              canReanalyze={!!file && !busy}
              onReanalyze={reanalyzeWithTarget}
              reanalyzing={busy}
              onViewAnalysis={openReference}
              activeId={refViewId}
            />
            <HistoryPanel
              refreshKey={historyRefreshKey}
              onRecall={openHistory}
              activeId={recalledId}
            />
          </div>
        </>
      )}

      {page === "detail" && (
        <>
          <div className="detail-back-row" style={{ marginBottom: 18 }}>
            <button type="button" className="btn ghost detail-back" onClick={goBack}>
              <span aria-hidden>←</span> Back to library
            </button>
            <nav className="view-nav" aria-label="Views" style={{ marginBottom: 0 }}>
              <button
                type="button"
                className={`view-tab ${view === "analyze" ? "active" : ""}`}
                onClick={() => setView("analyze")}
              >
                Analysis
              </button>
              {/* A reference is the gold standard — its own detail view never
                  offers Compare (no reference-vs-reference diff). Uploaded
                  tracks compare against references exactly as before. */}
              {!isReference && (
                <button
                  type="button"
                  className={`view-tab ${view === "compare" ? "active" : ""}`}
                  onClick={() => setView("compare")}
                >
                  Compare
                  {comparison && <span className="view-tab-dot" aria-hidden />}
                </button>
              )}
            </nav>
          </div>

          {view === "analyze" && (
            <>
              {reportLoading && (
                <Card title="Loading analysis" kicker="please wait" className="span-2">
                  <div
                    className="muted"
                    style={{ display: "flex", alignItems: "center", gap: 10, margin: 0 }}
                  >
                    <span className="spinner" />
                    Preparing this track&apos;s full analysis…
                  </div>
                </Card>
              )}

              {!reportLoading && isRenderableReport(report) && (
                <div className="stack">
                  {reevaling && (
                    <div className="reeval-note" role="status" aria-live="polite">
                      <span className="spinner" />
                      Re-evaluating the tonal target against your selected
                      reference{selectedRefIds.length > 1 ? "s" : ""}…
                    </div>
                  )}
                  {report.narrative && (
                    <section className="narrative" aria-label="Summary">
                      <div className="narrative-kicker">
                        <WaveIcon size={15} />
                        <span>The short version</span>
                      </div>
                      <p className="narrative-body">{report.narrative}</p>
                    </section>
                  )}

                  {report.summary.length > 0 && (
                    <Card title="Summary" kicker="highlights">
                      <AssessmentList assessments={report.summary} />
                    </Card>
                  )}

                  {/* User success-gradient rating (USER METADATA — never
                      affects the grade). A 1..5 "how realized does this mix
                      feel" rating for the user's own tracks; omitted for library
                      references (exemplars, not something the user rates). Keyed
                      by content hash so it attaches retroactively + feeds the
                      offline ordinal classifier re-tune. */}
                  {!isReference && (
                    <MixRatingControl
                      fileHash={deepFileHash}
                      onChange={() => setHistoryRefreshKey((k) => k + 1)}
                    />
                  )}

                  {/* References are gold standards the app never judges, so the
                      ONLY subjective signal is the USER's own note on WHY it's a
                      gold standard. Keyed by reference id (survives recompute),
                      with a cheap cached LLM parse into "valued traits". */}
                  {isReference && refViewId && (
                    <ReferenceNotes referenceId={refViewId} />
                  )}

                  <Card
                    title="Waveform"
                    icon={<WaveIcon />}
                    kicker="3-band · rekordbox"
                    className="waveform-card span-2"
                  >
                    {detailTrack && (
                      <WaveformCanvas
                        waveform={report.waveform}
                        structure={report.structure}
                        track={detailTrack}
                        variant="full"
                      />
                    )}
                    <WaveformLegend />
                  </Card>

                  {/* Progressive disclosure: every detailed module is
                      collapsible (showing just a data-derived headline when
                      collapsed) so the page reads calm at a glance — the human
                      Summary/Narrative and the Waveform explorer above stay
                      always-visible for orientation. Quality is the one card
                      left open by default; the rest default collapsed and
                      remember their state. */}
                  <CollapsibleGroup>
                    <div className="section-toolbar">
                      <span className="section-toolbar-label">Detailed analysis</span>
                      <ExpandCollapseAll />
                    </div>

                    {/* Equal-column grid of preview tiles. Collapsed, each tile
                        shows its mini-graphic at a similar height so they pack
                        into tidy rows; an expanded card spans the full row width
                        (see .report-grid CSS) so detail reflows without ragged
                        gaps. Spectral & Arrangement now live in the same grid as
                        preview tiles and expand to full-width like the rest. */}
                    <div className="report-grid">
                      <InfoCard info={report.info} processingSec={report.processingSec} />
                      {/* The composite quality score IS a grade/verdict, so it is
                          omitted for references — they're exemplars, not graded. */}
                      {!isReference && <QualityCard quality={report.quality} defaultOpen />}
                      {/* On-demand, measured "what would help" projections — own
                          tracks only (never references — they're exemplars). */}
                      {!isReference && (
                        <WhatWouldHelpCard
                          fileHash={deepFileHash}
                          trackKey={detailTrack?.id ?? report.info.filename}
                        />
                      )}
                      <LoudnessCard loudness={report.loudness} />
                      <MacroDynamicsCard
                        loudness={report.loudness}
                        structure={report.structure}
                      />
                      <MusicalCard musical={report.musical} />
                      <StereoCard stereo={report.stereo} />
                      <BandStereoCard stereo={report.stereo} />
                      {report.transient && (
                        <TransientCard
                          transient={report.transient}
                          sections={report.structure.sections}
                          isReference={isReference}
                        />
                      )}
                      {report.transient && (
                        <RhythmDensityCard
                          transient={report.transient}
                          sections={report.structure.sections}
                        />
                      )}
                      <SpectrumCard spectral={report.spectral} />
                      <TonalBalanceCard structure={report.structure} />
                      <StructureCard structure={report.structure} />
                      <TensionReleaseCard structure={report.structure} />
                    </div>

                    <DeepAnalysisSection
                      trackKey={detailTrack?.id ?? report.info.filename}
                      file={file}
                      fileHash={deepFileHash}
                      llmAvailable={llmAvailable}
                      isReference={isReference}
                    />
                  </CollapsibleGroup>
                </div>
              )}
            </>
          )}

          {view === "compare" && !isReference && (
            <div className="stack">
              <CompareReferencePicker
                onCompare={runComparisonWithReference}
                disabled={!hasCompareTarget || busy}
                busy={cmpBusy}
              />

              <div className="compare-or">
                <span className="compare-or-line" />
                <span className="compare-or-text">or</span>
                <span className="compare-or-line" />
              </div>

              <ReferenceUpload
                onReference={runComparison}
                disabled={!hasCompareTarget || busy}
                busy={cmpBusy}
                progress={cmpProgress}
                stage={cmpStage}
                error={cmpError}
                referenceName={referenceName}
                onCancel={cancelComparison}
                onClear={comparison ? clearComparison : undefined}
              />

              {comparison && (
                <div style={{ marginTop: 8 }}>
                  <ComparisonView comparison={comparison} />
                </div>
              )}
            </div>
          )}
        </>
      )}

      <PlayerBar />
    </div>
  );
}

function WaveformLegend() {
  return (
    <div className="legend">
      <span className="legend-group">
        <span className="legend-sw" style={{ background: rgb(BAND_COLORS.low) }} /> Low (sub / bass)
      </span>
      <span className="legend-group">
        <span className="legend-sw" style={{ background: rgb(BAND_COLORS.mid) }} /> Mid (body / lead)
      </span>
      <span className="legend-group">
        <span className="legend-sw" style={{ background: rgb(BAND_COLORS.high) }} /> High (hats / air)
      </span>
      <span className="legend-group" style={{ marginLeft: "auto" }}>
        <span className="badge measured" style={{ padding: "2px 8px" }}>
          <span className="badge-kind">measured</span>
        </span>
        objective &amp; standards-based
      </span>
      <span className="legend-group">
        <span className="badge inferred" style={{ padding: "2px 8px" }}>
          <span className="badge-kind">inferred</span>
        </span>
        heuristic estimate
      </span>
    </div>
  );
}
