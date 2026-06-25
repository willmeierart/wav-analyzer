import type {
  AnalysisReport,
  AppConfig,
  CompareResponse,
  CorpusTarget,
  CounterfactualReport,
  DeepAnalysisReport,
  DeepJobState,
  GenreTarget,
  HistorySummary,
  JobState,
  MixLabel,
  ReferenceNote,
  ReferenceSummary,
} from "@wav-analyzer/shared";

/**
 * Thin client for the FastAPI DSP engine. All calls use relative `/api/...`
 * URLs which Vite proxies to http://localhost:8000 in dev.
 */

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function readError(res: Response): Promise<string> {
  try {
    const data: unknown = await res.json();
    if (data && typeof data === "object") {
      const obj = data as Record<string, unknown>;
      const detail = obj.detail ?? obj.error ?? obj.message;
      if (typeof detail === "string") return detail;
    }
  } catch {
    // fall through to status text
  }
  return res.statusText || `Request failed (${res.status})`;
}

/** Liveness probe. Returns true when the engine answers with status "ok". */
export async function health(signal?: AbortSignal): Promise<boolean> {
  try {
    const res = await fetch("/api/health", { signal });
    if (!res.ok) return false;
    const data = (await res.json()) as { status?: string };
    return data.status === "ok";
  } catch {
    return false;
  }
}

/**
 * Primary path: synchronous analysis. Uploads the WAV via multipart/form-data
 * (field name `file`) and resolves with the full report.
 *
 * `onProgress` (0..1) reflects the upload phase only; the server then computes
 * for a while before responding.
 */
export function analyze(
  file: File,
  opts: {
    onProgress?: (fraction: number) => void;
    signal?: AbortSignal;
    /** Library reference ids whose average becomes the genre target curve. */
    targetReferenceIds?: string[];
    /** Built-in genre preset id; only applied when no references are selected. */
    genreTargetId?: string;
    /** Whether to use the AI/LLM for the narrative (server falls back when off). */
    useLlm?: boolean;
  } = {},
): Promise<AnalysisReport> {
  const { onProgress, signal, targetReferenceIds, genreTargetId, useLlm } = opts;

  return new Promise<AnalysisReport>((resolve, reject) => {
    const form = new FormData();
    form.append("file", file, file.name);
    if (targetReferenceIds && targetReferenceIds.length > 0) {
      form.append("targetReferenceIds", targetReferenceIds.join(","));
    }
    if (genreTargetId) {
      form.append("genreTargetId", genreTargetId);
    }
    if (useLlm !== undefined) {
      form.append("useLlm", useLlm ? "true" : "false");
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analyze");
    xhr.responseType = "json";

    if (signal) {
      if (signal.aborted) {
        xhr.abort();
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      if (onProgress && ev.lengthComputable) {
        onProgress(ev.loaded / ev.total);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as AnalysisReport);
      } else {
        const body = xhr.response as { detail?: string } | null;
        const message =
          (body && typeof body.detail === "string" && body.detail) ||
          xhr.statusText ||
          `Analysis failed (${xhr.status})`;
        reject(new ApiError(message, xhr.status));
      }
    };

    xhr.onerror = () =>
      reject(new ApiError("Network error contacting the analysis engine", 0));
    xhr.onabort = () => reject(new DOMException("Aborted", "AbortError"));

    xhr.send(form);
  });
}

/**
 * Identity of the current track being compared (always the user's own track,
 * never a reference). The server reuses an ALREADY-COMPUTED report when a
 * `historyId` or `fileHash` is given (a recalled / freshly-analyzed track), and
 * only falls back to uploading `file` when neither identity is available. This
 * is why Compare works for a track recalled from history that holds a report
 * but no `File`.
 */
export interface CompareTarget {
  /** The original uploaded audio, when still in memory (fresh analysis). */
  file?: File | null;
  /** Saved-analysis id — reuse its report via history (no re-upload). */
  historyId?: string | null;
  /** sha256 of the source audio — reuse a saved report keyed by hash. */
  fileHash?: string | null;
}

/**
 * Attach the target identity to a compare form, preferring the no-re-upload
 * paths (history id, then content hash) over re-uploading the audio. Returns
 * true when SOME target was attached, false when the descriptor is empty.
 */
function appendTarget(form: FormData, target: CompareTarget): boolean {
  if (target.historyId) {
    form.append("targetHistoryId", target.historyId);
    return true;
  }
  if (target.fileHash) {
    form.append("targetFileHash", target.fileHash);
    return true;
  }
  if (target.file) {
    form.append("target", target.file, target.file.name);
    return true;
  }
  return false;
}

/**
 * Reference comparison: diff a target track against an UPLOADED reference track
 * and get both full reports plus the structured diff. The target is reused from
 * its already-computed report when possible (recalled/analyzed track) and only
 * re-uploaded as a fallback. Synchronous, so this can take a while when audio
 * actually has to be analyzed. `onProgress` (0..1) reflects the upload phase.
 */
export function compare(
  target: CompareTarget,
  reference: File,
  opts: { onProgress?: (fraction: number) => void; signal?: AbortSignal } = {},
): Promise<CompareResponse> {
  const { onProgress, signal } = opts;

  return new Promise<CompareResponse>((resolve, reject) => {
    const form = new FormData();
    appendTarget(form, target);
    form.append("reference", reference, reference.name);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/compare");
    xhr.responseType = "json";

    if (signal) {
      if (signal.aborted) {
        xhr.abort();
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      if (onProgress && ev.lengthComputable) {
        onProgress(ev.loaded / ev.total);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as CompareResponse);
      } else {
        const body = xhr.response as { detail?: string } | null;
        const message =
          (body && typeof body.detail === "string" && body.detail) ||
          xhr.statusText ||
          `Comparison failed (${xhr.status})`;
        reject(new ApiError(message, xhr.status));
      }
    };

    xhr.onerror = () =>
      reject(new ApiError("Network error contacting the analysis engine", 0));
    xhr.onabort = () => reject(new DOMException("Aborted", "AbortError"));

    xhr.send(form);
  });
}

/**
 * Reference comparison against an EXISTING library reference (by id): upload
 * the target mix and diff it against the reference's cached/recomputed report —
 * the reference is NOT re-uploaded or re-separated server-side. Returns the same
 * `CompareResponse` shape as {@link compare}. `useLlm` is opt-in (default OFF)
 * so a passive compare never incurs a surprise paid LLM call.
 */
export function compareWithReference(
  target: CompareTarget,
  referenceId: string,
  opts: {
    onProgress?: (fraction: number) => void;
    signal?: AbortSignal;
    useLlm?: boolean;
  } = {},
): Promise<CompareResponse> {
  const { onProgress, signal, useLlm = false } = opts;

  return new Promise<CompareResponse>((resolve, reject) => {
    const form = new FormData();
    appendTarget(form, target);
    form.append("targetReferenceId", referenceId);
    form.append("useLlm", useLlm ? "true" : "false");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/compare");
    xhr.responseType = "json";

    if (signal) {
      if (signal.aborted) {
        xhr.abort();
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      if (onProgress && ev.lengthComputable) {
        onProgress(ev.loaded / ev.total);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as CompareResponse);
      } else {
        const body = xhr.response as { detail?: string } | null;
        const message =
          (body && typeof body.detail === "string" && body.detail) ||
          xhr.statusText ||
          `Comparison failed (${xhr.status})`;
        reject(new ApiError(message, xhr.status));
      }
    };

    xhr.onerror = () =>
      reject(new ApiError("Network error contacting the analysis engine", 0));
    xhr.onabort = () => reject(new DOMException("Aborted", "AbortError"));

    xhr.send(form);
  });
}

/** Submit an async job for long files. Returns the initial queued JobState. */
export async function submitJob(
  file: File,
  signal?: AbortSignal,
): Promise<JobState> {
  const form = new FormData();
  form.append("file", file, file.name);
  const res = await fetch("/api/jobs", { method: "POST", body: form, signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as JobState;
}

/** Fetch the current state of an async job. */
export async function getJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<JobState> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as JobState;
}

const sleep = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    const id = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(id);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });

/**
 * Async variant: submit a job then poll until completion. `onProgress`
 * receives the server-reported JobState (progress 0..1 + human stage label).
 */
export async function analyzeViaJob(
  file: File,
  opts: {
    onProgress?: (job: JobState) => void;
    signal?: AbortSignal;
    pollMs?: number;
  } = {},
): Promise<AnalysisReport> {
  const { onProgress, signal, pollMs = 1000 } = opts;
  const initial = await submitJob(file, signal);
  onProgress?.(initial);

  let state = initial;
  while (state.status === "queued" || state.status === "processing") {
    await sleep(pollMs, signal);
    state = await getJob(state.jobId, signal);
    onProgress?.(state);
  }

  if (state.status === "error" || !state.result) {
    throw new ApiError(state.error ?? "Analysis job failed", 0);
  }
  return state.result;
}

/* --------------------------------------------- deep ML analysis (opt-in) -- */

/**
 * Queue the heavy, opt-in deep pass (Demucs stem separation + per-stem mud +
 * track story + cohesion + CLAP embeddings). Returns the initial queued
 * `DeepJobState`; the separation runs for minutes server-side, so callers must
 * poll {@link pollDeepJob}. `useLlm` defaults OFF — the story prose stays the
 * deterministic, hallucination-safe draft unless explicitly enabled.
 */
export async function startDeepJob(
  file: File,
  useLlm = false,
  signal?: AbortSignal,
  opts: { force?: boolean } = {},
): Promise<DeepJobState> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("useLlm", useLlm ? "true" : "false");
  if (opts.force) form.append("force", "true");
  const res = await fetch("/api/deep/jobs", {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as DeepJobState;
}

/**
 * Start the heavy deep pass on SERVER-STORED audio (a recalled history track or
 * a reference) by its content hash — no re-upload. The server resolves the
 * stored file and runs the same job; poll it with {@link pollDeepJob}.
 * `useLlm` is opt-in (default OFF). `force` bypasses the cache and recomputes
 * (overwriting it) so the deep layer can be iterated on after a tweak.
 */
export async function startDeepJobByHash(
  fileHash: string,
  opts: { useLlm?: boolean; force?: boolean } = {},
  signal?: AbortSignal,
): Promise<DeepJobState> {
  const form = new FormData();
  form.append("fileHash", fileHash);
  form.append("useLlm", opts.useLlm ? "true" : "false");
  if (opts.force) form.append("force", "true");
  const res = await fetch("/api/deep/jobs/by-hash", {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as DeepJobState;
}

/** Fetch the current state of a deep-analysis job (single request). */
export async function getDeepJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<DeepJobState> {
  const res = await fetch(`/api/deep/jobs/${encodeURIComponent(jobId)}`, {
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as DeepJobState;
}

/**
 * Poll a deep-analysis job until it finishes, resolving with the final
 * `DeepAnalysisReport`. `onProgress` receives every server-reported
 * `DeepJobState` (progress 0..1 + a human stage label) so the UI can show live,
 * non-frozen feedback during the multi-minute separation.
 */
export async function pollDeepJob(
  jobId: string,
  opts: {
    onProgress?: (job: DeepJobState) => void;
    signal?: AbortSignal;
    pollMs?: number;
  } = {},
): Promise<DeepAnalysisReport> {
  const { onProgress, signal, pollMs = 1500 } = opts;
  let state = await getDeepJob(jobId, signal);
  onProgress?.(state);

  while (state.status === "queued" || state.status === "processing") {
    await sleep(pollMs, signal);
    state = await getDeepJob(jobId, signal);
    onProgress?.(state);
  }

  if (state.status === "error" || !state.result) {
    throw new ApiError(state.error ?? "Deep analysis job failed", 0);
  }
  return state.result;
}

/**
 * Recall a cached deep result by audio content hash without recomputing.
 * Resolves with the cached `DeepAnalysisReport`, or `null` when nothing is
 * cached for this hash (the server answers 404). Lets the UI offer an instant
 * result for tracks that already went through the slow pass.
 */
export async function getDeepResult(
  fileHash: string,
  signal?: AbortSignal,
): Promise<DeepAnalysisReport | null> {
  const res = await fetch(`/api/deep/result/${encodeURIComponent(fileHash)}`, {
    signal,
  });
  if (res.status === 404) return null;
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as DeepAnalysisReport;
}

/* ----------------------------------- counterfactual "what would help" ---- */

/**
 * On-demand: compute MEASURED "what would help" projections for one of the
 * user's OWN tracks (by source-audio content hash). For the track's top flagged
 * issues the server applies one targeted corrective DSP move, re-runs the
 * relevant fast analysis, and returns the measured before -> after for the
 * affected metric + quality sub-score. It costs CPU, so it is never automatic;
 * the server caches by hash so a re-view is instant (`force` recomputes). The
 * base grade is never affected. References return an empty set with a note.
 */
export async function computeCounterfactuals(
  fileHash: string,
  opts: { force?: boolean; signal?: AbortSignal } = {},
): Promise<CounterfactualReport> {
  const form = new FormData();
  if (opts.force) form.append("force", "true");
  const res = await fetch(
    `/api/counterfactuals/${encodeURIComponent(fileHash)}`,
    { method: "POST", body: form, signal: opts.signal },
  );
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as CounterfactualReport;
}

/* --------------------------------- recall-vs-reference re-evaluation ----- */

/**
 * Re-evaluate an ALREADY-SAVED track against a newly selected tonal target. For
 * a track recalled from history, the server recomputes ONLY the target-dependent
 * parts of its stored report — the tonal target curve, `targetDeviationDb` and
 * the tonal/quality sub-scores — against the selected reference-average (or genre
 * preset, or the built-in default). It is the CHEAP path: the stored measured
 * spectrum is reused and only the scoring re-runs (no audio reload, no full
 * re-analysis), so the result matches what a fresh analyze against the same
 * references would produce.
 *
 * `trackId` is the saved-history id (what a recalled track holds) or the
 * source-audio content hash. With no `targetReferenceIds`/`genreTargetId` the
 * server falls back to the trustworthy built-in default curve.
 */
export async function reevalTarget(
  trackId: string,
  opts: {
    targetReferenceIds?: string[];
    genreTargetId?: string;
    signal?: AbortSignal;
  } = {},
): Promise<AnalysisReport> {
  const form = new FormData();
  if (opts.targetReferenceIds && opts.targetReferenceIds.length > 0) {
    form.append("targetReferenceIds", opts.targetReferenceIds.join(","));
  }
  if (opts.genreTargetId) {
    form.append("genreTargetId", opts.genreTargetId);
  }
  const res = await fetch(`/api/reeval/${encodeURIComponent(trackId)}`, {
    method: "POST",
    body: form,
    signal: opts.signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as AnalysisReport;
}

/* ------------------------------------------------- reference-track library */

/** List the persistent library of trusted reference tracks. */
export async function listReferences(
  signal?: AbortSignal,
): Promise<ReferenceSummary[]> {
  const res = await fetch("/api/references", { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as ReferenceSummary[];
}

/** Upload + analyze a track and add it to the library (audio cached). */
export async function addReference(
  file: File,
  name?: string,
  signal?: AbortSignal,
): Promise<ReferenceSummary> {
  const form = new FormData();
  form.append("file", file, file.name);
  if (name && name.trim()) form.append("name", name.trim());
  const res = await fetch("/api/references", {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as ReferenceSummary;
}

/** Remove a reference (and its cached audio) from the library. */
export async function deleteReference(
  id: string,
  signal?: AbortSignal,
): Promise<boolean> {
  const res = await fetch(`/api/references/${encodeURIComponent(id)}`, {
    method: "DELETE",
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  const data = (await res.json()) as { ok?: boolean };
  return data.ok === true;
}

/** Fetch the corpus-averaged genre target for the selected reference ids. */
export async function getCorpusTarget(
  ids: string[],
  signal?: AbortSignal,
): Promise<CorpusTarget | null> {
  if (ids.length === 0) return null;
  const qs = encodeURIComponent(ids.join(","));
  const res = await fetch(`/api/references/target?ids=${qs}`, { signal });
  if (res.status === 404) return null;
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as CorpusTarget;
}

/**
 * Full analysis report for a library reference track (the same complete report
 * a normal upload produces). The server computes + caches it on first request,
 * so the first call for an older entry may take a while.
 */
export async function getReferenceReport(
  id: string,
  signal?: AbortSignal,
): Promise<AnalysisReport> {
  const res = await fetch(`/api/references/${encodeURIComponent(id)}/report`, {
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as AnalysisReport;
}

/** URL for a library reference's cached audio (for an <audio> element). */
export function referenceAudioUrl(id: string): string {
  return `/api/references/${encodeURIComponent(id)}/audio`;
}

/**
 * Content hash of a reference's cached audio — the deep-cache / probe key.
 * References store a transcoded WAV (no persisted content hash), so the UI
 * fetches this to probe a cached deep result and to run deep by-hash on the
 * stored reference audio. Resolves `null` when the reference has no audio.
 */
export async function getReferenceDeepHash(
  id: string,
  signal?: AbortSignal,
): Promise<string | null> {
  const res = await fetch(
    `/api/references/${encodeURIComponent(id)}/deep-hash`,
    { signal },
  );
  if (res.status === 404) return null;
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  const data = (await res.json()) as { fileHash?: string };
  return typeof data.fileHash === "string" ? data.fileHash : null;
}

/**
 * Read the user's freetext note for a library reference (their own words on why
 * it's a gold standard). The server always answers 200 for an existing
 * reference: an un-annotated one returns a fresh empty `ReferenceNote`. This is
 * the user's subjective take — never an app judgment of the reference.
 */
export async function getReferenceNote(
  id: string,
  signal?: AbortSignal,
): Promise<ReferenceNote> {
  const res = await fetch(`/api/references/${encodeURIComponent(id)}/note`, {
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as ReferenceNote;
}

/**
 * Set/update (or clear) the user's note for a reference. A non-empty note
 * triggers ONE small server-side LLM parse into "valued traits" (cached); an
 * unchanged note reuses cached tags and an empty note clears the entry. The
 * server derives `noteParse` itself, so only `note` need be sent. Resolves with
 * the stored shape (including the parsed tags).
 */
export async function setReferenceNote(
  id: string,
  note: string,
  signal?: AbortSignal,
): Promise<ReferenceNote> {
  const res = await fetch(`/api/references/${encodeURIComponent(id)}/note`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ note, noteParse: null, updatedAt: 0 }),
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as ReferenceNote;
}

/* ------------------------------------------------ app config + genre targets */

/** Runtime app config (e.g. whether the LLM narrative is available). */
export async function getConfig(signal?: AbortSignal): Promise<AppConfig> {
  const res = await fetch("/api/config", { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as AppConfig;
}

/** List the built-in genre/vibe target curve presets. */
export async function listGenreTargets(
  signal?: AbortSignal,
): Promise<GenreTarget[]> {
  const res = await fetch("/api/genre-targets", { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as GenreTarget[];
}

/* ------------------------------------------------------------ saved history */

/** List saved analyses, most recent first. */
export async function listHistory(
  signal?: AbortSignal,
): Promise<HistorySummary[]> {
  const res = await fetch("/api/history", { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as HistorySummary[];
}

/**
 * Resolve the saved-history id for a freshly analyzed track by its source-audio
 * content hash. Every analysis is auto-saved (deduped by hash) BEFORE
 * `/api/analyze` responds, so by the time a fresh report is in hand its history
 * row exists — this maps its `fileHash` back to the `id` that loads `/track/:id`
 * on refresh/deep-link. Returns the most-recent match (history is newest-first),
 * or null when no row carries that hash. Best-effort: callers fall back to
 * leaving the URL at HOME on failure.
 */
export async function resolveHistoryIdByHash(
  fileHash: string,
  signal?: AbortSignal,
): Promise<string | null> {
  try {
    const rows = await listHistory(signal);
    const match = rows.find((r) => r.fileHash === fileHash);
    return match ? match.id : null;
  } catch {
    return null;
  }
}

/** Recall the full report for a saved analysis. */
export async function getHistoryReport(
  id: string,
  signal?: AbortSignal,
): Promise<AnalysisReport> {
  const res = await fetch(`/api/history/${encodeURIComponent(id)}`, { signal });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as AnalysisReport;
}

/** Rename a saved analysis. */
export async function renameHistory(
  id: string,
  name: string,
  signal?: AbortSignal,
): Promise<HistorySummary> {
  const form = new FormData();
  form.append("name", name);
  const res = await fetch(`/api/history/${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: form,
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as HistorySummary;
}

/** Delete a saved analysis (and its cached audio). */
export async function deleteHistory(
  id: string,
  signal?: AbortSignal,
): Promise<boolean> {
  const res = await fetch(`/api/history/${encodeURIComponent(id)}`, {
    method: "DELETE",
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  const data = (await res.json()) as { ok?: boolean };
  return data.ok === true;
}

/** URL for a saved analysis's cached audio (for an <audio> element). */
export function historyAudioUrl(id: string): string {
  return `/api/history/${encodeURIComponent(id)}/audio`;
}

/* -------------------------------------------- user "rate the mix" labels -- */

/**
 * Read the user's "rate the mix" label for a track by source-audio content
 * hash. The server always answers 200: an UNLABELED / WIP track returns a fresh
 * empty `MixLabel` (`status: null`), so callers get one stable shape. These are
 * USER METADATA and never affect the analysis grade/score.
 */
export async function getLabel(
  fileHash: string,
  signal?: AbortSignal,
): Promise<MixLabel> {
  const res = await fetch(`/api/labels/${encodeURIComponent(fileHash)}`, {
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as MixLabel;
}

/**
 * Set/update (or clear) the user's label for a track by content hash. The
 * server stamps `updatedAt` and normalizes the payload (severity/reasons only
 * persist for a `not_working` status; `feel` is clamped to 1..5). An
 * entirely-empty label clears the entry, returning the track to the
 * frictionless UNLABELED default. Resolves with the stored shape.
 */
export async function setLabel(
  fileHash: string,
  label: MixLabel,
  signal?: AbortSignal,
): Promise<MixLabel> {
  const res = await fetch(`/api/labels/${encodeURIComponent(fileHash)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(label),
    signal,
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return (await res.json()) as MixLabel;
}
