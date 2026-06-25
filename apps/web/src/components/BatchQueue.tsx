import type { AnalysisReport } from "@wav-analyzer/shared";
import { AlertIcon, WaveIcon } from "./icons";
import { MixRatingInline } from "./MixLabelControl";

export type BatchStatus = "queued" | "analyzing" | "done" | "error";

export interface BatchItem {
  key: string;
  file: File;
  name: string;
  status: BatchStatus;
  /** 0..1 upload/processing progress, or null when indeterminate. */
  progress: number | null;
  /** Human-readable stage, e.g. "Uploading", "Analyzing". */
  stage?: string | null;
  /** Finished report — present once `status === "done"`. */
  report?: AnalysisReport;
  error?: string;
  /** Target/AI settings snapshotted at enqueue time (used by the analyze
   * pump + retries; not rendered). */
  refIds: string[];
  genreTargetId: string | null;
  useLlm: boolean;
}

interface BatchQueueProps {
  items: BatchItem[];
  /** Open a finished item's full analysis on the detail page. */
  onOpen: (item: BatchItem) => void;
  /** Re-queue a failed item. */
  onRetry: (key: string) => void;
  /** Cancel an in-flight/queued item or remove a finished/failed one. */
  onDismiss: (key: string) => void;
  /** Remove all finished + failed items at once. */
  onClearFinished: () => void;
}

/**
 * Per-file progress list for a multi-track critique batch. Mirrors the
 * reference-library batch UX (queued / analyzing / done / error rows with
 * retry + dismiss) but each finished row is clickable to open that track's
 * full analysis on the detail page.
 */
export function BatchQueue({
  items,
  onOpen,
  onRetry,
  onDismiss,
  onClearFinished,
}: BatchQueueProps) {
  if (items.length === 0) return null;

  const pending = items.filter(
    (it) => it.status === "queued" || it.status === "analyzing",
  ).length;
  const finished = items.filter(
    (it) => it.status === "done" || it.status === "error",
  ).length;
  const active = pending > 0;

  return (
    <div className="batch-queue" aria-label="Batch analysis progress">
      <div className="batch-queue-head">
        <span className="batch-queue-title">
          {active
            ? `Analyzing ${pending} of ${items.length}…`
            : `Analyzed ${items.length} track${items.length === 1 ? "" : "s"}`}
        </span>
        {finished > 0 && (
          <button
            type="button"
            className="btn ghost batch-queue-clear"
            onClick={onClearFinished}
          >
            Clear completed
          </button>
        )}
      </div>

      <ul className="batch-queue-list">
        {items.map((it) => {
          const pct =
            it.progress === null ? null : Math.round(it.progress * 100);
          const clickable = it.status === "done";
          return (
            <li key={it.key} className={`batch-queue-item ${it.status}`}>
              <button
                type="button"
                className="batch-queue-main"
                onClick={() => clickable && onOpen(it)}
                disabled={!clickable}
                title={
                  clickable ? "Open this track's full analysis" : undefined
                }
              >
                <span className={`batch-queue-dot ${it.status}`}>
                  {it.status === "analyzing" && <span className="spinner sm" />}
                  {it.status === "done" && <WaveIcon size={13} />}
                </span>
                <span className="batch-queue-name" title={it.name}>
                  {it.name}
                </span>
                <span className="batch-queue-state">
                  {it.status === "queued" && "Queued"}
                  {it.status === "analyzing" &&
                    (pct !== null
                      ? `${it.stage ?? "Analyzing"} · ${pct}%`
                      : `${it.stage ?? "Analyzing"}…`)}
                  {it.status === "done" && "Done · view"}
                  {it.status === "error" && (it.error || "Failed")}
                </span>
              </button>

              {it.status === "analyzing" && pct !== null && (
                <div
                  className="progress batch-queue-progress"
                  aria-label={`${pct}%`}
                >
                  <span style={{ width: `${pct}%` }} />
                </div>
              )}

              <span className="batch-queue-rowactions">
                {/* Inline 1..5 success rating on a freshly-analyzed track,
                    without opening it. Keyed by the report's content hash (the
                    server auto-saved it to history under the same hash). */}
                {it.status === "done" && it.report?.fileHash && (
                  <MixRatingInline fileHash={it.report.fileHash} />
                )}
                {it.status === "error" && (
                  <button
                    type="button"
                    className="btn ghost batch-queue-retry"
                    onClick={() => onRetry(it.key)}
                  >
                    Retry
                  </button>
                )}
                <button
                  type="button"
                  className="btn ghost batch-queue-dismiss"
                  onClick={() => onDismiss(it.key)}
                  aria-label={
                    it.status === "queued" || it.status === "analyzing"
                      ? `Cancel ${it.name}`
                      : `Dismiss ${it.name}`
                  }
                >
                  {it.status === "queued" || it.status === "analyzing"
                    ? "Cancel"
                    : "Dismiss"}
                </button>
              </span>
            </li>
          );
        })}
      </ul>

      {items.some((it) => it.status === "error") && (
        <div className="batch-queue-note" role="note">
          <AlertIcon size={14} />
          <span>
            Failed tracks didn’t affect the others — retry them individually.
          </span>
        </div>
      )}
    </div>
  );
}
