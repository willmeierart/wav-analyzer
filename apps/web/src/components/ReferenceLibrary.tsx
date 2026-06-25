import { useCallback, useEffect, useRef, useState } from "react";
import type { ReferenceSummary } from "@wav-analyzer/shared";
import {
  addReference,
  deleteReference,
  listReferences,
  referenceAudioUrl,
  ApiError,
} from "../api/client";
import { Card } from "./Card";
import { AlertIcon, PauseIcon, PlayIcon, PlusIcon, SpectrumIcon } from "./icons";
import { formatHz, formatTime, round } from "../lib/format";
import {
  usePlaybackControls,
  usePlaybackState,
} from "../playback/PlaybackContext";

interface ReferenceLibraryProps {
  /** Currently ticked reference ids (the corpus genre target). */
  selectedIds: string[];
  /** Fired when the checkbox selection changes. */
  onSelectionChange: (ids: string[]) => void;
  /** When true, render a button to re-run analysis with the current target. */
  canReanalyze?: boolean;
  /** Re-run the analysis of the loaded track with the selected target. */
  onReanalyze?: () => void;
  /** True while a (re)analysis using the corpus target is in flight. */
  reanalyzing?: boolean;
  /** Open a reference's full analysis (report + audio) in the Analyze view. */
  onViewAnalysis?: (id: string) => void;
  /** Id of the reference currently opened in the Analyze view (for highlight). */
  activeId?: string | null;
}

const ALLOWED_RE = /\.(wave?|aiff?|flac|mp3)$/i;

/** Max reference ingests to run at once — ingest is CPU-heavy (transcode +
 * full analysis), so we cap concurrency rather than firing every file in
 * parallel and hammering the server. */
const UPLOAD_CONCURRENCY = 2;

type UploadStatus = "queued" | "uploading" | "done" | "failed";

interface UploadItem {
  key: string;
  file: File;
  name: string;
  status: UploadStatus;
  error?: string;
}

let uploadKeySeq = 0;
const nextUploadKey = () => `up-${Date.now()}-${uploadKeySeq++}`;

/**
 * Persistent library of trusted reference tracks. Tick checkboxes to select a
 * subset; their averaged spectrum + metrics become the genre target used in the
 * tonal analysis. Selecting none falls back to the built-in synthetic curve.
 * Each track can be played in-app via a shared <audio> element.
 */
export function ReferenceLibrary({
  selectedIds,
  onSelectionChange,
  canReanalyze,
  onReanalyze,
  reanalyzing,
  onViewAnalysis,
  activeId,
}: ReferenceLibraryProps) {
  const [refs, setRefs] = useState<ReferenceSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  // Scheduling state lives in refs so the concurrency pump never reads stale
  // closures: `pendingRef` is the work queue, `activeRef` the in-flight count.
  const pendingRef = useRef<UploadItem[]>([]);
  const activeRef = useRef(0);
  const dragDepthRef = useRef(0);

  // Playback is routed through the ONE global engine: clicking a row previews
  // it in the bottom player (replacing whatever was playing).
  const controls = usePlaybackControls();
  const { track: activeTrack, isPlaying } = usePlaybackState();

  const selected = new Set(selectedIds);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const list = await listReferences();
      setRefs(list);
      // Drop any selected ids that no longer exist.
      const live = new Set(list.map((r) => r.id));
      const pruned = selectedIds.filter((id) => live.has(id));
      if (pruned.length !== selectedIds.length) onSelectionChange(pruned);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load library.");
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const toggle = useCallback(
    (id: string) => {
      const next = new Set(selectedIds);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      onSelectionChange([...next]);
    },
    [selectedIds, onSelectionChange],
  );

  // Insert (or replace, on a dedupe match where the id already exists) a
  // freshly-ingested reference into the list so it appears the moment it lands.
  const upsertRef = useCallback((entry: ReferenceSummary) => {
    setRefs((prev) => {
      const idx = prev.findIndex((r) => r.id === entry.id);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = entry;
        return next;
      }
      return [...prev, entry];
    });
  }, []);

  const setItemStatus = useCallback(
    (key: string, status: UploadStatus, errorMsg?: string) => {
      setUploads((prev) =>
        prev.map((it) =>
          it.key === key ? { ...it, status, error: errorMsg } : it,
        ),
      );
    },
    [],
  );

  // Concurrency-limited pump: keep up to UPLOAD_CONCURRENCY ingests in flight,
  // pulling from the ref-backed queue. Each finished file refreshes the list
  // independently, so one slow/bad file never blocks the others.
  const pump = useCallback(() => {
    while (
      activeRef.current < UPLOAD_CONCURRENCY &&
      pendingRef.current.length > 0
    ) {
      const item = pendingRef.current.shift()!;
      activeRef.current += 1;
      setItemStatus(item.key, "uploading");
      addReference(item.file)
        .then((entry) => {
          upsertRef(entry);
          setItemStatus(item.key, "done");
        })
        .catch((err) => {
          const msg =
            err instanceof ApiError || err instanceof Error
              ? err.message
              : "Failed to add reference.";
          setItemStatus(item.key, "failed", msg);
        })
        .finally(() => {
          activeRef.current -= 1;
          pump();
        });
    }
  }, [setItemStatus, upsertRef]);

  const enqueueFiles = useCallback(
    (files: File[]) => {
      const accepted = files.filter((f) => ALLOWED_RE.test(f.name));
      const rejectedCount = files.length - accepted.length;
      if (rejectedCount > 0) {
        setError(
          `Skipped ${rejectedCount} unsupported file${
            rejectedCount === 1 ? "" : "s"
          } (use .wav, .aiff, .flac, or .mp3).`,
        );
      } else if (accepted.length > 0) {
        setError(null);
      }
      if (accepted.length === 0) return;
      const items: UploadItem[] = accepted.map((file) => ({
        key: nextUploadKey(),
        file,
        name: file.name,
        status: "queued",
      }));
      setUploads((prev) => [...prev, ...items]);
      pendingRef.current.push(...items);
      pump();
    },
    [pump],
  );

  const onPick = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const files = e.target.files ? Array.from(e.target.files) : [];
      e.target.value = "";
      enqueueFiles(files);
    },
    [enqueueFiles],
  );

  const retryUpload = useCallback(
    (key: string) => {
      setUploads((prev) => {
        const item = prev.find((it) => it.key === key);
        if (item) {
          const requeued: UploadItem = { ...item, status: "queued", error: undefined };
          pendingRef.current.push(requeued);
        }
        return prev.map((it) =>
          it.key === key ? { ...it, status: "queued", error: undefined } : it,
        );
      });
      pump();
    },
    [pump],
  );

  const dismissUpload = useCallback((key: string) => {
    setUploads((prev) => prev.filter((it) => it.key !== key));
  }, []);

  const clearFinished = useCallback(() => {
    setUploads((prev) =>
      prev.filter((it) => it.status === "queued" || it.status === "uploading"),
    );
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      dragDepthRef.current = 0;
      setDragging(false);
      const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
      enqueueFiles(files);
    },
    [enqueueFiles],
  );

  const activeUploads = uploads.some(
    (it) => it.status === "queued" || it.status === "uploading",
  );
  const pendingUploadCount = uploads.filter(
    (it) => it.status === "queued" || it.status === "uploading",
  ).length;
  const finishedUploadCount = uploads.filter(
    (it) => it.status === "done" || it.status === "failed",
  ).length;

  const onDelete = useCallback(
    async (id: string) => {
      try {
        await deleteReference(id);
        setRefs((prev) => prev.filter((r) => r.id !== id));
        if (selected.has(id)) onSelectionChange(selectedIds.filter((s) => s !== id));
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to delete reference.");
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [selectedIds],
  );

  const togglePlay = useCallback(
    (r: ReferenceSummary) => {
      const trackId = `reference:${r.id}`;
      if (activeTrack?.id === trackId) {
        controls.toggle();
        return;
      }
      controls.setTrack(
        {
          id: trackId,
          title: r.name,
          kind: "reference",
          src: referenceAudioUrl(r.id),
        },
        { autoPlay: true },
      );
    },
    [activeTrack, controls],
  );

  const count = selectedIds.length;
  const targetLabel =
    count === 0
      ? "Default (built-in genre curve)"
      : count === 1
        ? "Corpus target · 1 reference"
        : `Corpus target · averaged from ${count} references`;

  return (
    <div
      className={`ref-lib-dndwrap${dragging ? " drag" : ""}`}
      onDragEnter={(e) => {
        e.preventDefault();
        dragDepthRef.current += 1;
        setDragging(true);
      }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={(e) => {
        e.preventDefault();
        dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
        if (dragDepthRef.current === 0) setDragging(false);
      }}
      onDrop={onDrop}
    >
      {dragging && (
        <div className="ref-lib-dndoverlay" aria-hidden>
          <PlusIcon size={22} />
          <span>Drop audio files to add references</span>
        </div>
      )}
      <Card
        title="Reference library"
        icon={<SpectrumIcon />}
        kicker="persistent · corpus target"
        action={
          <div className="ref-lib-actions">
            <input
              ref={inputRef}
              type="file"
              multiple
              accept=".wav,.wave,.aif,.aiff,.flac,.mp3,audio/wav,audio/x-wav,audio/aiff,audio/flac,audio/mpeg"
              hidden
              onChange={onPick}
            />
            <button
              type="button"
              className="btn primary"
              onClick={() => inputRef.current?.click()}
            >
              {activeUploads ? (
                <span className="spinner" />
              ) : (
                <PlusIcon size={15} />
              )}
              {activeUploads
                ? `Adding ${pendingUploadCount}…`
                : "Add references"}
            </button>
          </div>
        }
      >
      <div className={`ref-lib-banner ${count > 0 ? "active" : ""}`}>
        <span className="ref-lib-banner-dot" />
        <div>
          <div className="ref-lib-banner-title">{targetLabel}</div>
          <div className="ref-lib-banner-sub">
            {count === 0
              ? "Tick one or more reference tracks to use as your tonal target — your mix's spectrum is compared against them instead of the generic guide curve. Pick tracks in a similar style and era; selecting several blends them into a smoother average."
              : count === 1
                ? "Your mix is now scored against this reference — aim your lows, mids, and highs at it. Tick more to blend them into an average, or untick to fall back to the generic guide curve."
                : `Your mix is now scored against the average of these ${count} references — aim your lows, mids, and highs at this target. Tick more to smooth it, or untick all to fall back to the generic guide curve.`}
          </div>
        </div>
        {canReanalyze && onReanalyze && (
          <button
            type="button"
            className="btn ghost ref-lib-reanalyze"
            disabled={reanalyzing}
            onClick={onReanalyze}
          >
            {reanalyzing ? "Re-analyzing…" : "Re-analyze with this target"}
          </button>
        )}
      </div>

      {error && (
        <div className="error-banner" style={{ marginTop: 12 }} role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      )}

      {uploads.length > 0 && (
        <div className="ref-uploads">
          <div className="ref-uploads-head">
            <span className="ref-uploads-title">
              {activeUploads
                ? `Adding ${pendingUploadCount} of ${uploads.length}…`
                : `Added ${uploads.length} file${uploads.length === 1 ? "" : "s"}`}
            </span>
            {finishedUploadCount > 0 && (
              <button
                type="button"
                className="btn ghost ref-uploads-clear"
                onClick={clearFinished}
              >
                Clear completed
              </button>
            )}
          </div>
          <ul className="ref-uploads-list">
            {uploads.map((it) => (
              <li key={it.key} className={`ref-uploads-item ${it.status}`}>
                <span className={`ref-uploads-dot ${it.status}`}>
                  {it.status === "uploading" && <span className="spinner sm" />}
                </span>
                <span className="ref-uploads-name" title={it.name}>
                  {it.name}
                </span>
                <span className="ref-uploads-state">
                  {it.status === "queued" && "Queued"}
                  {it.status === "uploading" && "Ingesting…"}
                  {it.status === "done" && "Added"}
                  {it.status === "failed" && (it.error || "Failed")}
                </span>
                {it.status === "failed" && (
                  <span className="ref-uploads-rowactions">
                    <button
                      type="button"
                      className="btn ghost ref-uploads-retry"
                      onClick={() => retryUpload(it.key)}
                    >
                      Retry
                    </button>
                    <button
                      type="button"
                      className="btn ghost ref-uploads-dismiss"
                      onClick={() => dismissUpload(it.key)}
                      aria-label={`Dismiss ${it.name}`}
                    >
                      Dismiss
                    </button>
                  </span>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {loading ? (
        <div className="muted" style={{ marginTop: 14 }}>
          Loading library…
        </div>
      ) : refs.length === 0 ? (
        <div className="muted" style={{ marginTop: 14 }}>
          No references yet. Add a trusted track to build your corpus target.
        </div>
      ) : (
        <ul className="ref-list">
          {refs.map((r) => {
            const isSel = selected.has(r.id);
            const rowPlaying = isPlaying && activeTrack?.id === `reference:${r.id}`;
            const isActive = activeId === r.id;
            return (
              <li
                key={r.id}
                className={`ref-row ${isSel ? "selected" : ""} ${isActive ? "active" : ""}`}
              >
                <label className="ref-check">
                  <input
                    type="checkbox"
                    checked={isSel}
                    onChange={() => toggle(r.id)}
                  />
                  <span className="ref-check-box" />
                </label>

                <button
                  type="button"
                  className={`ref-play ${rowPlaying ? "playing" : ""}`}
                  aria-label={rowPlaying ? "Pause" : "Play"}
                  onClick={() => togglePlay(r)}
                  disabled={!r.audioFile}
                  title={r.audioFile ? undefined : "No cached audio for this track"}
                >
                  {rowPlaying ? <PauseIcon size={15} /> : <PlayIcon size={15} />}
                </button>

                <button
                  type="button"
                  className="ref-meta"
                  onClick={() => onViewAnalysis?.(r.id)}
                  disabled={!onViewAnalysis}
                  title={
                    onViewAnalysis
                      ? "Open the full analysis for this reference"
                      : undefined
                  }
                  aria-label={`View full analysis for ${r.name}`}
                >
                  <div className="ref-name">{r.name}</div>
                  <div className="ref-stats">
                    <span>{round(r.bpm, 0)} BPM</span>
                    <span>{r.keyNotation || r.camelot}</span>
                    <span>{round(r.integratedLufs)} LUFS</span>
                    <span>{formatHz(r.spectralCentroidHz)}</span>
                    <span className="muted">{formatTime(r.durationSec)}</span>
                  </div>
                </button>

                <div className="ref-row-actions">
                  {onViewAnalysis && (
                    <button
                      type="button"
                      className="btn ghost ref-view"
                      onClick={() => onViewAnalysis(r.id)}
                    >
                      View analysis
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn ghost ref-del"
                    onClick={() => onDelete(r.id)}
                    aria-label={`Delete ${r.name}`}
                  >
                    Delete
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
      </Card>
    </div>
  );
}
