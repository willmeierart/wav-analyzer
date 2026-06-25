import { useCallback, useEffect, useState } from "react";
import type { HistorySummary, MixLabel } from "@wav-analyzer/shared";
import { deleteHistory, historyAudioUrl, listHistory, renameHistory } from "../api/client";
import { Card } from "./Card";
import { MixRatingInline } from "./MixLabelControl";
import { AlertIcon, PauseIcon, PlayIcon, StructureIcon } from "./icons";
import { round } from "../lib/format";
import {
  usePlaybackControls,
  usePlaybackState,
} from "../playback/PlaybackContext";

interface HistoryPanelProps {
  /** Bumped by the parent after each analysis to trigger a reload. */
  refreshKey?: number;
  /** Recall a saved analysis into the main report view. `fileHash` (when the
   *  record carries it) lets the detail page recall a cached deep result. */
  onRecall: (id: string, fileHash?: string | null) => void;
  /** Id currently shown in the main report (for highlighting), if any. */
  activeId?: string | null;
}

/** Human-friendly relative time from a unix epoch (seconds). */
function relativeDate(epochSec: number): string {
  if (!Number.isFinite(epochSec)) return "";
  const diffMs = Date.now() - epochSec * 1000;
  const sec = Math.round(diffMs / 1000);
  if (sec < 45) return "just now";
  const min = Math.round(sec / 60);
  if (min < 60) return `${min} min${min === 1 ? "" : "s"} ago`;
  const hr = Math.round(min / 60);
  if (hr < 24) return `${hr} hour${hr === 1 ? "" : "s"} ago`;
  const day = Math.round(hr / 24);
  if (day < 7) return `${day} day${day === 1 ? "" : "s"} ago`;
  return new Date(epochSec * 1000).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

/**
 * Persistent list of saved analyses (most recent first). Every analysis the
 * server runs is auto-saved; this panel recalls, renames, deletes and plays
 * them back via a shared <audio> element.
 */
export function HistoryPanel({ refreshKey, onRecall, activeId }: HistoryPanelProps) {
  const [items, setItems] = useState<HistorySummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");

  // Playback routes through the ONE global engine: clicking a row previews it
  // in the bottom player (replacing whatever was playing).
  const controls = usePlaybackControls();
  const { track: activeTrack, isPlaying } = usePlaybackState();

  const refresh = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const list = await listHistory(signal);
      setItems(list);
      setError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : "Failed to load history.");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [refresh, refreshKey]);

  const onLabelChange = useCallback((id: string, label: MixLabel) => {
    setItems((prev) => prev.map((h) => (h.id === id ? { ...h, label } : h)));
  }, []);

  const onDelete = useCallback(async (id: string) => {
    try {
      await deleteHistory(id);
      setItems((prev) => prev.filter((h) => h.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete analysis.");
    }
  }, []);

  const togglePlay = useCallback(
    (h: HistorySummary) => {
      const trackId = `history:${h.id}`;
      if (activeTrack?.id === trackId) {
        controls.toggle();
        return;
      }
      controls.setTrack(
        {
          id: trackId,
          title: h.name,
          kind: "history",
          src: historyAudioUrl(h.id),
        },
        { autoPlay: true },
      );
    },
    [activeTrack, controls],
  );

  const startRename = useCallback((item: HistorySummary) => {
    setEditingId(item.id);
    setDraftName(item.name);
  }, []);

  const commitRename = useCallback(
    async (id: string) => {
      const name = draftName.trim();
      const current = items.find((h) => h.id === id);
      setEditingId(null);
      if (!name || !current || name === current.name) return;
      try {
        const updated = await renameHistory(id, name);
        setItems((prev) => prev.map((h) => (h.id === id ? updated : h)));
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to rename analysis.");
      }
    },
    [draftName, items],
  );

  return (
    <Card title="Saved analyses" icon={<StructureIcon />} kicker="history · auto-saved">
      {error && (
        <div className="error-banner" style={{ marginBottom: 12 }} role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      )}

      {loading && items.length === 0 ? (
        <div className="muted">Loading history…</div>
      ) : items.length === 0 ? (
        <div className="history-empty">
          No saved analyses yet — every analysis you run is saved here automatically.
        </div>
      ) : (
        <ul className="history-list">
          {items.map((h) => {
            const rowPlaying = isPlaying && activeTrack?.id === `history:${h.id}`;
            const isActive = activeId === h.id;
            return (
              <li
                key={h.id}
                className={`history-row ${isActive ? "active" : ""}`}
              >
                <button
                  type="button"
                  className={`ref-play ${rowPlaying ? "playing" : ""}`}
                  aria-label={rowPlaying ? "Pause" : "Play"}
                  onClick={() => togglePlay(h)}
                  disabled={!h.audioFile}
                  title={h.audioFile ? undefined : "No cached audio for this analysis"}
                >
                  {rowPlaying ? <PauseIcon size={15} /> : <PlayIcon size={15} />}
                </button>

                <div className="history-meta">
                  {editingId === h.id ? (
                    <input
                      className="history-name-input"
                      value={draftName}
                      autoFocus
                      onChange={(e) => setDraftName(e.target.value)}
                      onBlur={() => void commitRename(h.id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") void commitRename(h.id);
                        else if (e.key === "Escape") setEditingId(null);
                      }}
                      aria-label="Rename analysis"
                    />
                  ) : (
                    <button
                      type="button"
                      className="history-name"
                      onClick={() => startRename(h)}
                      title="Click to rename"
                    >
                      {h.name}
                    </button>
                  )}
                  <div className="history-stats">
                    <span className="history-grade">
                      {h.grade} · {round(h.overallScore, 0)}
                    </span>
                    <span>{round(h.bpm, 0)} BPM</span>
                    <span>{h.keyNotation || h.camelot}</span>
                    <span>{round(h.integratedLufs)} LUFS</span>
                    <span className="muted">{relativeDate(h.createdAt)}</span>
                  </div>
                </div>

                <div className="history-actions">
                  <MixRatingInline
                    fileHash={h.fileHash}
                    initialLabel={h.label}
                    onChange={(label) => onLabelChange(h.id, label)}
                  />
                  <button
                    type="button"
                    className="btn ghost history-recall"
                    onClick={() => onRecall(h.id, h.fileHash ?? null)}
                  >
                    Recall
                  </button>
                  <button
                    type="button"
                    className="btn ghost ref-del"
                    onClick={() => void onDelete(h.id)}
                    aria-label={`Delete ${h.name}`}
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
  );
}
