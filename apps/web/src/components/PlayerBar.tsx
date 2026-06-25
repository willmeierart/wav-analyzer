import { PlayIcon, PauseIcon, WaveIcon } from "./icons";
import { formatTimeMs } from "../lib/format";
import { WaveformCanvas } from "./WaveformCanvas";
import {
  usePlaybackControls,
  usePlaybackState,
  usePlaybackTime,
} from "../playback/PlaybackContext";

/**
 * Persistent, Beatport-style player docked at the bottom of the page. It is the
 * single source of playback truth: it always reflects the active engine track
 * (the detail track on Analyze, or a reference / history preview) and is the
 * only place — together with the detail waveform — that drives the one global
 * audio graph. Renders nothing until a track is selected.
 */
export function PlayerBar() {
  const { toggle } = usePlaybackControls();
  const { track, peaks, structure, isPlaying, status, duration, error } =
    usePlaybackState();
  const currentTime = usePlaybackTime();

  if (!track) return null;

  const decoding = status === "decoding";
  const ready = status === "ready";
  const kindLabel =
    track.kind === "reference"
      ? "reference"
      : track.kind === "history"
        ? "saved analysis"
        : "now playing";

  return (
    <div className="player-bar" role="region" aria-label="Player">
      <div className="player-bar-inner">
        <button
          type="button"
          className="play-btn"
          onClick={toggle}
          disabled={!ready}
          aria-label={isPlaying ? "Pause" : "Play"}
          title={error ?? (ready ? "Play / pause" : "Decoding audio…")}
        >
          {isPlaying ? <PauseIcon /> : <PlayIcon />}
        </button>

        <div className="player-track">
          <div className="player-title" title={track.title}>
            {track.title}
          </div>
          <div className="player-kind">
            <WaveIcon size={12} />
            <span>{kindLabel}</span>
          </div>
        </div>

        <div className="player-wave">
          {ready && peaks && structure ? (
            <WaveformCanvas
              waveform={peaks}
              structure={structure}
              track={track}
              variant="compact"
            />
          ) : (
            <div className={`player-wave-state ${status === "error" ? "error" : ""}`}>
              {status === "error" ? (
                <span>{error ?? "Couldn't load this track."}</span>
              ) : (
                <>
                  <span className="spinner" />
                  <span>{decoding ? "Decoding waveform…" : "Loading…"}</span>
                </>
              )}
            </div>
          )}
        </div>

        <div className="player-time">
          <b>{formatTimeMs(currentTime)}</b>
          <span>/ {formatTimeMs(duration)}</span>
        </div>
      </div>
    </div>
  );
}
