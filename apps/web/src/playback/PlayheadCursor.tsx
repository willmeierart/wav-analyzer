import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { clamp } from "../lib/format";
import {
  usePlaybackControls,
  usePlaybackState,
  usePlaybackTimeRef,
} from "./PlaybackContext";

/**
 * Shared, single-driver PLAYHEAD CURSOR system.
 *
 * A synced read-out cursor follows global playback across every time-aligned
 * visualization on the detail page (the arrangement timeline, the energy /
 * novelty / loudness / correlation line charts, the story timeline, and the
 * per-stem waveforms). The main {@link WaveformCanvas} keeps its own richer,
 * zoom-aware playhead — it already reads the same engine clock, so it stays
 * consistent without going through this driver.
 *
 * Design goals (mirrors the engine's own split-context performance model):
 *   - ONE requestAnimationFrame loop for the whole page, not one per cursor.
 *   - NO per-frame React state — the loop reads the live position from a stable
 *     ref ({@link usePlaybackTimeRef}) and positions each registered overlay
 *     imperatively (DOM style / SVG attribute writes only).
 *   - The driver only re-renders on DISCRETE changes (track / play / duration),
 *     so big subtrees never re-render at 60fps.
 *
 * Each consumer registers a {@link FrameListener} via {@link usePlayheadFrames}
 * and maps the supplied time to its own x-axis. Keeping consumers time-keyed
 * (never label-keyed) means upstream analysis-schema/label changes can't break
 * cursor placement.
 */

export interface CursorFrame {
  /** Live playhead position, seconds. */
  time: number;
  /** Active track duration, seconds (0 when unknown). */
  duration: number;
  /** An engine track is loaded (so a cursor is meaningful). */
  hasTrack: boolean;
  /** Audio is actively advancing. */
  playing: boolean;
}

type FrameListener = (frame: CursorFrame) => void;

interface CursorDriver {
  subscribe: (fn: FrameListener) => () => void;
}

const CursorContext = createContext<CursorDriver | null>(null);

export function PlayheadCursorProvider({ children }: { children: ReactNode }) {
  const timeRef = usePlaybackTimeRef();
  const { track, duration, isPlaying } = usePlaybackState();

  const listeners = useRef<Set<FrameListener>>(new Set());
  // One reusable frame object — listeners read it synchronously each tick.
  const frame = useRef<CursorFrame>({
    time: 0,
    duration: 0,
    hasTrack: false,
    playing: false,
  });

  // Discrete engine fields the loop reads without being a render dependency.
  const hasTrack = !!track;
  const stateRef = useRef({ hasTrack, duration, isPlaying });
  stateRef.current = { hasTrack, duration, isPlaying };

  const emit = useCallback(() => {
    const s = stateRef.current;
    const f = frame.current;
    f.time = timeRef.current;
    f.duration = s.duration;
    f.hasTrack = s.hasTrack;
    f.playing = s.isPlaying;
    for (const fn of listeners.current) fn(f);
  }, [timeRef]);

  // The single rAF driver. It runs while a track is loaded (covers play, pause,
  // seek and drag-scrub — scrub updates the position with playback paused, so a
  // play-gated loop would freeze the cursors mid-drag). The work per frame is a
  // handful of imperative style writes, so an always-on loop while a track is
  // present is cheap. Torn down when no track is loaded.
  useEffect(() => {
    if (!hasTrack) {
      // Push one final frame so every cursor hides itself.
      emit();
      return;
    }
    let raf = 0;
    let live = true;
    const loop = () => {
      if (!live) return;
      emit();
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      live = false;
      cancelAnimationFrame(raf);
    };
  }, [hasTrack, emit]);

  // Re-emit immediately on any discrete change (e.g. pause, or duration arriving
  // after decode) so a parked cursor's visibility/position is correct at once.
  useEffect(() => {
    emit();
  }, [emit, hasTrack, duration, isPlaying]);

  const driver = useRef<CursorDriver>({
    subscribe: (fn) => {
      listeners.current.add(fn);
      fn(frame.current); // position the freshly-mounted cursor right away
      return () => {
        listeners.current.delete(fn);
      };
    },
  }).current;

  return <CursorContext.Provider value={driver}>{children}</CursorContext.Provider>;
}

/**
 * Subscribe a callback to the shared per-frame playhead updates. The callback is
 * invoked imperatively (no React state) on each animation frame while a track is
 * loaded, plus once on registration and on discrete engine changes. Safe to use
 * outside a provider — it simply never fires.
 */
export function usePlayheadFrames(onFrame: FrameListener): void {
  const driver = useContext(CursorContext);
  const cb = useRef(onFrame);
  cb.current = onFrame;
  useEffect(() => {
    if (!driver) return;
    return driver.subscribe((f) => cb.current(f));
  }, [driver]);
}

/** Whether a frame should show a cursor: a track is loaded and either playing
 *  or parked at a non-zero position (so an untouched, idle track stays clean). */
function frameVisible(f: CursorFrame): boolean {
  return f.hasTrack && (f.playing || f.time > 0.0001);
}

/**
 * A thin vertical playhead line for any container whose full width maps linearly
 * to `0 → total` seconds (HTML timelines, canvas stem lanes). The host element
 * MUST be `position: relative`. Positions via `left: %` so it stays correct at
 * any responsive width with no per-frame measurement.
 */
export function PlayheadCursorOverlay({
  total,
  className,
}: {
  total: number;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  usePlayheadFrames((f) => {
    const el = ref.current;
    if (!el) return;
    if (!frameVisible(f) || total <= 0) {
      el.style.opacity = "0";
      return;
    }
    const frac = clamp(f.time / total, 0, 1);
    el.style.left = `${frac * 100}%`;
    el.style.opacity = "1";
  });
  return (
    <div
      ref={ref}
      className={`playhead-cursor${className ? ` ${className}` : ""}`}
      style={{ opacity: 0 }}
      aria-hidden
    />
  );
}

/**
 * Map a click/tap on a `0 → total` container to a global seek. Reuses the
 * engine's `seek` (which re-binds nothing — the detail track is already active),
 * so the section/timeline/stem lanes become click-to-seek for free.
 */
export function useSeekFromContainer(): (
  e: ReactPointerEvent<HTMLElement>,
  total: number,
) => void {
  const { seek } = usePlaybackControls();
  return useCallback(
    (e, total) => {
      if (total <= 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      if (rect.width <= 0) return;
      const frac = clamp((e.clientX - rect.left) / rect.width, 0, 1);
      seek(frac * total);
    },
    [seek],
  );
}
