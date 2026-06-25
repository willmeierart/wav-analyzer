import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
  type ReactNode,
} from "react";
import type { StructureReport, WaveformPeaks } from "@wav-analyzer/shared";
import { emptyStructure, peaksFromAudioBuffer } from "../lib/peaks";

/**
 * The ONE global audio engine for the whole app.
 *
 * There is a single Web Audio graph (one AudioContext + at most one live
 * AudioBufferSourceNode). Every play trigger in the UI — the detail waveform,
 * the bottom player, reference rows, history rows — routes through this engine,
 * so starting any track stops/replaces whatever was playing before. That is how
 * single-track playback is enforced: there is physically only one source node.
 *
 * State is split across three contexts so 60 fps playhead updates don't
 * re-render the entire app:
 *   - Controls: stable callbacks (never change identity)
 *   - State:    discrete fields (track / status / isPlaying / duration / peaks)
 *   - Time:     the current playhead position (changes every animation frame)
 * Components subscribe only to what they need.
 */

export type TrackKind = "upload" | "history" | "reference" | "detail";
export type PlaybackStatus = "idle" | "decoding" | "ready" | "error";

export interface PlaybackTrack {
  /** Stable identity, e.g. `history:<id>`, `reference:<id>`, `upload:<name>`. */
  id: string;
  title: string;
  kind: TrackKind;
  /** Live uploaded file (decoded via file.arrayBuffer()). */
  file?: File | null;
  /** Cached audio URL (decoded via fetch(src)). */
  src?: string | null;
  /** Server-computed peaks (the analyzed/detail track has these). */
  waveform?: WaveformPeaks | null;
  /** Server structure (sections / drops / builds) for the detail track. */
  structure?: StructureReport | null;
}

interface SetTrackOptions {
  /** Start playback from the top as soon as the track finishes decoding. */
  autoPlay?: boolean;
}

export interface PlaybackControls {
  /** Make a track the active one (replacing whatever was active). */
  setTrack: (track: PlaybackTrack, options?: SetTrackOptions) => void;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  /** Seek + start playing from `time` (click-to-play-from-point). */
  seek: (time: number) => void;
  /** Drag-scrub lifecycle: pause, follow the cursor, resume on release. */
  beginScrub: () => void;
  scrubTo: (time: number) => void;
  endScrub: (time: number) => void;
}

export interface PlaybackSnapshot {
  track: PlaybackTrack | null;
  status: PlaybackStatus;
  error: string | null;
  isPlaying: boolean;
  duration: number;
  peaks: WaveformPeaks | null;
  structure: StructureReport | null;
}

const ControlsContext = createContext<PlaybackControls | null>(null);
const StateContext = createContext<PlaybackSnapshot | null>(null);
const TimeContext = createContext<number>(0);

// A stable, mutable ref mirroring `currentTime`. It lets consumers read the
// live playhead position inside their OWN requestAnimationFrame loop without
// subscribing to the per-frame `TimeContext` value (which would re-render them
// 60×/s). Used by the shared playhead-cursor driver to position overlays
// imperatively across every time-aligned visualization.
const TimeRefContext = createContext<MutableRefObject<number>>({ current: 0 });

export function PlaybackProvider({ children }: { children: ReactNode }) {
  const [track, setTrackState] = useState<PlaybackTrack | null>(null);
  const [status, setStatus] = useState<PlaybackStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [peaks, setPeaks] = useState<WaveformPeaks | null>(null);
  const [structure, setStructure] = useState<StructureReport | null>(null);
  const [currentTime, setCurrentTime] = useState(0);

  // Mirror every playhead update into a ref so rAF-driven overlays (the shared
  // playhead cursor) can read the live position without re-rendering per frame.
  const timeRef = useRef(0);
  const setTime = useCallback((t: number) => {
    timeRef.current = t;
    setCurrentTime(t);
  }, []);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const bufferRef = useRef<AudioBuffer | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  const startCtxTimeRef = useRef(0); // ctx.currentTime when playback began
  const startOffsetRef = useRef(0); // buffer offset when playback began
  const pausedAtRef = useRef(0); // position when paused / scrubbed
  const rafRef = useRef<number | null>(null);
  const playingRef = useRef(false);
  const scrubWasPlayingRef = useRef(false);
  const durationRef = useRef(0);
  const autoPlayRef = useRef(false);
  const loadKeyRef = useRef<string | null>(null);
  const loadSeqRef = useRef(0);

  const ensureCtx = useCallback((): AudioContext => {
    if (!audioCtxRef.current) {
      const Ctor: typeof AudioContext =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      audioCtxRef.current = new Ctor();
    }
    return audioCtxRef.current;
  }, []);

  const stopSource = useCallback(() => {
    if (sourceRef.current) {
      try {
        sourceRef.current.onended = null;
        sourceRef.current.stop();
      } catch {
        /* already stopped */
      }
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }
  }, []);

  const tick = useCallback(() => {
    const ctx = audioCtxRef.current;
    if (!ctx || !playingRef.current) return;
    const pos = startOffsetRef.current + (ctx.currentTime - startCtxTimeRef.current);
    const dur = durationRef.current;
    if (dur && pos >= dur) {
      pausedAtRef.current = 0;
      playingRef.current = false;
      setIsPlaying(false);
      setTime(dur);
      stopSource();
      return;
    }
    pausedAtRef.current = pos;
    setTime(pos);
    rafRef.current = requestAnimationFrame(tick);
  }, [stopSource, setTime]);

  const playFrom = useCallback(
    (offset: number) => {
      const buffer = bufferRef.current;
      if (!buffer) return;
      const ctx = ensureCtx();
      void ctx.resume();
      stopSource();

      const dur = durationRef.current || buffer.duration;
      const startAt = Math.min(Math.max(offset, 0), Math.max(0, dur - 0.02));
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.start(0, startAt);
      sourceRef.current = src;
      startCtxTimeRef.current = ctx.currentTime;
      startOffsetRef.current = startAt;
      playingRef.current = true;
      setIsPlaying(true);
      setTime(startAt);
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = requestAnimationFrame(tick);
    },
    [ensureCtx, stopSource, tick, setTime],
  );

  const pause = useCallback(() => {
    playingRef.current = false;
    setIsPlaying(false);
    stopSource();
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
  }, [stopSource]);

  const play = useCallback(() => {
    if (!bufferRef.current) return;
    const dur = durationRef.current;
    playFrom(dur && pausedAtRef.current >= dur ? 0 : pausedAtRef.current);
  }, [playFrom]);

  const toggle = useCallback(() => {
    if (playingRef.current) pause();
    else play();
  }, [pause, play]);

  const seek = useCallback(
    (time: number) => {
      pausedAtRef.current = time;
      setTime(time);
      if (bufferRef.current) playFrom(time);
    },
    [playFrom, setTime],
  );

  const beginScrub = useCallback(() => {
    scrubWasPlayingRef.current = playingRef.current;
    if (playingRef.current) {
      playingRef.current = false;
      setIsPlaying(false);
      stopSource();
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    }
  }, [stopSource]);

  const scrubTo = useCallback(
    (time: number) => {
      pausedAtRef.current = time;
      setTime(time);
    },
    [setTime],
  );

  const endScrub = useCallback(
    (time: number) => {
      pausedAtRef.current = time;
      setTime(time);
      if (scrubWasPlayingRef.current && bufferRef.current) playFrom(time);
    },
    [playFrom, setTime],
  );

  const setTrack = useCallback(
    (next: PlaybackTrack, options?: SetTrackOptions) => {
      // Re-selecting the already-active track is a no-op (its play button
      // toggles via `toggle`); this lets the detail-lock effect fire freely.
      if (loadKeyRef.current === next.id) return;
      loadKeyRef.current = next.id;
      autoPlayRef.current = !!options?.autoPlay;

      // Tear down the previous track's playback before swapping.
      playingRef.current = false;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      stopSource();
      bufferRef.current = null;
      pausedAtRef.current = 0;

      setIsPlaying(false);
      setTime(0);
      setTrackState(next);
      setPeaks(next.waveform ?? null);
      setStructure(next.structure ?? null);
      const initialDur = next.waveform?.durationSec ?? next.structure?.durationSec ?? 0;
      durationRef.current = initialDur;
      setDuration(initialDur);
      setStatus("decoding");
      setError(null);
    },
    [stopSource, setTime],
  );

  // Decode whenever the active track changes. Works for both a live File and a
  // cached audio URL; computes peaks client-side when the server didn't supply
  // them (reference / history previews).
  useEffect(() => {
    if (!track) return;
    const active = track;
    const seq = ++loadSeqRef.current;
    let cancelled = false;

    (async () => {
      try {
        const ctx = ensureCtx();
        const arrayBuffer = active.file
          ? await active.file.arrayBuffer()
          : active.src
            ? await (await fetch(active.src)).arrayBuffer()
            : null;
        if (!arrayBuffer) throw new Error("No audio source for this track");
        const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
        if (cancelled || seq !== loadSeqRef.current) return;

        bufferRef.current = decoded;
        durationRef.current = decoded.duration;
        setDuration(decoded.duration);
        if (!active.waveform) {
          setPeaks(peaksFromAudioBuffer(decoded));
        }
        if (!active.structure) {
          setStructure(emptyStructure(decoded.duration));
        }
        setStatus("ready");

        if (autoPlayRef.current) {
          autoPlayRef.current = false;
          playFrom(0);
        }
      } catch {
        if (cancelled || seq !== loadSeqRef.current) return;
        setStatus("error");
        setError("Couldn't decode this track for playback.");
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [track, ensureCtx, playFrom]);

  // Tear down the audio graph on unmount.
  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      stopSource();
      void audioCtxRef.current?.close();
    };
  }, [stopSource]);

  const controls = useMemo<PlaybackControls>(
    () => ({ setTrack, play, pause, toggle, seek, beginScrub, scrubTo, endScrub }),
    [setTrack, play, pause, toggle, seek, beginScrub, scrubTo, endScrub],
  );

  // NOTE: `currentTime` is intentionally excluded — this snapshot only changes
  // on discrete events, so list rows / metadata don't re-render every frame.
  const snapshot = useMemo<PlaybackSnapshot>(
    () => ({ track, status, error, isPlaying, duration, peaks, structure }),
    [track, status, error, isPlaying, duration, peaks, structure],
  );

  return (
    <ControlsContext.Provider value={controls}>
      <StateContext.Provider value={snapshot}>
        <TimeRefContext.Provider value={timeRef}>
          <TimeContext.Provider value={currentTime}>{children}</TimeContext.Provider>
        </TimeRefContext.Provider>
      </StateContext.Provider>
    </ControlsContext.Provider>
  );
}

export function usePlaybackControls(): PlaybackControls {
  const ctx = useContext(ControlsContext);
  if (!ctx) throw new Error("usePlaybackControls must be used within PlaybackProvider");
  return ctx;
}

export function usePlaybackState(): PlaybackSnapshot {
  const ctx = useContext(StateContext);
  if (!ctx) throw new Error("usePlaybackState must be used within PlaybackProvider");
  return ctx;
}

/** Current playhead position in seconds (updates every animation frame). */
export function usePlaybackTime(): number {
  return useContext(TimeContext);
}

/**
 * A STABLE ref to the live playhead position in seconds. Read `.current` inside
 * your own rAF loop to track playback without the per-frame re-renders that
 * {@link usePlaybackTime} causes. Powers the shared playhead-cursor driver.
 */
export function usePlaybackTimeRef(): MutableRefObject<number> {
  return useContext(TimeRefContext);
}
