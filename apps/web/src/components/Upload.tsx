import { useCallback, useRef, useState } from "react";
import { UploadIcon, AlertIcon } from "./icons";

interface UploadProps {
  onFile: (file: File) => void;
  /**
   * Fired when MULTIPLE supported files are selected/dropped at once. When
   * provided, a multi-file selection is routed here (batch mode) instead of
   * `onFile`; a single file always goes through `onFile` (the original
   * single-track flow is preserved unchanged).
   */
  onFiles?: (files: File[]) => void;
  busy: boolean;
  /** 0..1 upload/processing progress, or null when indeterminate. */
  progress: number | null;
  /** Human-readable stage, e.g. "Uploading", "Analyzing spectrum". */
  stage?: string | null;
  error: string | null;
  fileName?: string | null;
  onCancel?: () => void;
  /** Show the inline "Apply AI to summary" checkbox (only when a key is configured). */
  showAiToggle?: boolean;
  useLlm?: boolean;
  onUseLlmChange?: (value: boolean) => void;
}

// Matches the backend's ALLOWED_SUFFIXES (libsndfile decodes all of these,
// including MP3). The MIME checks cover drops where the OS sets a type but the
// filename extension is reliable enough on its own.
const ALLOWED_RE = /\.(wave?|aiff?|flac|mp3)$/i;
const ALLOWED_TYPES = new Set([
  "audio/wav",
  "audio/wave",
  "audio/x-wav",
  "audio/aiff",
  "audio/x-aiff",
  "audio/flac",
  "audio/mpeg",
  "audio/mp3",
]);

function isSupportedAudio(file: File): boolean {
  return ALLOWED_RE.test(file.name) || ALLOWED_TYPES.has(file.type);
}

/** Drag-and-drop + picker upload surface with progress and error states. */
export function Upload({
  onFile,
  onFiles,
  busy,
  progress,
  stage,
  error,
  fileName,
  onCancel,
  showAiToggle = false,
  useLlm = true,
  onUseLlmChange,
}: UploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  // Accept one OR many files. A single supported file always takes the original
  // single-track path (`onFile`); multiple supported files are batched via
  // `onFiles` when a handler is supplied (falling back to analyzing the first
  // when it isn't). Unsupported files are skipped with a clear notice.
  const accept = useCallback(
    (fileList: FileList | File[] | undefined | null) => {
      const files = fileList ? Array.from(fileList) : [];
      if (files.length === 0) return;

      const supported = files.filter(isSupportedAudio);
      const rejected = files.length - supported.length;

      if (supported.length === 0) {
        setLocalError(
          files.length === 1
            ? `"${files[0].name}" is not a supported audio file. Use .wav, .aiff, .flac, or .mp3.`
            : `None of the ${files.length} files are supported. Use .wav, .aiff, .flac, or .mp3.`,
        );
        return;
      }

      setLocalError(
        rejected > 0
          ? `Skipped ${rejected} unsupported file${
              rejected === 1 ? "" : "s"
            } (use .wav, .aiff, .flac, or .mp3).`
          : null,
      );

      if (supported.length === 1 || !onFiles) {
        onFile(supported[0]);
      } else {
        onFiles(supported);
      }
    },
    [onFile, onFiles],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (busy) return;
      accept(e.dataTransfer.files);
    },
    [accept, busy],
  );

  const onPick = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      accept(e.target.files);
      e.target.value = "";
    },
    [accept],
  );

  const shownError = error ?? localError;
  const pct = progress === null ? null : Math.round(progress * 100);

  return (
    <div className="stack">
      <div
        className={`dropzone${dragging ? " drag" : ""}${busy ? " busy" : ""}`}
        onClick={() => !busy && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !busy) inputRef.current?.click();
        }}
        aria-label="Upload one or more audio files"
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".wav,.wave,.aif,.aiff,.flac,.mp3,audio/wav,audio/x-wav,audio/wave,audio/aiff,audio/x-aiff,audio/flac,audio/mpeg"
          hidden
          onChange={onPick}
        />

        {busy ? (
          <>
            <div className="spinner" />
            <h2>{stage ?? "Analyzing"}…</h2>
            {fileName && (
              <div className="dz-file">
                <span className="fname">{fileName}</span>
              </div>
            )}
            {pct !== null ? (
              <div className="progress" aria-label={`${pct}%`}>
                <span style={{ width: `${pct}%` }} />
              </div>
            ) : (
              <p>Crunching DSP on the server — this can take a moment for long files.</p>
            )}
            {onCancel && (
              <button
                type="button"
                className="btn ghost"
                onClick={(e) => {
                  e.stopPropagation();
                  onCancel();
                }}
              >
                Cancel
              </button>
            )}
          </>
        ) : (
          <>
            <div className="dropzone-icon">
              <UploadIcon />
            </div>
            <div>
              <h2>Drop tracks to analyze</h2>
              <p>
                or click to browse — drop several at once. .wav, .aiff, .flac,
                or .mp3, mono or stereo
              </p>
            </div>
            {fileName && (
              <div className="dz-file">
                analyzed: <span className="fname">{fileName}</span>
              </div>
            )}
            <button type="button" className="btn primary" onClick={(e) => { e.stopPropagation(); inputRef.current?.click(); }}>
              Choose files
            </button>
            {showAiToggle && (
              <label
                className="ai-toggle-mini"
                onClick={(e) => e.stopPropagation()}
                title="Rephrase the deterministic summary with the configured AI model"
              >
                <input
                  type="checkbox"
                  checked={useLlm}
                  disabled={busy}
                  onChange={(e) => onUseLlmChange?.(e.target.checked)}
                />
                <span>Apply AI to summary</span>
              </label>
            )}
          </>
        )}
      </div>

      {shownError && (
        <div className="error-banner" role="alert">
          <AlertIcon />
          <span>{shownError}</span>
        </div>
      )}
    </div>
  );
}
