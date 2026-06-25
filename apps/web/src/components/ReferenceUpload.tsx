import { useCallback, useRef } from "react";
import { PlusIcon, AlertIcon } from "./icons";

interface ReferenceUploadProps {
  /** Fired with the chosen reference file to kick off a comparison. */
  onReference: (file: File) => void;
  /** Disabled until a primary track has been analyzed. */
  disabled: boolean;
  busy: boolean;
  /** 0..1 upload/processing progress, or null when indeterminate. */
  progress: number | null;
  stage?: string | null;
  error?: string | null;
  referenceName?: string | null;
  onCancel?: () => void;
  onClear?: () => void;
}

const ALLOWED_RE = /\.(wave?|aiff?|flac|mp3)$/i;

/**
 * Optional second upload: pick a commercial reference track to A/B against the
 * analyzed mix. Compact bar that lives beneath the primary upload.
 */
export function ReferenceUpload({
  onReference,
  disabled,
  busy,
  progress,
  stage,
  error,
  referenceName,
  onCancel,
  onClear,
}: ReferenceUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  const onPick = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (file && ALLOWED_RE.test(file.name)) onReference(file);
    },
    [onReference],
  );

  const pct = progress === null ? null : Math.round(progress * 100);

  return (
    <div className="ref-upload">
      <div className="ref-upload-main">
        <div className="ref-upload-text">
          <div className="ref-upload-title">Compare against a reference</div>
          <div className="ref-upload-sub">
            {disabled
              ? "Analyze a track first, then add a commercial reference to A/B your mix."
              : "Add a reference track to see a detailed, side-by-side mixing diff."}
          </div>
          {referenceName && !busy && (
            <div className="dz-file" style={{ marginTop: 6 }}>
              reference: <span className="fname">{referenceName}</span>
            </div>
          )}
        </div>

        {busy ? (
          <div className="ref-upload-busy">
            <div className="spinner" />
            <span>{stage ?? "Comparing"}…</span>
            {onCancel && (
              <button type="button" className="btn ghost" onClick={onCancel}>
                Cancel
              </button>
            )}
          </div>
        ) : (
          <div className="ref-upload-actions">
            <input
              ref={inputRef}
              type="file"
              accept=".wav,.wave,.aif,.aiff,.flac,.mp3,audio/wav,audio/x-wav,audio/aiff,audio/flac,audio/mpeg"
              hidden
              onChange={onPick}
            />
            {referenceName && onClear && (
              <button type="button" className="btn ghost" onClick={onClear}>
                Clear
              </button>
            )}
            <button
              type="button"
              className="btn primary"
              disabled={disabled}
              onClick={() => inputRef.current?.click()}
            >
              <PlusIcon size={15} />
              {referenceName ? "Change reference" : "Upload reference track"}
            </button>
          </div>
        )}
      </div>

      {busy && pct !== null && (
        <div className="progress" style={{ maxWidth: "100%", marginTop: 12 }}>
          <span style={{ width: `${pct}%` }} />
        </div>
      )}

      {error && (
        <div className="error-banner" style={{ marginTop: 12 }} role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
