import { useEffect, useMemo, useState } from "react";
import type { ReferenceSummary } from "@wav-analyzer/shared";
import { listReferences } from "../api/client";
import { AlertIcon, SpectrumIcon } from "./icons";
import { round } from "../lib/format";

interface CompareReferencePickerProps {
  /** Fired with the chosen reference (id + display name) to run a by-id diff. */
  onCompare: (referenceId: string, referenceName: string) => void;
  /** Disabled until a primary (uploaded) track is available as the target. */
  disabled: boolean;
  /** True while a comparison is in flight. */
  busy: boolean;
}

const NONE_VALUE = "";

/**
 * Pick an EXISTING library reference to A/B the analyzed (uploaded) mix against,
 * reusing the reference's cached analysis (no re-upload, no re-separation). The
 * companion to the upload-a-reference path. Handles loading / empty / error
 * states so the chooser is always honest about what it can offer.
 */
export function CompareReferencePicker({
  onCompare,
  disabled,
  busy,
}: CompareReferencePickerProps) {
  const [refs, setRefs] = useState<ReferenceSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string>(NONE_VALUE);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    listReferences(controller.signal)
      .then((list) => {
        if (!active) return;
        setRefs(list);
        setError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted || !active) return;
        setError(err instanceof Error ? err.message : "Failed to load library.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  const selected = useMemo(
    () => refs.find((r) => r.id === selectedId) ?? null,
    [refs, selectedId],
  );

  const canCompare = !disabled && !busy && !!selected;

  return (
    <div className="ref-picker">
      <div className="ref-picker-head">
        <span className="ic">
          <SpectrumIcon size={15} />
        </span>
        <div className="ref-picker-text">
          <div className="ref-picker-title">Compare against a saved reference</div>
          <div className="ref-picker-sub">
            {disabled
              ? "Analyze a track first — then A/B it against any reference in your library (no re-upload)."
              : "Pick a track from your reference library to A/B your mix against — its cached analysis is reused instantly."}
          </div>
        </div>
      </div>

      {error ? (
        <div className="error-banner" style={{ marginTop: 12 }} role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      ) : loading ? (
        <div className="muted ref-picker-state">
          <span className="spinner" /> Loading reference library…
        </div>
      ) : refs.length === 0 ? (
        <div className="muted ref-picker-state">
          No references yet. Add a trusted track to the library first, then come
          back to compare against it.
        </div>
      ) : (
        <div className="ref-picker-controls">
          <select
            className="genre-select-control ref-picker-select"
            value={selectedId}
            disabled={disabled || busy}
            onChange={(e) => setSelectedId(e.target.value)}
            aria-label="Reference track to compare against"
          >
            <option value={NONE_VALUE}>Select a reference track…</option>
            {refs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} · {round(r.bpm, 0)} BPM · {r.keyNotation || r.camelot} ·{" "}
                {round(r.integratedLufs)} LUFS
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn primary"
            disabled={!canCompare}
            onClick={() => selected && onCompare(selected.id, selected.name)}
          >
            {busy ? <span className="spinner" /> : <SpectrumIcon size={15} />}
            {busy ? "Comparing…" : "Compare"}
          </button>
        </div>
      )}
    </div>
  );
}
