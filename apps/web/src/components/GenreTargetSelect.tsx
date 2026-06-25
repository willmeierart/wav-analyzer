import { useEffect, useState } from "react";
import type { GenreTarget } from "@wav-analyzer/shared";
import { listGenreTargets } from "../api/client";
import { SpectrumIcon } from "./icons";

interface GenreTargetSelectProps {
  /** Selected preset id, or null for the built-in default curve. */
  value: string | null;
  onChange: (id: string | null) => void;
  /** True when reference tracks are selected (the preset is then overridden). */
  overridden?: boolean;
  disabled?: boolean;
}

const DEFAULT_VALUE = "__default__";

/**
 * Picks a built-in genre/vibe target curve preset (or the built-in default).
 * The chosen preset becomes the tonal-deviation target — but only when no
 * reference tracks are ticked, since a selected corpus always takes precedence.
 */
export function GenreTargetSelect({
  value,
  onChange,
  overridden,
  disabled,
}: GenreTargetSelectProps) {
  const [targets, setTargets] = useState<GenreTarget[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    listGenreTargets(controller.signal)
      .then((list) => {
        if (active) setTargets(list);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load presets.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  const selected = value ? targets.find((t) => t.id === value) ?? null : null;

  return (
    <div className={`genre-select ${overridden ? "overridden" : ""}`}>
      <div className="genre-select-head">
        <span className="ic">
          <SpectrumIcon size={15} />
        </span>
        <label className="genre-select-label" htmlFor="genre-target">
          Genre target
        </label>
        <select
          id="genre-target"
          className="genre-select-control"
          value={value ?? DEFAULT_VALUE}
          disabled={disabled || loading}
          onChange={(e) =>
            onChange(e.target.value === DEFAULT_VALUE ? null : e.target.value)
          }
        >
          <option value={DEFAULT_VALUE}>Default (built-in genre curve)</option>
          {targets.map((t) => (
            <option key={t.id} value={t.id}>
              {t.label}
            </option>
          ))}
        </select>
      </div>

      {error ? (
        <div className="genre-select-note error">{error}</div>
      ) : (
        <div className="genre-select-note">
          {selected
            ? selected.description
            : "The built-in synthetic curve — a sensible all-round tonal reference."}
        </div>
      )}

      <div className="genre-select-hint">
        Heuristic starting point, not a rule.
        {overridden
          ? " Currently overridden — selected reference tracks take precedence."
          : " Overridden when reference tracks are selected."}
      </div>
    </div>
  );
}
