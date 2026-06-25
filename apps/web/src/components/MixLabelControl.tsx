import { useCallback, useEffect, useRef, useState } from "react";
import type { MixLabel, NoteParse } from "@wav-analyzer/shared";
import { getLabel, setLabel } from "../api/client";
import { AlertIcon, WaveIcon } from "./icons";

/**
 * User "rate the mix" rating — a SUCCESS GRADIENT, not a binary verdict. The
 * primary signal is a 1..5 rating of how *realized / successful* the mix feels
 * (1 = least realized, 5 = most realized). These are USER METADATA only: they
 * NEVER affect the analysis grade/score. The framing is neutral and
 * non-judgemental — every track is a real attempt, some are just less realized
 * than others — so there is no "good/bad" or "happy/not working" language.
 *
 * Everything is keyed by the track's source-audio `fileHash`, so a rating
 * attaches retroactively to anything already in history and is readable by the
 * offline ordinal/relative classifier re-tune.
 */

/** An empty (UNRATED) label — the frictionless default shape. */
const EMPTY_LABEL: MixLabel = {
  feel: null,
  reasons: [],
  // Optional freetext companion + its cached parse (unset by default).
  note: "",
  noteParse: null,
  // Deprecated fields kept only so the shape matches the shared contract.
  status: null,
  severity: null,
  updatedAt: 0,
};

/**
 * Optional, secondary "what's holding it back?" reason chips (multi-select).
 * Ids reuse the existing flaw vocabulary where sensible (`mud`, `harsh`,
 * `narrow`, `rumble`, `crushed`) so the offline classifier re-tune can map a
 * note straight onto a flaw axis; the rest are perceptual extras the vocabulary
 * has no exact token for. They are INDEPENDENT of the rating value.
 */
export const MIX_LABEL_REASONS: { id: string; label: string }[] = [
  { id: "mud", label: "Muddy" },
  { id: "harsh", label: "Harsh" },
  { id: "weak_low_end", label: "Weak low end" },
  { id: "lifeless", label: "Lifeless / no energy" },
  { id: "narrow", label: "Too narrow" },
  { id: "rumble", label: "Boomy / rumbly" },
  { id: "crushed", label: "Over-compressed" },
  { id: "other", label: "Other" },
];

/**
 * Display labels for the OWN-track flaw tag ids the server's note parser emits
 * (see `OWN_FLAW_VOCAB` in `apps/api/app/analysis/note_parse.py`). Superset of
 * the reason-chip ids above plus a few flaw axes the offline manifest knows.
 * Keep in sync with the backend vocabulary.
 */
const OWN_FLAW_TAG_LABELS: Record<string, string> = {
  mud: "Muddy / low-mid buildup",
  harsh: "Harsh / brittle highs",
  weak_low_end: "Weak low end",
  lifeless: "Lifeless / no energy",
  narrow: "Too narrow",
  rumble: "Boomy / rumbly",
  crushed: "Over-compressed",
  bass_phase: "Bass phase / mono issue",
  dull: "Dull / dark",
  clipping: "Clipping / no headroom",
};

const RATING_VALUES = [1, 2, 3, 4, 5] as const;

/** True when a track carries a success rating (i.e. it isn't UNRATED). */
export function isRated(label?: MixLabel | null): boolean {
  return !!label && label.feel !== null && label.feel !== undefined;
}

/* -------------------------------------------------------------------------- */
/* Shared persistence hook.                                                   */
/* -------------------------------------------------------------------------- */

interface UseMixLabel {
  label: MixLabel;
  saving: boolean;
  error: string | null;
  /** Commit a full replacement label (optimistic; reverts on failure). */
  commit: (next: MixLabel) => void;
}

/**
 * Load + persist a track's rating by fileHash. `seed` skips the initial fetch
 * when the caller already has the label (e.g. a history row that carries it).
 */
function useMixLabel(
  fileHash: string | null | undefined,
  seed?: MixLabel | null,
  onChange?: (label: MixLabel) => void,
): UseMixLabel {
  const [label, setLabelState] = useState<MixLabel>(seed ?? EMPTY_LABEL);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The last label we tried to save, so a stale in-flight response from a
  // superseded edit never clobbers a newer one.
  const seqRef = useRef(0);

  useEffect(() => {
    if (!fileHash) {
      setLabelState(EMPTY_LABEL);
      return;
    }
    if (seed) {
      setLabelState(seed);
      return;
    }
    const controller = new AbortController();
    getLabel(fileHash, controller.signal)
      .then((l) => setLabelState(l))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : "Couldn't load rating.");
      });
    return () => controller.abort();
    // `seed` is an initial value only; we intentionally re-run on fileHash.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fileHash]);

  const commit = useCallback(
    (next: MixLabel) => {
      if (!fileHash) return;
      const prev = label;
      setLabelState(next); // optimistic
      onChange?.(next);
      setSaving(true);
      setError(null);
      const mySeq = ++seqRef.current;
      setLabel(fileHash, next)
        .then((saved) => {
          if (mySeq !== seqRef.current) return;
          setLabelState(saved);
          onChange?.(saved);
        })
        .catch((err: unknown) => {
          if (mySeq !== seqRef.current) return;
          setLabelState(prev); // revert
          onChange?.(prev);
          setError(err instanceof Error ? err.message : "Couldn't save rating.");
        })
        .finally(() => {
          if (mySeq === seqRef.current) setSaving(false);
        });
    },
    [fileHash, label, onChange],
  );

  return { label, saving, error, commit };
}

/* -------------------------------------------------------------------------- */
/* Compact inline rating — shown directly in list rows.                       */
/* -------------------------------------------------------------------------- */

interface MixRatingInlineProps {
  fileHash: string | null | undefined;
  /** Pre-fetched label (e.g. from a history row) to avoid an extra request. */
  initialLabel?: MixLabel | null;
  onChange?: (label: MixLabel) => void;
}

/**
 * A compact 1..5 rating control sized for a list row, so the user can rate a
 * track in one tap WITHOUT opening it. Five segmented pips fill up to the
 * current value; tapping the current value clears it (back to UNRATED). Keyed by
 * `fileHash` and persisted via the existing label endpoint.
 */
export function MixRatingInline({
  fileHash,
  initialLabel,
  onChange,
}: MixRatingInlineProps) {
  const { label, saving, error, commit } = useMixLabel(
    fileHash,
    initialLabel,
    onChange,
  );
  const feel = label.feel;
  const disabled = !fileHash;

  const setFeel = useCallback(
    (n: number) => commit({ ...label, feel: feel === n ? null : n }),
    [label, feel, commit],
  );

  return (
    <span
      className={`mix-rating-inline ${disabled ? "is-disabled" : ""} ${
        saving ? "is-saving" : ""
      }`}
      role="group"
      aria-label="Rate how realized this mix feels, 1 to 5"
      title={
        disabled
          ? "Rating needs a saved track (no content hash on this record)."
          : feel !== null
            ? `Realized: ${feel}/5`
            : "Rate how realized this mix feels"
      }
    >
      {RATING_VALUES.map((n) => {
        const on = feel !== null && n <= feel;
        return (
          <button
            key={n}
            type="button"
            className={`mix-pip ${on ? "on" : ""}`}
            aria-pressed={feel === n}
            aria-label={`${n} of 5`}
            disabled={disabled || saving}
            onClick={() => setFeel(n)}
          />
        );
      })}
      {error && (
        <span className="mix-rating-err" title={error}>
          !
        </span>
      )}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* Full detail-page rating control.                                           */
/* -------------------------------------------------------------------------- */

interface MixRatingControlProps {
  /** Source-audio content hash that keys the rating. */
  fileHash: string | null | undefined;
  /** Notify the parent when the rating changes (e.g. to refresh list rows). */
  onChange?: (label: MixLabel) => void;
}

/**
 * The fuller version of the same 1..5 success rating for the detail page, plus
 * an OPTIONAL, secondary "what's holding it back?" reason set. The rating leads;
 * the reasons are clearly optional and settable regardless of the rating value
 * (a 4/5 mix can still have one thing holding it back). UNRATED stays
 * frictionless — no nag, no forced value.
 */
export function MixRatingControl({ fileHash, onChange }: MixRatingControlProps) {
  const { label, saving, error, commit } = useMixLabel(fileHash, null, onChange);
  const feel = label.feel;
  const disabled = !fileHash;

  const setFeel = useCallback(
    (n: number | null) => commit({ ...label, feel: n }),
    [label, commit],
  );

  const toggleReason = useCallback(
    (id: string) => {
      const has = label.reasons.includes(id);
      const reasons = has
        ? label.reasons.filter((r) => r !== id)
        : [...label.reasons, id];
      commit({ ...label, reasons });
    },
    [label, commit],
  );

  // Save the freetext note (and trigger the server-side parse) only when it
  // actually changed, so we never spam the LLM with no-op writes.
  const saveNote = useCallback(
    (next: string) => {
      if (next.trim() === (label.note ?? "").trim()) return;
      commit({ ...label, note: next });
    },
    [label, commit],
  );

  return (
    <section className="mix-label mix-rating" aria-label="Rate this mix">
      <div className="mix-label-head">
        <div className="mix-label-title">
          <span className="ic">
            <GaugeBars />
          </span>
          <span>How realized does this mix feel?</span>
          <span className="card-kicker">your call · optional</span>
        </div>
        <span className="mix-label-status" aria-live="polite">
          {saving ? (
            <span className="muted mix-label-saving">
              <span className="spinner sm" /> Saving…
            </span>
          ) : feel !== null ? (
            <span className="muted">{feel}/5</span>
          ) : (
            <span className="muted">Unrated · work in progress</span>
          )}
        </span>
      </div>

      {disabled ? (
        <p className="mix-label-hint">
          Rating becomes available once this track is saved to your history.
        </p>
      ) : (
        <>
          <div className="mix-rating-scale">
            <div className="mix-rating-pips" role="group" aria-label="Rate 1 to 5">
              {RATING_VALUES.map((n) => {
                const on = feel !== null && n <= feel;
                return (
                  <button
                    key={n}
                    type="button"
                    className={`mix-pip lg ${on ? "on" : ""} ${
                      feel === n ? "sel" : ""
                    }`}
                    aria-pressed={feel === n}
                    aria-label={`${n} of 5`}
                    onClick={() => setFeel(feel === n ? null : n)}
                  >
                    <span className="mix-pip-num">{n}</span>
                  </button>
                );
              })}
            </div>
            <div className="mix-rating-ends">
              <span className="mix-rating-end">least realized</span>
              <span className="mix-rating-end">most realized</span>
            </div>
          </div>

          <div className="mix-rating-reasons">
            <div className="mix-label-sub">
              What&apos;s holding it back?{" "}
              <span className="mix-rating-optional">optional</span>
            </div>
            <div className="mix-label-chips">
              {MIX_LABEL_REASONS.map((r) => {
                const onChip = label.reasons.includes(r.id);
                return (
                  <button
                    type="button"
                    key={r.id}
                    className={`mix-label-chip ${onChip ? "on" : ""}`}
                    aria-pressed={onChip}
                    onClick={() => toggleReason(r.id)}
                  >
                    {r.label}
                  </button>
                );
              })}
            </div>
          </div>

          <NoteEditor
            label="What's not working / what you'd change"
            placeholder="In your own words — e.g. “low mids feel boxy and the hats are harsh, kick has no punch”."
            hint="Optional — in your own words"
            value={label.note ?? ""}
            parse={label.noteParse ?? null}
            tagLabels={OWN_FLAW_TAG_LABELS}
            saving={saving}
            onSave={saveNote}
          />

          <p className="mix-label-hint">
            <WaveIcon size={12} /> Your rating is a private note for tracking your
            own work — it never changes the analysis grade.
          </p>
        </>
      )}

      {error && (
        <div className="mix-label-error" role="alert">
          <AlertIcon size={13} /> {error}
        </div>
      )}
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Shared freetext note editor + parsed-tags readout.                         */
/* -------------------------------------------------------------------------- */

export interface NoteEditorProps {
  /** Section heading shown above the textarea. */
  label: string;
  placeholder: string;
  hint: string;
  /** The currently-saved note text (the source of truth). */
  value: string;
  /** The server's cached parse of `value` (chips), or null when unparsed. */
  parse: NoteParse | null;
  /** id -> friendly label map for rendering the parsed tag chips. */
  tagLabels: Record<string, string>;
  /** True while a save is in flight (the parse refreshes server-side on save). */
  saving: boolean;
  /** Persist the edited note (the parent decides whether it actually changed). */
  onSave: (next: string) => void;
}

/**
 * A debounced + save-on-blur freetext editor with a "parsed from your note"
 * chip readout. Saving is what triggers the (cheap, cached) server-side LLM
 * parse, so we deliberately avoid saving on every keystroke: we flush on blur
 * and after a typing pause. The chips below are the structured tags the server
 * extracted from the LAST saved text — clearly labeled as a parse of the user's
 * own words, reviewable at a glance.
 */
export function NoteEditor({
  label,
  placeholder,
  hint,
  value,
  parse,
  tagLabels,
  saving,
  onSave,
}: NoteEditorProps) {
  const [draft, setDraft] = useState(value);
  // Keep the draft in sync when the saved value changes from elsewhere (e.g. an
  // optimistic commit resolves, or the track/reference being viewed changes).
  const lastValueRef = useRef(value);
  useEffect(() => {
    if (value !== lastValueRef.current) {
      lastValueRef.current = value;
      setDraft(value);
    }
  }, [value]);

  // Debounced autosave: flush ~1.2s after typing stops so a user who keeps
  // typing doesn't fire a parse per keystroke, but a pause still persists.
  useEffect(() => {
    if (draft.trim() === (value ?? "").trim()) return;
    const id = setTimeout(() => onSave(draft), 1200);
    return () => clearTimeout(id);
  }, [draft, value, onSave]);

  const dirty = draft.trim() !== (value ?? "").trim();

  return (
    <div className="mix-note">
      <span className="mix-label-sub">
        {label} <span className="mix-rating-optional">{hint}</span>
      </span>
      <textarea
        className="mix-note-input"
        rows={3}
        placeholder={placeholder}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => onSave(draft)}
        aria-label={label}
      />
      <ParsedTagsReadout
        parse={parse}
        tagLabels={tagLabels}
        dirty={dirty || saving}
      />
    </div>
  );
}

interface ParsedTagsReadoutProps {
  parse: NoteParse | null;
  tagLabels: Record<string, string>;
  /** True when the note has unsaved edits (so the chips may be out of date). */
  dirty: boolean;
}

/**
 * Shows the structured tags the server parsed from the user's note as small
 * chips, under a clear "parsed from your note" label so it reads as a review of
 * their own words (not an app finding). Unmatched phrases render as plain
 * `other` chips. When the note has unsaved edits we say so rather than implying
 * the chips reflect the latest text.
 */
export function ParsedTagsReadout({
  parse,
  tagLabels,
  dirty,
}: ParsedTagsReadoutProps) {
  const tags = parse?.tags ?? [];
  const other = parse?.other ?? [];
  const hasAny = tags.length > 0 || other.length > 0;

  if (dirty) {
    return (
      <p className="mix-note-parsed-hint muted">
        Tags refresh from your note when you save.
      </p>
    );
  }
  if (!hasAny) return null;

  return (
    <div className="mix-note-parsed">
      <span className="mix-note-parsed-label">Parsed from your note</span>
      <div className="mix-note-parsed-chips">
        {tags.map((t) => (
          <span key={`t-${t}`} className="mix-note-tag">
            {tagLabels[t] ?? t}
          </span>
        ))}
        {other.map((o, i) => (
          <span key={`o-${i}`} className="mix-note-tag other">
            {o}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Tiny inline gauge glyph for the control header (no extra icon import). */
function GaugeBars() {
  return (
    <svg width={16} height={16} viewBox="0 0 16 16" fill="none" aria-hidden>
      <rect x="1.5" y="9" width="3" height="5" rx="1" fill="currentColor" />
      <rect x="6.5" y="5" width="3" height="9" rx="1" fill="currentColor" />
      <rect x="11.5" y="2" width="3" height="12" rx="1" fill="currentColor" />
    </svg>
  );
}
