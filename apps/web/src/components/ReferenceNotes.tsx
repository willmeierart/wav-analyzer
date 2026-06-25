import { useCallback, useEffect, useRef, useState } from "react";
import type { ReferenceNote } from "@wav-analyzer/shared";
import { getReferenceNote, setReferenceNote } from "../api/client";
import { AlertIcon, WaveIcon } from "./icons";
import { NoteEditor } from "./MixLabelControl";

/**
 * The user's OWN freetext note on a gold-standard reference — "why this is a
 * gold standard / what's good about it". References are exemplars the app never
 * judges, so this is the ONLY subjective signal for them, and it is the USER's
 * articulation, never an app verdict. Saving triggers a cheap, cached
 * server-side LLM parse into "valued traits" (mapped onto the grader's known
 * trait axes), shown back as reviewable chips.
 */

/**
 * Display labels for the REFERENCE "valued trait" tag ids the server's parser
 * emits (see `REFERENCE_TRAIT_VOCAB` in `apps/api/app/analysis/note_parse.py`).
 * Keep in sync with the backend vocabulary.
 */
const TRAIT_TAG_LABELS: Record<string, string> = {
  loudness: "Loud / commercial level",
  dynamics: "Dynamic / punchy",
  low_end: "Strong low end",
  tonal_balance: "Balanced tone",
  warmth: "Warm / rich",
  brightness: "Bright / airy",
  clarity: "Clear / clean",
  width: "Wide / spacious",
  punch: "Punchy drums",
  space: "Depth / space",
  groove: "Great groove",
  arrangement: "Strong arrangement",
};

const EMPTY_NOTE: ReferenceNote = { note: "", noteParse: null, updatedAt: 0 };

interface ReferenceNotesProps {
  /** Library reference id this note is keyed by (survives recompute). */
  referenceId: string;
}

export function ReferenceNotes({ referenceId }: ReferenceNotesProps) {
  const [note, setNote] = useState<ReferenceNote>(EMPTY_NOTE);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Guard against a stale in-flight save clobbering a newer one.
  const seqRef = useRef(0);

  useEffect(() => {
    setNote(EMPTY_NOTE);
    setError(null);
    if (!referenceId) return;
    const controller = new AbortController();
    getReferenceNote(referenceId, controller.signal)
      .then((n) => setNote(n))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : "Couldn't load your notes.");
      });
    return () => controller.abort();
  }, [referenceId]);

  const save = useCallback(
    (next: string) => {
      if (!referenceId) return;
      if (next.trim() === (note.note ?? "").trim()) return;
      const prev = note;
      // Optimistic: keep the text, drop the (now-stale) parse until the server
      // returns fresh valued-trait tags.
      setNote({ ...note, note: next, noteParse: null });
      setSaving(true);
      setError(null);
      const mySeq = ++seqRef.current;
      setReferenceNote(referenceId, next)
        .then((saved) => {
          if (mySeq !== seqRef.current) return;
          setNote(saved);
        })
        .catch((err: unknown) => {
          if (mySeq !== seqRef.current) return;
          setNote(prev);
          setError(err instanceof Error ? err.message : "Couldn't save your notes.");
        })
        .finally(() => {
          if (mySeq === seqRef.current) setSaving(false);
        });
    },
    [referenceId, note],
  );

  return (
    <section className="mix-label mix-rating" aria-label="Your notes on this reference">
      <div className="mix-label-head">
        <div className="mix-label-title">
          <span className="ic">
            <WaveIcon size={16} />
          </span>
          <span>Why this is a gold standard</span>
          <span className="card-kicker">your notes · optional</span>
        </div>
        <span className="mix-label-status" aria-live="polite">
          {saving && (
            <span className="muted mix-label-saving">
              <span className="spinner sm" /> Saving…
            </span>
          )}
        </span>
      </div>

      <NoteEditor
        label="What's good about it / why you reach for it"
        placeholder="In your own words — e.g. “the low end is huge but stays tight, and the drums hit really hard without sounding harsh”."
        hint="your own words"
        value={note.note ?? ""}
        parse={note.noteParse ?? null}
        tagLabels={TRAIT_TAG_LABELS}
        saving={saving}
        onSave={save}
      />

      <p className="mix-label-hint">
        <WaveIcon size={12} /> These are your own notes on the reference — the app
        treats it as a gold standard and never grades it.
      </p>

      {error && (
        <div className="mix-label-error" role="alert">
          <AlertIcon size={13} /> {error}
        </div>
      )}
    </section>
  );
}
