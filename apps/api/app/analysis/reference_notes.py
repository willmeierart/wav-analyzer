"""Persistent user notes on library reference tracks, keyed by reference id.

References are gold standards the app never judges, so a freetext note ("why
this is a gold standard / what's good about it") is the ONLY subjective signal
for them — the USER's own articulation of why, never an app verdict.

Why a SEPARATE store (not the reference report cache): the reference library
recomputes a track's full :class:`AnalysisReport` whenever ``ANALYSIS_VERSION``
bumps (see :func:`app.analysis.reference_library.full_report`), overwriting
``reports/<id>.json``. Persisting the note there would wipe it on every recompute.
Instead the note lives in its own ``notes.json`` under the library directory,
keyed by reference id, so it is untouched by report/index recompute — exactly
the survival guarantee the own-track labels get from ``labels.json``.

On-disk shape (``<library>/notes.json``)::

    {
      "<referenceId>": {
        "note": "...freetext...",
        "noteParse": {                  # cached LLM parse (valued traits)
          "tags": ["dynamics", ...], "other": [...],
          "sourceHash": "...", "model": "...", "parsedAt": <epoch>
        } | null,
        "updatedAt": <unix epoch seconds>
      },
      ...
    }

Storage style mirrors :mod:`app.analysis.labels`: a single plain-JSON file,
atomic write (tmp + ``replace``), read/parse failures LOGGED and degraded to an
empty store rather than crashing the API.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

_LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Storage location (co-located with the reference library so it travels with   #
# the references, but in its own file the report recompute never rewrites).    #
# --------------------------------------------------------------------------- #
def notes_path() -> Path:
    """Path to the reference-notes JSON file.

    Lives under the same directory as the reference library (overridable via
    ``WAV_ANALYZER_REF_LIB``, exactly like the library itself), so a deployment
    that relocates the library keeps notes alongside it.
    """
    env = os.environ.get("WAV_ANALYZER_REF_LIB")
    base = Path(env) if env else Path(__file__).resolve().parents[2] / "reference_library"
    base.mkdir(parents=True, exist_ok=True)
    return base / "notes.json"


# --------------------------------------------------------------------------- #
# Raw read / write                                                            #
# --------------------------------------------------------------------------- #
def _load_raw() -> dict[str, dict]:
    p = notes_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        _LOG.exception("Could not read reference notes at %s; treating as empty", p)
        return {}


def _save_raw(raw: dict[str, dict]) -> None:
    target = notes_path()
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    tmp.replace(target)


def _clean(note: str, note_parse: dict | None) -> dict:
    """Coerce a note + (already-computed) parse into the canonical stored shape.

    A blank note drops any parse so the two can never disagree; ``noteParse`` is
    passed through untouched (the API layer produced it with the LLM config).
    """
    text = note.strip() if isinstance(note, str) else ""
    if not text or not isinstance(note_parse, dict):
        note_parse = None
    return {"note": text, "noteParse": note_parse, "updatedAt": time.time()}


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #
def get_note(ref_id: str | None) -> dict | None:
    """Return the stored note dict for a reference id, or ``None`` if unset."""
    if not ref_id:
        return None
    return _load_raw().get(ref_id)


def set_note(ref_id: str, note: str, note_parse: dict | None) -> dict:
    """Create/update (or clear) the note for ``ref_id``; return the stored shape.

    An empty note DELETES the entry, so the default un-annotated state is simply
    the absence of a record (keeps ``notes.json`` tidy).
    """
    if not ref_id:
        raise ValueError("ref_id is required to set a reference note")

    cleaned = _clean(note, note_parse)
    raw = _load_raw()
    if not cleaned["note"]:
        raw.pop(ref_id, None)
    else:
        raw[ref_id] = cleaned
    _save_raw(raw)
    return cleaned


def remove_note(ref_id: str) -> None:
    """Drop a reference's note (called when the reference itself is removed)."""
    if not ref_id:
        return
    raw = _load_raw()
    if raw.pop(ref_id, None) is not None:
        _save_raw(raw)
