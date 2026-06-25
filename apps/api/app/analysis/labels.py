"""Persistent user "rate the mix" labels, keyed by source-audio content hash.

These labels are USER METADATA. They MUST NOT influence the analysis
grade/score in any way — ``quality.py`` never reads this module. They exist to
(a) let the user track the state of their own critiqued tracks and (b) be
consumed by the OFFLINE classifier re-tune (``apps/api/_classifier_experiment.py``
/ ``apps/api/_negative_validation.py``), which reads by ``fileHash``.

Design (mirrors the persistence style of :mod:`app.history`):

- Storage is a single plain-JSON file, ``labels.json``, keyed by the sha256
  content hash of the source audio bytes — the SAME key history records and the
  deep cache use. Keying by ``fileHash`` is what makes labels:
    * retroactively attachable to any existing history item (matched by its
      stored ``fileHash``), and
    * directly readable by the offline harness without any DB.
- Atomic write (tmp file + ``replace``) so a crash mid-write never corrupts the
  store. Read/parse failures are LOGGED (not silently swallowed) and degrade to
  an empty store, matching the project's "no swallowed exceptions" rule.

The label is a SUCCESS GRADIENT, not a binary verdict. The primary signal is
``feel`` — a 1..5 "how realized / successful does this mix feel" rating (1 =
least realized, 5 = most realized), persisted by ``fileHash`` so the future
ordinal/relative classifier can consume it as a soft ranking. ``reasons`` are an
optional, secondary "what's holding it back?" context and are INDEPENDENT of the
rating value. ``status``/``severity`` are DEPRECATED (the old binary
"not working" / "happy" framing) — still parsed for back-compat with older
stored records, but no longer surfaced in the UI.

On-disk shape (``labels.json``)::

    {
      "<fileHash>": {
        "status": "not_working" | "happy" | null,   # deprecated, back-compat
        "reasons": ["mud", "harsh", "narrow", ...],  # optional context
        "severity": "minor" | "moderate" | "bad" | null,  # deprecated
        "feel": 1..5 | null,                         # PRIMARY success rating
        "note": "...freetext...",                    # optional companion note
        "noteParse": {                               # cached LLM parse of note
          "tags": ["mud", ...], "other": [...],
          "sourceHash": "...", "model": "...", "parsedAt": <epoch>
        } | null,
        "updatedAt": <unix epoch seconds>
      },
      ...
    }

Reason chip ids deliberately reuse the flaw vocabulary where sensible
(``mud``, ``harsh``, ``narrow``, ``rumble``, ``crushed``, ``bass_phase``) so the
offline re-tune can map a user note straight onto a flaw axis, plus a few
perceptual extras the vocabulary has no exact token for (``weak_low_end``,
``lifeless``, ``other``).

Location: ``apps/api/label_store/labels.json`` by default, overridable via the
``WAV_ANALYZER_LABELS`` env var (point the offline harness at the same path).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

_LOG = logging.getLogger(__name__)

# Allowed values, mirrored from the additive schema (kept local so this module
# has no import dependency on the API/schema layer — avoids cycles, like
# history.py staying decoupled from the Pydantic schema).
_STATUSES = {"not_working", "happy"}
_SEVERITIES = {"minor", "moderate", "bad"}


# --------------------------------------------------------------------------- #
# Storage location                                                            #
# --------------------------------------------------------------------------- #
def labels_path() -> Path:
    """Path to the labels JSON file (override via ``WAV_ANALYZER_LABELS``)."""
    env = os.environ.get("WAV_ANALYZER_LABELS")
    if env:
        p = Path(env)
    else:
        # apps/api/label_store/labels.json (parents[2] == apps/api).
        p = Path(__file__).resolve().parents[2] / "label_store" / "labels.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# Raw read / write                                                            #
# --------------------------------------------------------------------------- #
def _load_raw() -> dict[str, dict]:
    p = labels_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        # A corrupt/unreadable store must not crash the API; log it and start
        # fresh rather than silently swallowing (past bugs came from that).
        _LOG.exception("Could not read labels store at %s; treating as empty", p)
        return {}


def _save_raw(raw: dict[str, dict]) -> None:
    """Atomically persist the whole store (tmp file + replace)."""
    target = labels_path()
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    tmp.replace(target)


# --------------------------------------------------------------------------- #
# Normalization                                                               #
# --------------------------------------------------------------------------- #
def _clean(label: dict) -> dict:
    """Coerce an incoming label dict into the canonical, validated shape.

    Defensive so neither a hand-edited file nor a sloppy client can store a
    nonsense value: unknown statuses/severities collapse to ``None``, reasons are
    deduped non-empty strings, and ``feel`` is clamped to the 1..5 range or
    dropped. Always stamps a fresh ``updatedAt``.
    """
    status = label.get("status")
    status = status if status in _STATUSES else None

    severity = label.get("severity")
    severity = severity if severity in _SEVERITIES else None
    # Severity only makes sense for a "not working" negative.
    if status != "not_working":
        severity = None

    raw_reasons = label.get("reasons") or []
    reasons: list[str] = []
    if isinstance(raw_reasons, list):
        for r in raw_reasons:
            if isinstance(r, str) and r.strip() and r not in reasons:
                reasons.append(r.strip())
    # Reasons ("what's holding it back?") are now INDEPENDENT of the (deprecated)
    # status — a well-realized 4/5 mix can still carry one thing holding it back.

    feel = label.get("feel")
    if isinstance(feel, bool):  # bool is an int subclass — reject explicitly.
        feel = None
    elif isinstance(feel, (int, float)):
        feel = int(round(feel))
        feel = feel if 1 <= feel <= 5 else None
    else:
        feel = None

    # Freetext companion note + its (already-computed) structured parse. The
    # parse is produced by the API layer (it needs the LLM config/network), so
    # this storage layer just passes a dict through untouched — mirroring how it
    # stays decoupled from the Pydantic schema. ``note`` is stripped; a blank
    # note drops any parse so the two can never disagree.
    raw_note = label.get("note")
    note = raw_note.strip() if isinstance(raw_note, str) else ""
    note_parse = label.get("noteParse")
    if not note or not isinstance(note_parse, dict):
        note_parse = None

    return {
        "status": status,
        "reasons": reasons,
        "severity": severity,
        "feel": feel,
        "note": note,
        "noteParse": note_parse,
        "updatedAt": time.time(),
    }


def _is_empty(label: dict) -> bool:
    """True when a label carries no judgement at all (UNLABELED / WIP).

    A freetext note counts as content too — a track the user only annotated (no
    rating) must persist, so its note/parsed tags survive across version bumps.
    """
    return (
        label.get("status") is None
        and not label.get("reasons")
        and label.get("severity") is None
        and label.get("feel") is None
        and not (label.get("note") or "").strip()
    )


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #
def get_label(file_hash: str | None) -> dict | None:
    """Return the stored label dict for a content hash, or ``None`` if unset."""
    if not file_hash:
        return None
    return _load_raw().get(file_hash)


def all_labels() -> dict[str, dict]:
    """The whole store keyed by fileHash (used by the offline harness)."""
    return _load_raw()


def set_label(file_hash: str, label: dict) -> dict:
    """Create/update (or clear) the label for ``file_hash``; return the stored shape.

    An entirely-empty label DELETES the entry so the default UNLABELED state is
    represented by the absence of a record (keeps ``labels.json`` tidy and makes
    "is this track labeled?" a simple membership check for the offline harness).
    """
    if not file_hash:
        raise ValueError("file_hash is required to set a label")

    cleaned = _clean(label)
    raw = _load_raw()
    if _is_empty(cleaned):
        raw.pop(file_hash, None)  # clearing a label removes the entry
    else:
        raw[file_hash] = cleaned
    _save_raw(raw)
    return cleaned
