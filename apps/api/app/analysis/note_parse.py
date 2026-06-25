"""Cheap, cached LLM parsing of user freetext notes into structured tags.

Two kinds of note are parsed, each onto its own FIXED vocabulary:

* ``own`` — a note on the user's OWN track ("what's not working / what you'd
  change"). Parsed into flaw tags that reuse the app's EXISTING reason-chip /
  flaw vocabulary (``mud``, ``harsh``, ``narrow``, ``rumble``, ``crushed``,
  ``bass_phase``, ``weak_low_end``, ``lifeless``, ``dull``, ``clipping``) so the
  offline classifier re-tune can map a note straight onto a flaw axis.
* ``reference`` — a note on a gold-standard REFERENCE ("why this is good").
  Parsed into "valued traits" mapped onto the grader's known trait axes
  (quality sub-score ids + CLAP descriptor ids: ``loudness``, ``dynamics``,
  ``low_end``, ``tonal_balance``, ``warmth``, ``brightness``, ``clarity``,
  ``width``, ``punch``, ``space``, ``groove``, ``arrangement``).

Cost + safety design (mirrors :mod:`app.analysis.narrative`):

* ONE small completion per note edit — short input, small JSON output — and the
  result is PERSISTED alongside the note. It is NEVER re-run on read, on a
  version bump, or during reprocess, so this adds no per-track / per-version
  LLM cost.
* HALLUCINATION GUARD: the prompt instructs the model to ONLY extract/normalize
  what the user actually wrote, mapping each phrase to the closest tag from the
  provided fixed list and dropping anything it must invent. Output is strict
  JSON, parsed DEFENSIVELY (unknown tags filtered out, capped, deduped).
* FALLBACK: with no API key, the toggle off, or ANY error, it degrades to a
  deterministic EMPTY parse (no tags) rather than guessing — so the feature
  always works offline and never fabricates findings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

import requests

from ..config import LLMConfig, load_llm_config
from ..schema import NoteParse

logger = logging.getLogger("wav_analyzer.note_parse")

# --------------------------------------------------------------------------- #
# Fixed vocabularies (id -> human description shown to the LLM only)          #
# --------------------------------------------------------------------------- #
# OWN-track flaw vocabulary. The first eight ids are the EXACT reason-chip ids
# the UI already offers (see ``MIX_LABEL_REASONS`` in the web app) minus the
# free-form ``other`` (handled separately); the rest are flaw axes the offline
# manifest already understands. Keep in sync with the frontend display map.
OWN_FLAW_VOCAB: dict[str, str] = {
    "mud": "muddy, boxy, congested or cluttered low-mids (roughly 200-500 Hz buildup)",
    "harsh": "harsh, brittle, fatiguing, sibilant or too-bright highs (roughly 2-8 kHz)",
    "weak_low_end": "weak, thin, or missing low end — no sub weight or bass power",
    "lifeless": "lifeless, flat, dull energy, boring, no excitement or movement",
    "narrow": "stereo image too narrow, mono, collapsed, or not wide/spacious enough",
    "rumble": "boomy, rumbly, too much sub, or low-frequency rumble/mud below the bass",
    "crushed": "over-compressed, over-limited, squashed, no dynamics or punch left",
    "bass_phase": "bass phase / mono-compatibility problem, low end out of phase",
    "dull": "dull, dark, muffled, lacking air, brightness or high-end sparkle",
    "clipping": "clipping, distortion, no headroom, digital overs, peaking too hot",
}

# REFERENCE valued-trait vocabulary. Ids map onto the grader's known trait axes
# (quality sub-score ids: headroom->loudness, dynamics, low_end, tonal,
# stereo->width, cleanliness->clarity; CLAP descriptors: warmth, brightness,
# punch, space) plus two arrangement/feel axes the user commonly prizes.
REFERENCE_TRAIT_VOCAB: dict[str, str] = {
    "loudness": "loud, commercial level, hits hard, competitive volume",
    "dynamics": "dynamic, punchy transients, breathes, not squashed, great macro-dynamics",
    "low_end": "strong, tight, controlled, deep or powerful low end / bass / sub",
    "tonal_balance": "balanced, natural, even tonal balance across the spectrum",
    "warmth": "warm, rich, full, analog, smooth character",
    "brightness": "bright, crisp, airy, open, detailed highs / top end",
    "clarity": "clear, clean, well-separated, uncluttered, every element audible",
    "width": "wide, spacious, immersive, big stereo image",
    "punch": "punchy, impactful, hard-hitting drums, kick or snare",
    "space": "great use of space, depth, reverb, ambience, three-dimensional",
    "groove": "great groove, rhythm, feel, swing, energy, momentum",
    "arrangement": "strong arrangement, structure, builds, transitions, storytelling",
}

# Defensive output caps so a runaway model response can't bloat the store.
_MAX_TAGS = 8
_MAX_OTHER = 6
_MAX_OTHER_LEN = 80


def note_hash(text: str) -> str:
    """sha256 of the (stripped) note text — the parse-provenance key.

    The empty/blank note hashes to "" so an absent note carries no provenance.
    """
    t = (text or "").strip()
    if not t:
        return ""
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _vocab_for(kind: str) -> dict[str, str]:
    return REFERENCE_TRAIT_VOCAB if kind == "reference" else OWN_FLAW_VOCAB


def _empty_parse(text: str, *, model: str = "") -> NoteParse:
    """Deterministic fallback: no tags, no invention — just provenance."""
    return NoteParse(
        tags=[],
        other=[],
        sourceHash=note_hash(text),
        model=model,
        parsedAt=time.time(),
    )


def _system_prompt(kind: str) -> str:
    vocab = _vocab_for(kind)
    lines = [f"- {tid}: {desc}" for tid, desc in vocab.items()]
    vocab_block = "\n".join(lines)
    if kind == "reference":
        intent = (
            "The producer is describing why a TRUSTED REFERENCE / gold-standard track "
            "is good — the qualities they VALUE about it. Extract ONLY the valued "
            "traits they actually mention."
        )
        tag_word = "valued-trait"
    else:
        intent = (
            "The producer is describing what is NOT working in their OWN mix, or what "
            "they would change. Extract ONLY the flaws / concerns they actually mention."
        )
        tag_word = "flaw"
    return (
        "You are a precise tagging function for short mixing/mastering notes. "
        + intent
        + " Map each thing the producer wrote to the CLOSEST id from this fixed list:\n"
        + vocab_block
        + "\n\nHard rules:\n"
        f"- Use ONLY ids from the list above for `tags`. Never invent an id.\n"
        f"- Only include a {tag_word} the producer actually expressed; do NOT add "
        "anything you cannot directly support from their words. Do NOT infer measured "
        "findings — you have no measurements, only their text.\n"
        "- If a phrase clearly does not match any id, put a SHORT verbatim-ish version "
        "of it in `other` (a few words max). Leave `other` empty if everything mapped.\n"
        "- If the note is empty, vague, or expresses nothing concrete, return empty arrays.\n"
        '- Respond with STRICT JSON only: {"tags": ["id", ...], "other": ["phrase", ...]}. '
        "No prose, no markdown."
    )


def _call_llm(cfg: LLMConfig, kind: str, text: str) -> NoteParse:
    payload = {
        "model": cfg.model,
        "temperature": 0.0,
        "max_tokens": 200,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _system_prompt(kind)},
            {"role": "user", "content": "NOTE:\n" + text.strip()},
        ],
    }
    resp = requests.post(
        f"{cfg.base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=cfg.timeout_sec,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return _coerce(content, kind, text, model=cfg.model)


def _coerce(content: str, kind: str, text: str, *, model: str) -> NoteParse:
    """Defensively turn a raw LLM JSON string into a validated :class:`NoteParse`.

    Unknown / non-string tag ids are dropped, tags are deduped and filtered to
    the fixed vocabulary, and ``other`` entries are trimmed + capped. Any parse
    failure raises so the caller can fall back to the deterministic empty parse.
    """
    obj = json.loads(content)
    if not isinstance(obj, dict):
        raise ValueError("LLM note parse is not a JSON object")

    vocab = _vocab_for(kind)
    raw_tags = obj.get("tags") or []
    tags: list[str] = []
    if isinstance(raw_tags, list):
        for t in raw_tags:
            if isinstance(t, str) and t in vocab and t not in tags:
                tags.append(t)
                if len(tags) >= _MAX_TAGS:
                    break

    raw_other = obj.get("other") or []
    other: list[str] = []
    if isinstance(raw_other, list):
        for o in raw_other:
            if isinstance(o, str):
                s = o.strip()[:_MAX_OTHER_LEN]
                if s and s not in other:
                    other.append(s)
                    if len(other) >= _MAX_OTHER:
                        break

    return NoteParse(
        tags=tags,
        other=other,
        sourceHash=note_hash(text),
        model=model,
        parsedAt=time.time(),
    )


def parse_note(
    text: str,
    *,
    kind: str = "own",
    cfg: LLMConfig | None = None,
    use_llm: bool = True,
) -> NoteParse:
    """Parse a freetext note into a structured, cached :class:`NoteParse`.

    ``kind`` is ``"own"`` (flaw vocabulary) or ``"reference"`` (valued-trait
    vocabulary). A blank note, the LLM toggle off, a missing key, or ANY request
    error all degrade to the deterministic EMPTY parse (no tags) — never a
    guess. Exactly one small completion is made on the success path; the caller
    persists the result so it is never recomputed automatically.
    """
    stripped = (text or "").strip()
    if not stripped:
        return _empty_parse(text)

    if not use_llm:
        logger.info("Note parse skipped (use_llm off); empty tags.")
        return _empty_parse(text)

    cfg = cfg or load_llm_config()
    if not cfg.usable:
        if not cfg.enabled:
            logger.info("Note parse disabled (no LLM); empty tags.")
        elif not cfg.api_key:
            logger.info("Note parse has no API key; empty tags.")
        return _empty_parse(text)

    try:
        return _call_llm(cfg, kind, stripped)
    except requests.HTTPError as exc:
        body = ""
        if exc.response is not None:
            body = exc.response.text[:300]
        logger.warning(
            "Note parse request failed (HTTP %s) — falling back to empty tags. Response: %s",
            getattr(exc.response, "status_code", "?"),
            body,
        )
        return _empty_parse(stripped)
    except Exception as exc:  # noqa: BLE001 - any failure -> safe empty parse
        logger.warning(
            "Note parse unavailable (%s: %s) — falling back to empty tags.",
            type(exc).__name__,
            exc,
        )
        return _empty_parse(stripped)
