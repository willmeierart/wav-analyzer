"""Track 'story' engine — narrate a track's journey, hallucination-safe.

Architecture (two voices, one spine):
- The DATA is the spine: a deterministic, timestamped *event timeline* derived
  from measured signals — section boundaries (from structure), per-section stem
  activity (which elements are playing), energy, brightness and stereo width.
  This decides WHAT happened and WHEN.
- The narration is the storyteller: a templated, LLM-less narrator turns those
  events into readable sentences (so you always get a full story with no API
  key/tokens). An optional LLM pass only rewrites the *language* — it is handed
  the event list and forbidden from inventing events, timestamps, or elements.

Calibration against a human-annotated reference (James Shinra - Pinwheel) showed
stem entrances/exits track perceived arrangement moments far better than the
spectral section labels, so the story is built on stem activity. It is fully
general: a looping track reads as "stays largely consistent", an ambient piece
reads as its own gentle journey — drama is only ever reported, never invented.

Stems run in the opt-in deep ML pass, so this module lives there too.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

import librosa
import numpy as np

from ..config import LLMConfig, load_llm_config
from ..schema import StructureReport
from .dsp import EPS, db
from .loader import LoadedAudio
from .stems import STEM_DISPLAY, StemSet
from .structure import FEATURE_SR, _groove_signature, assign_groove_variants

logger = logging.getLogger("wav_analyzer.story")

# A stem counts as "active" in a section if within this many dB of that stem's
# own loudest section, and above an absolute floor (avoids calling near-silence
# "active").
ACTIVE_REL_DB = 12.0
ACTIVE_FLOOR_DB = -45.0

# Friendly, honest stem display names live in one place (``stems.STEM_DISPLAY``)
# so every prose layer agrees. Demucs' "vocals" stem captures the lead/top-line
# melodic content on instrumental electronic tracks, so it displays as
# "Lead / Melody" (the internal stem key stays "vocals").


@dataclass
class StorySection:
    index: int
    startSec: float
    endSec: float
    label: str
    activeStems: list[str]
    energyDb: float
    centroidHz: float
    widthIndex: float
    descriptor: str
    # Intra-section dynamics (mirrors structure.Section): a short descriptor of
    # how energy moves *within* the section + a coarse 0..1 energy contour.
    dynamics: str = ""
    energyShape: list[float] = field(default_factory=list)
    # A/B groove variant (mirrors structure.Section): "A"/"B" when multiple
    # grooves are confidently distinguished, else ``None`` (plain groove).
    grooveVariant: str | None = None
    grooveConfidence: float | None = None


@dataclass
class StoryEvent:
    timeSec: float
    time: str  # mm:ss
    kind: (
        str  # entrance | exit | drop | breakdown | lift | pullback | widen | narrow | intro | outro
    )
    text: str


@dataclass
class StoryResult:
    journey: str  # short prose summary (deterministic by default)
    timeline: list[StoryEvent]  # detailed, timestamped events
    sections: list[StorySection]
    form: str
    llmUsed: bool
    caveat: str
    # Discrete transition moments (drops) at section boundaries — the spine
    # shared with structure: a drop is an event, never a long block.
    transitions: list[StoryEvent] = field(default_factory=list)


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(round(t % 60)):02d}"


def _seg_rms_db(x: np.ndarray) -> float:
    return db(np.sqrt(np.mean(x**2) + EPS)) if x.size else -120.0


def _seg_centroid(mono: np.ndarray, sr: int) -> float:
    if mono.size < 256:
        return 0.0
    mag = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    return float(np.sum(freqs * mag) / (np.sum(mag) + EPS))


def _seg_width(audio: LoadedAudio, i0: int, i1: int) -> float:
    if audio.channels < 2:
        return 0.0
    left = audio.samples[0][i0:i1].astype(np.float64)
    right = audio.samples[1][i0:i1].astype(np.float64)
    if left.size == 0:
        return 0.0
    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    return float(np.sqrt(np.mean(side**2)) / (np.sqrt(np.mean(mid**2)) + EPS))


def _raw_sections(audio: LoadedAudio, structure: StructureReport, stem_set: StemSet) -> list[dict]:
    """Per-structure-section measurements + stem activity."""
    sr = audio.sample_rate
    ssr = stem_set.sample_rate
    # Carry the structure section's cluster id alongside its bounds: it is the
    # self-similarity label the merge uses to keep timbrally-distinct parts apart
    # (a single self-similar cluster stays one block; a real part-change to a
    # different cluster is never merged away). ``-1`` is the no-structure fallback.
    bounds = [(s.startSec, s.endSec, int(s.cluster)) for s in structure.sections] or [
        (0.0, audio.duration_sec, -1)
    ]

    # Each stem's level per section, plus its max for the relative-active test.
    stem_lvls: dict[str, list[float]] = {n: [] for n in stem_set.stems}
    for t0, t1, _cluster in bounds:
        for name, st in stem_set.stems.items():
            j0, j1 = int(t0 * ssr), int(t1 * ssr)
            stem_lvls[name].append(_seg_rms_db(st.mono[j0:j1].astype(np.float64)))
    stem_max = {n: (max(v) if v else -120.0) for n, v in stem_lvls.items()}

    out: list[dict] = []
    mono = audio.mono.astype(np.float64)
    for i, (t0, t1, cluster) in enumerate(bounds):
        i0, i1 = int(t0 * sr), max(int(t0 * sr) + 1, int(t1 * sr))
        seg = mono[i0:i1]
        active = [
            n
            for n in stem_set.stems
            if stem_lvls[n][i] > stem_max[n] - ACTIVE_REL_DB and stem_lvls[n][i] > ACTIVE_FLOOR_DB
        ]
        out.append(
            {
                "startSec": float(t0),
                "endSec": float(t1),
                "energyDb": _seg_rms_db(seg),
                "centroidHz": _seg_centroid(seg, sr),
                "widthIndex": _seg_width(audio, i0, i1),
                "active": active,
                "cluster": cluster,
            }
        )
    return out


# A timbral part-change can survive even when the active-stem set and energy look
# steady (e.g. a harmonic/lead change over the same drums+bass at the same level).
# So the merge is guarded: two sections that share a stem set + energy are only
# merged when they ALSO belong to the same self-similarity cluster AND haven't
# moved much in spectral centroid / stereo width. This stops the "same active
# stems + < 2.5 dB" rule from collapsing a real groove/section/groove into one
# block, while a genuinely monolithic track (one self-similar cluster throughout)
# still merges into its single groove.
MERGE_CENTROID_OCT = 0.6  # > this much frame-centroid movement (octaves) = a part change
MERGE_WIDTH_DELTA = 0.18  # > this much stereo-width movement = a part change


def _merge(raw: list[dict]) -> list[dict]:
    """Merge adjacent sections with the same active-stem set, similar energy AND
    the same timbral character (cluster / spectral centroid / stereo width).

    Fixes over-segmentation (a long calm passage split into many fragments) so the
    story reads in musically meaningful blocks, WITHOUT collapsing real
    timbral/harmonic part-changes that happen to keep the same stems at the same
    level (which previously merged a groove/section/groove into one block).
    """
    if not raw:
        return raw

    def _centroid_oct_move(a: float, b: float) -> float:
        if a <= 0.0 or b <= 0.0:
            return 0.0
        return abs(np.log2(max(a, 20.0) / max(b, 20.0)))

    merged: list[dict] = [dict(raw[0])]
    for s in raw[1:]:
        prev = merged[-1]
        same_set = set(s["active"]) == set(prev["active"])
        close_energy = abs(s["energyDb"] - prev["energyDb"]) < 2.5
        # Same self-similarity cluster (a different cluster is a real part change).
        # ``-1`` is the no-structure fallback and never blocks a merge.
        same_cluster = (
            s.get("cluster", -1) == prev.get("cluster", -1) or s.get("cluster", -1) == -1
        )
        # Steady timbre: spectral centroid and stereo width haven't moved much.
        steady_timbre = (
            _centroid_oct_move(s["centroidHz"], prev["centroidHz"]) <= MERGE_CENTROID_OCT
            and abs(s["widthIndex"] - prev["widthIndex"]) <= MERGE_WIDTH_DELTA
        )
        if same_set and close_energy and same_cluster and steady_timbre:
            prev["endSec"] = s["endSec"]
            # Energy/centroid/width become duration-agnostic means (good enough).
            for k in ("energyDb", "centroidHz", "widthIndex"):
                prev[k] = (prev[k] + s[k]) / 2.0
        else:
            merged.append(dict(s))
    return merged


def _label_sections(merged: list[dict]) -> tuple[list[str], list[bool]]:
    """General, stem-driven labels + per-boundary drop-entry flags.

    Energy is judged in dB *below the loudest section* (robust to a near-silent
    intro/outro skewing a min-max normalization). Crucially a "drop" is NOT a
    section label here — it is a transition MOMENT. The sustained full-energy
    body is always labelled "groove"; the boundary entering a groove is flagged
    as a drop only when the drums *re-enter after being absent* once a groove was
    already established (a breakdown -> drop lift), so the first time the beat
    arrives reads as the groove settling in and only the genuine post-breakdown
    lift reads as a drop moment.
    """
    n = len(merged)
    energies = np.array([m["energyDb"] for m in merged], dtype=np.float64)
    peak = float(energies.max())

    def below(i: int) -> float:
        return peak - float(energies[i])  # dB below the loudest section

    labels: list[str] = []
    drop_entries: list[bool] = []
    groove_established = False
    for i, m in enumerate(merged):
        active = set(m["active"])
        drums = "drums" in active
        bass = "bass" in active
        prev_drums = "drums" in set(merged[i - 1]["active"]) if i > 0 else False
        b = below(i)
        next_b = below(i + 1) if i + 1 < n else 99.0
        is_drop = False

        if i == 0 and not (drums and bass and b <= 3.0):
            label = "intro"
        elif i == n - 1 and (b >= 6.0 or len(active) <= 1):
            label = "outro"
        elif not drums and groove_established and 0 < i < n - 1 and b >= 4.0:
            label = "breakdown"  # a breakdown only makes sense after a groove
        elif drums and bass and b <= 3.5:
            # Full-energy beat body is always "groove"; the boundary entering it
            # is a drop moment only when drums re-enter after a gap mid-track.
            label = "groove"
            is_drop = groove_established and not prev_drums
        elif next_b <= b - 3.0:
            label = "build"  # clearly rising into a louder next section
        else:
            label = "section"

        if drums:
            groove_established = True
        labels.append(label)
        drop_entries.append(is_drop)
    return labels, drop_entries


def _describe(section: dict, label: str, dynamics: str = "") -> str:
    stems = [STEM_DISPLAY.get(s, s) for s in section["active"]]
    if not stems:
        elements = "near-silence"
    elif len(stems) == 1:
        elements = stems[0]
    else:
        elements = ", ".join(stems[:-1]) + " and " + stems[-1]
    bright = section["centroidHz"]
    tone = "dark" if bright < 600 else ("bright" if bright > 1800 else "midrange")
    width = section["widthIndex"]
    space = "wide" if width > 0.5 else ("narrow/centered" if width < 0.2 else "moderate width")
    tail = f", {dynamics}" if dynamics else ""
    return f"{label}: {elements} — {tone}, {space}{tail}"


def _energy_shape(
    mono: np.ndarray, sr: int, t0: float, t1: float
) -> tuple[list[float], float, float]:
    """Coarse 0..1 energy contour across a section + (trend, range) in dB.

    Splits the span into up to 8 sub-blocks of RMS-dB, normalised within the
    section. ``trend`` is the second-half minus first-half mean (rise > 0);
    ``range`` is the in-section dB spread (intra-section variance).
    """
    i0, i1 = int(t0 * sr), max(int(t0 * sr) + 1, int(t1 * sr))
    seg = mono[i0:i1]
    if seg.size < sr // 2:  # < ~0.5 s: too short to characterise
        return [], 0.0, 0.0
    k = 8
    edges = np.linspace(0, seg.size, k + 1, dtype=int)
    vals = [_seg_rms_db(seg[edges[j] : edges[j + 1]]) for j in range(k) if edges[j + 1] > edges[j]]
    arr = np.array(vals, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    rng = hi - lo
    shape = [round((v - lo) / rng, 3) for v in vals] if rng > EPS else [0.5 for _ in vals]
    h = arr.size // 2
    trend = float(np.mean(arr[h:]) - np.mean(arr[:h]))
    return shape, trend, rng


def _dyn_descriptor(trend_db: float, range_db: float, rel_loud: float) -> str:
    if range_db >= 6.0 and abs(trend_db) < 3.0:
        return "dynamic swell"
    if trend_db >= 3.0:
        return "rising"
    if trend_db <= -3.0:
        return "falling"
    if rel_loud >= 0.7:
        return "sustained-high"
    if rel_loud <= 0.35:
        return "stripped-back"
    return "steady"


def _build_events(
    merged: list[dict], labels: list[str], drop_entries: list[bool]
) -> list[StoryEvent]:
    events: list[StoryEvent] = []
    energies = np.array([m["energyDb"] for m in merged], dtype=np.float64)
    lo, hi = float(energies.min()), float(energies.max())
    span = max(hi - lo, EPS)

    for i, m in enumerate(merged):
        t = m["startSec"]
        if i == 0:
            events.append(
                StoryEvent(
                    t, _mmss(t), "intro", f"Opens with {_describe(m, labels[i]).split(': ', 1)[1]}."
                )
            )
            prev = m
            continue

        prev = merged[i - 1]
        prev_active = set(prev["active"])
        cur_active = set(m["active"])
        entered = [STEM_DISPLAY.get(s, s) for s in m["active"] if s not in prev_active]
        exited = [STEM_DISPLAY.get(s, s) for s in prev["active"] if s not in cur_active]

        dn = (m["energyDb"] - lo) / span - (prev["energyDb"] - lo) / span
        dw = m["widthIndex"] - prev["widthIndex"]

        if drop_entries[i]:
            who = (" as " + ", ".join(entered) + " hit") if entered else ""
            events.append(StoryEvent(t, _mmss(t), "drop", f"The drop lands at {_mmss(t)}{who}."))
        elif labels[i] == "breakdown":
            gone = (" — " + ", ".join(exited) + " drop away") if exited else ""
            events.append(
                StoryEvent(t, _mmss(t), "breakdown", f"It breaks down at {_mmss(t)}{gone}.")
            )
        elif labels[i] == "outro":
            events.append(
                StoryEvent(t, _mmss(t), "outro", f"Winds down into the outro at {_mmss(t)}.")
            )
        else:
            if entered:
                events.append(
                    StoryEvent(
                        t, _mmss(t), "entrance", f"{', '.join(entered)} enters at {_mmss(t)}."
                    )
                )
            if exited:
                events.append(
                    StoryEvent(t, _mmss(t), "exit", f"{', '.join(exited)} drops out at {_mmss(t)}.")
                )

        if dn >= 0.25 and not drop_entries[i]:
            events.append(StoryEvent(t, _mmss(t), "lift", f"Energy lifts at {_mmss(t)}."))
        elif dn <= -0.25 and labels[i] not in ("breakdown", "outro"):
            events.append(StoryEvent(t, _mmss(t), "pullback", f"Energy pulls back at {_mmss(t)}."))
        if dw >= 0.15:
            events.append(
                StoryEvent(t, _mmss(t), "widen", f"The stereo image opens up at {_mmss(t)}.")
            )
        elif dw <= -0.15:
            events.append(StoryEvent(t, _mmss(t), "narrow", f"The image narrows at {_mmss(t)}."))

    # De-dup identical-timestamp duplicates, keep order.
    seen: set[tuple[float, str]] = set()
    uniq: list[StoryEvent] = []
    for e in events:
        key = (round(e.timeSec, 1), e.text)
        if key not in seen:
            seen.add(key)
            uniq.append(e)
    return uniq


def _form_string(labels: list[str]) -> str:
    collapsed: list[str] = []
    for lab in labels:
        if not collapsed or collapsed[-1] != lab:
            collapsed.append(lab)
    return " -> ".join(collapsed)


def _deterministic_journey(
    sections: list[StorySection], labels: list[str], dur: float, drop_entries: list[bool]
) -> str:
    """A faithful prose walkthrough built purely from detected events."""
    if not sections:
        return "Not enough signal to map this track's arrangement."

    # Detect the "stays consistent" case: one merged block (or all same label).
    if len(sections) == 1 or len(set(labels)) == 1:
        body = sections[0].descriptor.split(": ", 1)[-1]
        return (
            f"This track stays largely consistent across its {_mmss(dur)} — {body}. "
            "Rather than a build/drop arc, it holds its groove throughout."
        )

    parts: list[str] = []
    first = sections[0]
    parts.append(
        f"The track opens with an {labels[0]} ({_mmss(first.startSec)}) — "
        f"{first.descriptor.split(': ', 1)[-1]}."
    )
    for i in range(1, len(sections)):
        s = sections[i]
        lab = labels[i]
        when = _mmss(s.startSec)
        body = s.descriptor.split(": ", 1)[-1]
        if drop_entries[i]:
            name = lab if lab.startswith("groove") else "groove"
            parts.append(f"At {when} the drop hits and the {name} takes over — {body}.")
        elif lab.startswith("groove"):
            parts.append(f"The {lab} settles in at {when} — {body}.")
        elif lab == "breakdown":
            parts.append(f"It pulls back into a breakdown around {when} ({body}).")
        elif lab == "build":
            parts.append(f"A build tightens toward {when}.")
        elif lab == "outro":
            parts.append(f"Finally it winds down into the outro near {when} ({body}).")
        else:
            parts.append(f"From {when} it moves into {body}.")
    return " ".join(parts)


_SYSTEM_PROMPT = (
    "You are an expert electronic-music listener narrating the JOURNEY of one track "
    "for its producer. You will receive a STRICT, ordered list of measured events "
    "(timestamps, section labels, which instruments enter/exit, energy and width "
    "moves) plus a factual draft. Rewrite it into a vivid, flowing 3-6 sentence "
    "'story' of how the track unfolds over time. HARD RULES: narrate ONLY the events "
    "given; never invent sections, instruments, timestamps, drops, or moments not in "
    "the list; do not change any timestamp. You may use evocative language for the "
    "feel, but every concrete claim must map to a provided event. No markdown, no "
    "lists, no preamble — just the prose."
)


def _events_payload(sections: list[StorySection], events: list[StoryEvent], form: str) -> dict:
    return {
        "form": form,
        "sections": [
            {"start": _mmss(s.startSec), "label": s.label, "elements": s.activeStems}
            for s in sections
        ],
        "events": [{"time": e.time, "kind": e.kind, "text": e.text} for e in events],
    }


def _call_llm(cfg: LLMConfig, payload: dict, draft: str) -> str:
    import requests

    body = {
        "model": cfg.model,
        "temperature": 0.5,
        "max_tokens": 320,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "MEASURED EVENTS (JSON):\n"
                    + json.dumps(payload, indent=2)
                    + "\n\nFACTUAL DRAFT:\n"
                    + draft
                    + "\n\nRewrite the draft as a flowing story, following the rules."
                ),
            },
        ],
    }
    resp = requests.post(
        f"{cfg.base_url}/chat/completions",
        headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=cfg.timeout_sec,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("empty LLM response")
    return text


def _story_groove_variants(
    audio: LoadedAudio, merged: list[dict], labels: list[str]
) -> tuple[list[str | None], float]:
    """A/B groove variants for the story's merged sections (best-effort).

    Reuses the exact fast-path discriminator (``structure.assign_groove_variants``
    on per-section MFCC + chroma self-similarity) so the deep story applies the
    SAME A vs B logic the fast structure does, just over the story's own
    stem-driven section boundaries. Returns per-section variants ("A"/"B"/None)
    aligned to ``merged`` and a single confidence.
    """
    variants: list[str | None] = [None] * len(merged)
    groove_idx = [i for i, lab in enumerate(labels) if lab == "groove"]
    if len(groove_idx) < 2:
        return variants, 0.0
    mono = audio.mono.astype(np.float32)
    try:
        y = (
            librosa.resample(mono, orig_sr=audio.sample_rate, target_sr=FEATURE_SR)
            if audio.sample_rate != FEATURE_SR
            else mono
        )
    except Exception:
        y = mono
    sigs = [_groove_signature(y, merged[i]["startSec"], merged[i]["endSec"]) for i in groove_idx]
    groove_variants, conf = assign_groove_variants(sigs)
    for gi, v in zip(groove_idx, groove_variants, strict=True):
        variants[gi] = v
    return variants, conf


def analyze_story(
    audio: LoadedAudio,
    structure: StructureReport,
    stem_set: StemSet,
    *,
    use_llm: bool = False,
    cfg: LLMConfig | None = None,
    is_reference: bool = False,
) -> StoryResult:
    # ``is_reference`` is threaded for parity with the rest of the deep pass; the
    # story is purely DESCRIPTIVE narration (entrances/exits/energy moves) with no
    # suggestions, grades, or fixes, so a reference's story is already judgment-
    # free and nothing is suppressed here.
    raw = _raw_sections(audio, structure, stem_set)
    merged = _merge(raw)
    labels, drop_entries = _label_sections(merged)

    # A/B groove variants -> display labels ("groove" becomes "groove A"/"groove
    # B" where a confident split exists); the base ``labels`` keep "groove" so the
    # event/drop logic above is untouched.
    groove_variants, groove_conf = _story_groove_variants(audio, merged, labels)
    display_labels = [
        f"groove {groove_variants[i]}" if groove_variants[i] else lab
        for i, lab in enumerate(labels)
    ]

    mono = audio.mono.astype(np.float64)
    sr = audio.sample_rate
    peak_db = max((m["energyDb"] for m in merged), default=-120.0)

    sections: list[StorySection] = []
    for i, m in enumerate(merged):
        shape, trend, rng = _energy_shape(mono, sr, m["startSec"], m["endSec"])
        rel_loud = float(np.clip(1.0 + (m["energyDb"] - peak_db) / ACTIVE_REL_DB, 0.0, 1.0))
        dynamics = _dyn_descriptor(trend, rng, rel_loud)
        sections.append(
            StorySection(
                index=i,
                startSec=round(m["startSec"], 2),
                endSec=round(m["endSec"], 2),
                label=labels[i],
                activeStems=[STEM_DISPLAY.get(s, s) for s in m["active"]],
                energyDb=round(m["energyDb"], 2),
                centroidHz=round(m["centroidHz"], 1),
                widthIndex=round(m["widthIndex"], 3),
                descriptor=_describe(m, display_labels[i], dynamics),
                dynamics=dynamics,
                energyShape=shape,
                grooveVariant=groove_variants[i],
                grooveConfidence=round(groove_conf, 3) if groove_variants[i] else None,
            )
        )
    events = _build_events(merged, labels, drop_entries)
    transitions = [e for e in events if e.kind == "drop"]
    form = _form_string(display_labels)
    draft = _deterministic_journey(sections, display_labels, audio.duration_sec, drop_entries)

    journey = draft
    llm_used = False
    if use_llm:
        cfg = cfg or load_llm_config()
        if cfg.usable:
            try:
                journey = _call_llm(cfg, _events_payload(sections, events, form), draft)
                llm_used = True
            except Exception as exc:  # noqa: BLE001 - always fall back to the draft
                logger.warning("story LLM unavailable (%s); using deterministic draft.", exc)

    return StoryResult(
        journey=journey,
        timeline=events,
        sections=sections,
        form=form,
        llmUsed=llm_used,
        transitions=transitions,
        caveat=(
            "The journey is built from measured events (section boundaries + stem "
            "entrances/exits + energy/width moves). Subtle melodic changes within a "
            "steady groove may not appear as separate events."
        ),
    )


def story_to_dict(result: StoryResult) -> dict:
    return {
        "journey": result.journey,
        "form": result.form,
        "llmUsed": result.llmUsed,
        "caveat": result.caveat,
        "sections": [asdict(s) for s in result.sections],
        "timeline": [asdict(e) for e in result.timeline],
        "transitions": [asdict(e) for e in result.transitions],
    }
