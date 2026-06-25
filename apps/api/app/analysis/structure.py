"""Arrangement / song-structure analysis for melodic / electro / IDM dance music.

This is the *subjective arrangement* feature, so it is built to be honest rather
than confident: boundaries come from a peer-reviewed segmentation method
(Laplacian spectral clustering, McFee & Ellis, ISMIR 2014) and section *labels*
are only specialised away from the neutral ``"section"`` when the per-section
feature evidence clearly matches a dance-music prototype. Every section carries a
calibrated ``confidence`` in ``[0, 1]`` derived from how strongly its features
match the prototype, capped modestly because the labels are inferred.
"""

from __future__ import annotations

import librosa
import numpy as np

from ..schema import (
    Assessment,
    Section,
    SectionFeatures,
    StructureReport,
    TimeSeries,
    Transition,
)
from .dsp import EPS, butter_band, db, power_db, rms
from .loader import LoadedAudio
from .rhythm import BeatGrid
from .spectral import BANDS as SPECTRAL_BANDS

# Feature extraction sample rate. Real section times stay in true seconds.
FEATURE_SR = 22050
HOP = 512
N_FFT = 2048

# Crossover edges for per-section band energy.
LOW_HZ = 200.0
HIGH_HZ = 2000.0

# A specialised label only wins if its prototype score beats this baseline,
# which doubles as the implicit "generic section" score. Kept deliberately high
# so the honest "section" label wins unless a prototype clearly fits.
SECTION_BASE = 0.5
# Specialised labels are inferred, so confidence is capped here.
MAX_CONF = 0.85

# dB window below the track's loudest section that still counts as "loud".
# Drives a robust relative-loudness measure that, unlike plain min-max
# normalisation, is not wrecked by a single near-silent intro/outro section.
LOUD_WINDOW_DB = 10.0
LOW_WINDOW_DB = 12.0

# Groove gates, intentionally general across genres. A sustained section is only
# a full-energy "groove" (the body that used to be mislabelled a minutes-long
# "drop") when it is (relatively) among the loudest, (absolutely) rhythmically
# busy, and clears an absolute energy floor so a quiet track's loudest section is
# not mislabelled just for being its own peak.
GROOVE_LOUD_GATE = 0.78
GROOVE_ONSET_FLOOR = 3.0  # onsets / second (level-independent busyness gate)
GROOVE_ENERGY_FLOOR_DB = -30.0
# Threshold on the groove score used only for the build look-ahead / first-groove.
GROOVE_PRELIM = 0.55

# A DROP is a transition MOMENT, not a section: it sits at the up-energy boundary
# that *precedes* a groove. It fires when entering a groove from a non-groove
# region lifts energy by at least this much (measured as the larger of the
# boundary-window step and the section-mean contrast, so a smooth build into the
# groove still registers the entry as the drop moment).
DROP_STEP_DB = 2.0
# A bigger up-step into a *non*-groove louder section is a gentler "lift".
LIFT_STEP_DB = 5.0
TRANSITION_WIN_SEC = 3.0  # window each side of a boundary for the step read

# Intra-section dynamics: a sustained section is split (bar-snapped where a grid
# exists) only when it contains a clear, sustained internal energy rise of at
# least this much and both parts clear the minimum section length. Kept high so
# we characterise (descriptor + shape) far more often than we subdivide,
# preserving the anti-over-indexing behaviour.
SUBDIVIDE_RISE_DB = 5.0
# dB thresholds for the per-section dynamics descriptor.
DYN_TREND_DB = 3.0
DYN_SWELL_RANGE_DB = 6.0


def analyze_structure(audio: LoadedAudio, grid: BeatGrid | None = None) -> StructureReport:
    duration = float(audio.duration_sec)
    mono_native = audio.mono.astype(np.float32)

    # Resample for feature extraction (cheaper, librosa-friendly), keep times real.
    try:
        if audio.sample_rate != FEATURE_SR and mono_native.size:
            y = librosa.resample(mono_native, orig_sr=audio.sample_rate, target_sr=FEATURE_SR)
        else:
            y = mono_native
    except Exception:
        y = mono_native

    # Degenerate / very short input: emit a single honest "section".
    if y.size < FEATURE_SR or duration < 1.0:
        return _trivial_report(audio, duration)

    # --- Frame-level features -------------------------------------------------
    rms_frames = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    rms_db = db(rms_frames).astype(np.float64)
    frame_times = librosa.frames_to_time(np.arange(rms_db.size), sr=FEATURE_SR, hop_length=HOP)

    try:
        centroid = librosa.feature.spectral_centroid(
            y=y, sr=FEATURE_SR, n_fft=N_FFT, hop_length=HOP
        )[0]
    except Exception:
        centroid = np.zeros_like(rms_db)

    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=FEATURE_SR, hop_length=HOP)
    except Exception:
        onset_env = np.zeros_like(rms_db)

    try:
        onset_times = librosa.onset.onset_detect(y=y, sr=FEATURE_SR, hop_length=HOP, units="time")
    except Exception:
        onset_times = np.array([])

    # --- Boundaries via Laplacian spectral clustering -------------------------
    k = int(np.clip(round(duration / 30.0), 4, 9))
    seg_ids, block_size, method = _segment(y, k)
    block_dur = block_size * HOP / FEATURE_SR
    raw_segments = _segments_from_ids(seg_ids, block_dur, duration)
    # Snap boundaries onto the bar grid so section edges land on musical bars
    # (cleaner than mid-bar block edges), then merge out short slivers.
    bar_times = grid.downbeats if grid is not None else np.array([])
    raw_segments = _snap_to_bars(raw_segments, bar_times, duration)
    segments = _merge_short(raw_segments, _min_section(duration))

    # --- Per-section features -------------------------------------------------
    feats = [_section_features(audio, y, t0, t1, onset_times) for (t0, t1, _cluster) in segments]

    e_db = np.array([f["energyDb"] for f in feats], dtype=np.float64)
    lo_db = np.array([f["lowDb"] for f in feats], dtype=np.float64)
    on_den = np.array([f["onsetDensity"] for f in feats], dtype=np.float64)
    hr = np.array([f["harmonicRatio"] for f in feats], dtype=np.float64)
    clusters = np.array([c for (_t0, _t1, c) in segments], dtype=int)

    # Relative loudness (robust to a near-silent intro/outro) drives every
    # comparison; onset density is min-max'd for relative busyness.
    loud = _relative_loudness(e_db, LOUD_WINDOW_DB)
    lo_loud = _relative_loudness(lo_db, LOW_WINDOW_DB)
    on_norm = _minmax(on_den)

    ramps = np.array([_ramp(rms_db, frame_times, t0, t1) for (t0, t1, _c) in segments])
    cen_ramps = np.array(
        [_ramp(centroid, frame_times, t0, t1, scale="rel") for (t0, t1, _c) in segments]
    )

    # Loud, recurring clusters reinforce "drop" identity (chorus-like repeats).
    recurring_loud = _recurring_loud_clusters(clusters, loud)

    # --- Labelling ------------------------------------------------------------
    n = len(segments)
    # First pass: identify probable grooves (sustained full-energy bodies) so
    # builds can reference the next groove and so "intro" is only offered to
    # sections preceding the first groove. A DROP is NOT a label here -- it is
    # detected later as a transition moment at the boundary entering a groove.
    groove_score = np.array(
        [
            _score_groove(
                loud[i],
                lo_loud[i],
                on_norm[i],
                on_den[i],
                e_db[i],
                clusters[i] in recurring_loud,
            )
            for i in range(n)
        ]
    )
    prelim_groove = groove_score > GROOVE_PRELIM
    first_groove = int(np.argmax(prelim_groove)) if bool(prelim_groove.any()) else n

    # First pass: one label per Laplacian block.
    block_labels: list[str] = []
    block_conf: list[float] = []
    for i in range(n):
        t0, t1, _cluster = segments[i]
        next_is_groove = bool(prelim_groove[i + 1]) if i + 1 < n else False

        scores = {
            "groove": float(groove_score[i]),
            "build": _score_build(ramps[i], cen_ramps[i], on_norm[i], next_is_groove),
        }
        if first_groove < i < n - 1:
            # A breakdown is contextual: it sits *between* grooves -- never before
            # the first groove (that region is the intro) and never as the final
            # section (that is the outro).
            scores["breakdown"] = _score_breakdown(loud[i], hr[i], on_norm[i], lo_loud[i])
        # Intro: only the leading, pre-first-groove sections (and only early on).
        if i < first_groove and t0 < 0.30 * duration:
            scores["intro"] = _score_intro(loud[i], lo_loud[i], ramps[i])
        # Outro: the final section, or a clearly quieter tail in the last 20%.
        if i == n - 1 or (t0 > 0.80 * duration and loud[i] < 0.6):
            scores["outro"] = _score_outro(loud[i], loud[i - 1] if i > 0 else loud[i], ramps[i])

        label, score = max(scores.items(), key=lambda kv: kv[1])
        if score <= SECTION_BASE:
            label, confidence = "section", round(0.3 + 0.1 * float(loud[i]), 3)
        else:
            confidence = round(min(MAX_CONF, 0.35 + 0.5 * score), 3)

        block_labels.append(label)
        block_conf.append(confidence)

    # --- Post-labelling smoothing + merge ------------------------------------
    # The Laplacian boundaries stay; we only collapse the *labelling*. First
    # absorb a short, neutral "section" sliver flanked by the same specialised
    # label (e.g. a brief busy moment inside an otherwise calm middle), then
    # merge consecutive equal-label blocks so a sustained region reads as ONE
    # section instead of several adjacent chunks with an identical label.
    block_labels = _bridge_islands(block_labels, segments, loud, duration)
    runs = _label_runs(block_labels)

    # Collapse runs into merged section records (still just spans + label/conf).
    merged: list[dict] = []
    for a, b in runs:
        t0 = segments[a][0]
        t1 = segments[b][1]
        durs = np.array([segments[j][1] - segments[j][0] for j in range(a, b + 1)])
        confs = np.array([block_conf[j] for j in range(a, b + 1)])
        merged.append(
            {
                "t0": float(t0),
                "t1": float(t1),
                "label": block_labels[a],
                # Duration-weighted confidence keeps the merged block honest.
                "confidence": round(float(np.average(confs, weights=durs)), 3),
                # Identity of the longest sub-block represents the merged run.
                "cluster": int(segments[a + int(np.argmax(durs))][2]),
            }
        )

    # --- Intra-section dynamics: subdivide on a clear sustained rise ----------
    # Improves fidelity of the part that is most of the track without regressing
    # into label-spam: only a clear, bar-snapped internal rise splits a section.
    track_peak_db = float(np.max(e_db)) if e_db.size else -120.0
    merged = _subdivide_sections(merged, rms_db, frame_times, bar_times, duration)

    # --- Build Section objects (with dynamics descriptor + energy shape) ------
    sections: list[Section] = []
    labels: list[str] = []
    merged_segments: list[tuple[float, float, int]] = []
    for idx, m in enumerate(merged):
        t0, t1 = m["t0"], m["t1"]
        label = m["label"]
        cluster = m["cluster"]
        mf = _section_features(audio, y, t0, t1, onset_times)
        rel_loud = float(_relative_for(track_peak_db, float(mf["energyDb"])))
        dynamics, shape = _intra_dynamics(rms_db, frame_times, t0, t1, rel_loud)

        labels.append(label)
        merged_segments.append((float(t0), float(t1), cluster))
        sections.append(
            Section(
                index=idx,
                startSec=round(t0, 3),
                endSec=round(t1, 3),
                label=label,  # type: ignore[arg-type]
                confidence=m["confidence"],
                energyDb=round(float(mf["energyDb"]), 2),
                cluster=cluster,
                dynamics=dynamics,
                energyShape=shape,
                features=SectionFeatures(
                    lowDb=round(float(mf["lowDb"]), 2),
                    highDb=round(float(mf["highDb"]), 2),
                    onsetDensity=round(float(mf["onsetDensity"]), 3),
                    widthIndex=round(float(mf["widthIndex"]), 3),
                    harmonicRatio=round(float(mf["harmonicRatio"]), 3),
                    mudRatio=float(mf.get("mudRatio", 0.0)),
                    centroidHz=float(mf.get("centroidHz", 0.0)),
                    tiltDbPerOct=float(mf.get("tiltDbPerOct", 0.0)),
                    bandShares=dict(mf.get("bandShares", {}) or {}),
                ),
            )
        )

    # --- Transition moments (drops) + build timestamps -----------------------
    # A drop is the up-energy boundary entering a groove, emitted as a discrete
    # event, NOT a long block. Builds stay as riser-end timestamps.
    transitions = _detect_transitions(merged_segments, labels, rms_db, frame_times, duration)
    drops = [round(t.timeSec, 2) for t in transitions if t.kind == "drop"]
    builds = [round(merged_segments[i][1], 2) for i, lab in enumerate(labels) if lab == "build"]

    # --- Display curves -------------------------------------------------------
    energy_curve = _curve(frame_times, rms_db, 900, round_to=2)
    nov = _minmax(onset_env)
    nov_times = librosa.frames_to_time(np.arange(nov.size), sr=FEATURE_SR, hop_length=HOP)
    novelty_curve = _curve(nov_times, nov, 900, round_to=4)

    # --- A/B groove discrimination (best-effort, additive) -------------------
    # If the track has multiple "groove" sections, decide whether they are the
    # same material (a repeat) or distinct (A vs B) from per-section feature
    # self-similarity, and stamp the variant onto those sections. Runs AFTER all
    # groove-dependent passes (transitions/drops/builds), so those keep using the
    # base "groove" label; only the display labels gain the A/B suffix.
    display_labels, groove_assessment = _apply_groove_variants(sections, labels, y)

    form = _form_string(display_labels)
    assessments = _assess(sections, display_labels, drops, builds, method)
    if groove_assessment is not None:
        assessments.append(groove_assessment)

    return StructureReport(
        durationSec=round(duration, 3),
        sections=sections,
        energyCurve=energy_curve,
        noveltyCurve=novelty_curve,
        drops=drops,
        builds=builds,
        form=form,
        assessments=assessments,
        transitions=transitions,
    )


# --------------------------------------------------------------------------- #
# Segmentation (McFee & Ellis 2014 Laplacian spectral clustering)             #
# --------------------------------------------------------------------------- #
def _segment(y: np.ndarray, k: int) -> tuple[np.ndarray, int, str]:
    """Return per-block cluster ids, the block size in frames, and the method.

    Features are aggregated into ~0.5 s blocks (capped so the affinity matrix
    stays small) before clustering. Falls back from Laplacian -> agglomerative
    -> uniform so it can never crash the request.
    """
    try:
        cqt = np.abs(librosa.cqt(y=y, sr=FEATURE_SR, hop_length=HOP, bins_per_octave=12, n_bins=72))
        cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
        mfcc = librosa.feature.mfcc(y=y, sr=FEATURE_SR, hop_length=HOP, n_mfcc=13)
    except Exception:
        cqt_db = librosa.feature.melspectrogram(y=y, sr=FEATURE_SR, hop_length=HOP)
        cqt_db = librosa.power_to_db(cqt_db, ref=np.max)
        mfcc = cqt_db

    n_frames = cqt_db.shape[1]
    min_bs = max(1, int(round(0.5 * FEATURE_SR / HOP)))
    block_size = max(min_bs, int(np.ceil(n_frames / 600)))

    rec_feat, n_blocks = _block_agg(cqt_db, block_size)
    path_feat, _ = _block_agg(mfcc, block_size)

    k = int(np.clip(k, 2, max(2, n_blocks - 1)))

    try:
        seg_ids = _laplacian_cluster(rec_feat, path_feat, k)
        return seg_ids, block_size, "laplacian"
    except Exception:
        pass

    try:
        bounds = librosa.segment.agglomerative(rec_feat, k)
        seg_ids = np.zeros(n_blocks, dtype=int)
        for sid, start in enumerate(bounds):
            seg_ids[start:] = sid
        return seg_ids, block_size, "agglomerative"
    except Exception:
        pass

    # Uniform fallback.
    seg_ids = np.minimum((np.arange(n_blocks) * k) // max(1, n_blocks), k - 1)
    return seg_ids.astype(int), block_size, "uniform"


def _laplacian_cluster(rec_feat: np.ndarray, path_feat: np.ndarray, k: int) -> np.ndarray:
    import scipy.linalg
    import scipy.ndimage
    import scipy.sparse.csgraph
    from sklearn.cluster import KMeans

    n = rec_feat.shape[1]
    if n < max(4, k + 1):
        raise ValueError("too few blocks for Laplacian clustering")

    # Long-range repetition affinity, diagonal-enhanced.
    width = min(3, max(1, n // 10))
    rec = librosa.segment.recurrence_matrix(rec_feat, mode="affinity", sym=True, width=width)
    try:
        df = librosa.segment.timelag_filter(scipy.ndimage.median_filter)
        rec = df(rec, size=(1, 7))
    except Exception:
        pass

    # Local sequential (path) affinity from timbre (MFCC) distance.
    dist = np.sum(np.diff(path_feat, axis=1) ** 2, axis=0)
    sigma = np.median(dist) + EPS
    sim = np.exp(-dist / sigma)
    path = np.diag(sim, k=1) + np.diag(sim, k=-1)

    # Balance the two graphs (McFee & Ellis): match their degree distributions.
    deg_path = path.sum(axis=1)
    deg_rec = rec.sum(axis=1)
    denom = np.sum((deg_path + deg_rec) ** 2) + EPS
    mu = float(deg_path.dot(deg_path + deg_rec) / denom)
    mu = float(np.clip(mu, 0.0, 1.0))
    affinity = mu * rec + (1.0 - mu) * path

    lap = scipy.sparse.csgraph.laplacian(affinity, normed=True)
    _evals, evecs = scipy.linalg.eigh(lap)
    evecs = scipy.ndimage.median_filter(evecs, size=(9, 1))

    cnorm = np.cumsum(evecs**2, axis=1) ** 0.5
    x = evecs[:, :k] / (cnorm[:, k - 1 : k] + EPS)

    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    return km.fit_predict(x).astype(int)


def _block_agg(x: np.ndarray, bs: int) -> tuple[np.ndarray, int]:
    n = x.shape[1]
    nb = int(np.ceil(n / bs))
    out = np.empty((x.shape[0], nb), dtype=np.float64)
    for i in range(nb):
        out[:, i] = np.median(x[:, i * bs : (i + 1) * bs], axis=1)
    return out, nb


def _segments_from_ids(
    seg_ids: np.ndarray, block_dur: float, duration: float
) -> list[tuple[float, float, int]]:
    segments: list[tuple[float, float, int]] = []
    start = 0
    for i in range(1, len(seg_ids) + 1):
        if i == len(seg_ids) or seg_ids[i] != seg_ids[start]:
            t0 = start * block_dur
            t1 = duration if i == len(seg_ids) else i * block_dur
            segments.append((float(t0), float(min(t1, duration)), int(seg_ids[start])))
            start = i
    if not segments:
        segments = [(0.0, duration, 0)]
    return segments


def _snap_to_bars(
    segments: list[tuple[float, float, int]],
    bar_times: np.ndarray,
    duration: float,
) -> list[tuple[float, float, int]]:
    """Move each internal boundary to the nearest downbeat (bar start).

    A boundary only snaps when a bar line sits within ~half a bar, so an edge is
    nudged onto the musical grid without being dragged far from where the
    segmentation actually changed. The first start stays at 0 and the last end
    at ``duration``; boundaries are kept strictly increasing so no section
    collapses. No-op when no bar grid is available (keeps the fallback intact).
    """
    if bar_times.size < 2 or len(segments) < 2:
        return segments

    bars = np.sort(np.asarray(bar_times, dtype=np.float64))
    bar_len = float(np.median(np.diff(bars)))
    if bar_len <= 0:
        return segments
    tol = 0.5 * bar_len

    clusters = [c for (_a, _b, c) in segments]
    bounds = [segments[0][0]] + [seg[1] for seg in segments]  # n+1 boundaries

    snapped = list(bounds)
    for i in range(1, len(bounds) - 1):  # never move the outer endpoints
        b = bounds[i]
        j = int(np.argmin(np.abs(bars - b)))
        if abs(float(bars[j]) - b) <= tol:
            snapped[i] = float(bars[j])

    # Enforce strictly increasing boundaries (drop any that would invert).
    out: list[tuple[float, float, int]] = []
    prev = snapped[0]
    for i in range(len(clusters)):
        t1 = snapped[i + 1]
        if t1 <= prev:  # snapping collapsed this segment; fold into the next
            continue
        out.append((float(prev), float(min(t1, duration)), int(clusters[i])))
        prev = t1
    if not out:
        return segments
    # Make sure the tail reaches the full duration.
    last = out[-1]
    out[-1] = (last[0], float(duration), last[2])
    return out


def _merge_short(
    segments: list[tuple[float, float, int]], min_dur: float
) -> list[tuple[float, float, int]]:
    merged: list[list] = []
    for t0, t1, cluster in segments:
        if merged and (t1 - t0) < min_dur:
            merged[-1][1] = t1  # absorb into previous, keep its cluster/identity
        else:
            merged.append([t0, t1, cluster])
    # A short leading segment can survive; fold it forward if a neighbour exists.
    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_dur:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [(float(a), float(b), int(c)) for a, b, c in merged]


def _min_section(duration: float) -> float:
    return float(min(6.0, max(2.0, duration / 6.0)))


# --------------------------------------------------------------------------- #
# Per-section feature extraction                                               #
# --------------------------------------------------------------------------- #
def _section_features(
    audio: LoadedAudio,
    y: np.ndarray,
    t0: float,
    t1: float,
    onset_times: np.ndarray,
) -> dict:
    i0 = int(t0 * FEATURE_SR)
    i1 = max(i0 + 1, int(t1 * FEATURE_SR))
    seg = y[i0:i1]

    energy_db = db(rms(seg)) if seg.size else -120.0

    try:
        low = butter_band(seg, FEATURE_SR, None, LOW_HZ)
        low_db = db(rms(low))
    except Exception:
        low_db = energy_db
    try:
        high = butter_band(seg, FEATURE_SR, HIGH_HZ, None)
        high_db = db(rms(high))
    except Exception:
        high_db = energy_db

    dur = max(t1 - t0, EPS)
    if onset_times.size:
        count = int(np.sum((onset_times >= t0) & (onset_times < t1)))
    else:
        count = 0
    onset_density = count / dur

    width_index = _segment_width(audio, t0, t1)
    harmonic_ratio = _harmonic_ratio(seg)
    spec = _section_spectral(seg, FEATURE_SR)

    return {
        "energyDb": float(energy_db),
        "lowDb": float(low_db),
        "highDb": float(high_db),
        "onsetDensity": float(onset_density),
        "widthIndex": float(width_index),
        "harmonicRatio": float(harmonic_ratio),
        "bandShares": spec["bandShares"],
        "mudRatio": spec["mudRatio"],
        "centroidHz": spec["centroidHz"],
        "tiltDbPerOct": spec["tiltDbPerOct"],
    }


def _section_spectral(seg: np.ndarray, sr: int) -> dict:
    """Cheap per-section tonal fingerprint from a Welch PSD of the section audio.

    The per-section analogue of the whole-track spectral read so tonal can be
    judged OVER TIME: ``bandShares`` maps each spectral band id to its fraction
    of this section's energy, ``mudRatio`` is the 250-500 Hz low-mid share over
    the 500-2000 Hz core-mid share (the exact ratio the whole-track tonal-mud
    score uses), plus the section spectral centroid and tilt. A few extra FFTs on
    the slice the section already holds — no new audio pass. Degrades to neutral
    values on too-short / silent input so it can never crash the structure read.
    """
    out: dict = {"bandShares": {}, "mudRatio": 0.0, "centroidHz": 0.0, "tiltDbPerOct": 0.0}
    if seg.size < 256:
        return out
    n_fft = N_FFT
    win = np.hanning(n_fft)
    if seg.size < n_fft:
        frames = [np.pad(seg.astype(np.float64), (0, n_fft - seg.size))]
    else:
        hop = n_fft // 2
        n = 1 + (seg.size - n_fft) // hop
        frames = [seg[i * hop : i * hop + n_fft].astype(np.float64) for i in range(n)]
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for f in frames:
        if f.size < n_fft:
            f = np.pad(f, (0, n_fft - f.size))
        psd += np.abs(np.fft.rfft(f * win)) ** 2
    psd /= max(len(frames), 1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    total = float(np.sum(psd)) + 1e-12
    shares: dict[str, float] = {}
    energies: dict[str, float] = {}
    for band_id, _label, lo, hi in SPECTRAL_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        e = float(np.sum(psd[mask]))
        energies[band_id] = e
        shares[band_id] = round(e / total, 4)

    mid_e = energies.get("mid", 0.0)
    mud = energies.get("low_mid", 0.0) / mid_e if mid_e > 1e-12 else 0.0
    centroid = float(np.sum(freqs * psd) / (np.sum(psd) + 1e-12))
    # Tilt: linear slope of magnitude (dB) vs log2(freq) over the audible band.
    tilt = 0.0
    tmask = freqs >= 100.0
    if int(np.count_nonzero(tmask)) >= 4:
        x = np.log2(freqs[tmask])
        y = power_db(psd[tmask] + 1e-12)
        tilt = float(np.polyfit(x, y, 1)[0])

    out["bandShares"] = shares
    out["mudRatio"] = round(float(mud), 3)
    out["centroidHz"] = round(centroid, 1)
    out["tiltDbPerOct"] = round(tilt, 2)
    return out


def _segment_width(audio: LoadedAudio, t0: float, t1: float) -> float:
    if audio.channels < 2:
        return 0.0
    sr = audio.sample_rate
    i0 = int(t0 * sr)
    i1 = max(i0 + 1, int(t1 * sr))
    left = audio.samples[0][i0:i1].astype(np.float64)
    right = audio.samples[1][i0:i1].astype(np.float64)
    if left.size == 0:
        return 0.0
    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    return float(rms(side) / (rms(mid) + EPS))


def _harmonic_ratio(seg: np.ndarray) -> float:
    if seg.size < N_FFT:
        return 0.5
    try:
        harm, perc = librosa.effects.hpss(seg)
        h = float(np.sum(harm.astype(np.float64) ** 2))
        p = float(np.sum(perc.astype(np.float64) ** 2))
        return float(h / (h + p + EPS))
    except Exception:
        return 0.5


# --------------------------------------------------------------------------- #
# Labelling heuristics (dance-music prototypes -> calibrated scores)          #
# --------------------------------------------------------------------------- #
def _score_groove(
    loud: float, lo: float, on: float, on_abs: float, e_db: float, recurs: bool
) -> float:
    """Sustained full-energy "groove" body: loud + full low end + busy onsets.

    This is the sustained region that used to be mislabelled a minutes-long
    "drop". A geometric mean of the three (relative) ingredients means a section
    that is quiet, thin in the low end, *or* sparse cannot be a groove -- it is a
    soft "AND" rather than a forgiving weighted sum. The gates then keep it
    honest: a groove must be among the loudest sections, be rhythmically busy in
    absolute terms, and clear an absolute energy floor (so a quiet/ambient track
    does not earn one just for having a loudest section). Recurrence is a small
    bonus (chorus-like repeats reinforce groove identity).
    """
    core = float(np.cbrt(max(loud, 0.0) * max(lo, 0.0) * max(on, 0.0)))
    if loud < GROOVE_LOUD_GATE:  # not actually among the loudest sections
        core *= 0.5
    if on_abs < GROOVE_ONSET_FLOOR:  # not rhythmically busy
        core *= 0.3
    if e_db < GROOVE_ENERGY_FLOOR_DB:  # absolutely quiet -> not a real groove
        core *= 0.4
    if recurs:
        core = min(1.0, core + 0.08)
    return float(np.clip(core, 0.0, 1.0))


def _score_breakdown(loud: float, hr: float, on: float, lo: float) -> float:
    """Pulled-back energy, sparser onsets, more harmonic/tonal, thinner low end."""
    quiet = 1.0 - loud
    sparse = 1.0 - on
    base = 0.35 * quiet + 0.30 * sparse + 0.20 * hr + 0.15 * (1.0 - lo)
    if loud > 0.8:  # too loud to be a breakdown
        base *= 0.4
    return float(np.clip(base, 0.0, 1.0))


def _score_build(ramp: float, cen_ramp: float, on: float, next_is_drop: bool) -> float:
    """Rising energy/brightness/onset density that resolves into a drop."""
    rise = 0.55 * max(0.0, ramp) + 0.25 * max(0.0, cen_ramp) + 0.20 * on
    if not next_is_drop:
        rise *= 0.4
    return float(np.clip(rise, 0.0, 1.0))


def _score_intro(loud: float, lo: float, ramp: float) -> float:
    """Early, quieter, often no full kick yet, gently rising."""
    base = 0.5 * (1.0 - loud) + 0.3 * (1.0 - lo) + 0.2 * max(0.0, ramp)
    return float(np.clip(base, 0.0, 1.0))


def _score_outro(loud: float, loud_prev: float, ramp: float) -> float:
    """Final section, lower energy than the body, decaying."""
    decay = 0.6 * (1.0 - loud) + 0.4 * max(0.0, (loud_prev - loud))
    if ramp < 0:
        decay = min(1.0, decay + 0.1)
    return float(np.clip(decay, 0.0, 1.0))


def _recurring_loud_clusters(clusters: np.ndarray, loud: np.ndarray) -> set[int]:
    out: set[int] = set()
    for c in np.unique(clusters):
        mask = clusters == c
        if int(np.sum(mask)) >= 2 and float(np.mean(loud[mask])) >= 0.6:
            out.add(int(c))
    return out


# --------------------------------------------------------------------------- #
# A/B groove discrimination (self-similarity of stable section features)       #
# --------------------------------------------------------------------------- #
# When a track has MULTIPLE groove sections we test whether they are the SAME
# material (a repeat) or DIFFERENT (an A vs B groove) via self-similarity of
# stable per-section features (mean MFCC timbre + mean chroma harmony). Two
# grooves count as the same material when their blended cosine distance is below
# this threshold. The labelling is deliberately best-effort: it only fires for a
# clean, confident two-cluster split and otherwise degrades to a plain "groove".
GROOVE_SAME_DIST = 0.12


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (float(np.linalg.norm(v)) + EPS)


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity of two L2-normalised vectors, clipped to [0, 2]."""
    return float(np.clip(1.0 - float(np.dot(a, b)), 0.0, 2.0))


def _groove_signature(
    y: np.ndarray, t0: float, t1: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Stable (timbre, harmony) fingerprint for a groove span, or ``None``.

    Mean MFCC (dropping the 0th, energy, coefficient so it is loudness-invariant)
    captures timbre; mean chroma captures harmonic content. Both are L2-
    normalised so they contribute on comparable scales to the blended distance.
    """
    i0 = int(t0 * FEATURE_SR)
    i1 = max(i0 + 1, int(t1 * FEATURE_SR))
    seg = y[i0:i1]
    if seg.size < N_FFT:
        return None
    try:
        mfcc = librosa.feature.mfcc(y=seg, sr=FEATURE_SR, n_mfcc=13, hop_length=HOP)
        mvec = mfcc[1:].mean(axis=1)
    except Exception:
        return None
    try:
        chroma = librosa.feature.chroma_cqt(y=seg, sr=FEATURE_SR, hop_length=HOP)
        cvec = chroma.mean(axis=1)
    except Exception:
        cvec = np.zeros(12, dtype=np.float64)
    return _l2(mvec), _l2(cvec)


def _groove_dist(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]
) -> float:
    """Blend timbre + harmony distance equally into a single 0..2 distance."""
    return 0.5 * _cos_dist(a[0], b[0]) + 0.5 * _cos_dist(a[1], b[1])


def assign_groove_variants(
    sigs: list[tuple[np.ndarray, np.ndarray] | None],
) -> tuple[list[str | None], float]:
    """Map groove signatures to "A"/"B" variants (or ``None`` to keep plain).

    Greedy single-link clustering on the blended (timbre + harmony) distance,
    each cluster represented by its first member. A/B variants are returned ONLY
    for a clean two-cluster split (a repeat of the first reuses "A"); any other
    outcome — fewer than two grooves, a missing signature, a single cluster (all
    the same material), or three-plus distinct grooves — degrades to a plain
    groove (``None`` for every section) so the label is never forced. The second
    value is a calibrated 0..1 confidence (capped, since the split is inferred).

    Shared by both the fast structure pass and the deep story pass.
    """
    n = len(sigs)
    if n < 2 or any(s is None for s in sigs):
        return [None] * n, 0.0
    clean: list[tuple[np.ndarray, np.ndarray]] = [s for s in sigs if s is not None]
    assign: list[int] = []
    reps: list[tuple[np.ndarray, np.ndarray]] = []
    for s in clean:
        placed = False
        for ci, rep in enumerate(reps):
            if _groove_dist(s, rep) < GROOVE_SAME_DIST:
                assign.append(ci)
                placed = True
                break
        if not placed:
            reps.append(s)  # first member is the cluster representative
            assign.append(len(reps) - 1)
    if len(reps) != 2:
        return [None] * n, 0.0
    c0 = [i for i in range(n) if assign[i] == 0]
    c1 = [i for i in range(n) if assign[i] == 1]
    between = min(_groove_dist(clean[i], clean[j]) for i in c0 for j in c1)
    conf = float(np.clip(0.45 + 0.6 * (between - GROOVE_SAME_DIST), 0.4, MAX_CONF))
    # Clusters are created in order of first appearance, so 0 -> "A", 1 -> "B".
    names = {0: "A", 1: "B"}
    variants = [names[assign[i]] for i in range(n)]
    return variants, round(conf, 3)


def _apply_groove_variants(
    sections: list[Section], labels: list[str], y: np.ndarray
) -> tuple[list[str], Assessment | None]:
    """Stamp A/B groove variants onto groove sections; return display labels.

    Mutates the groove :class:`Section` objects (``grooveVariant`` /
    ``grooveConfidence``) and returns the per-section *display* labels ("groove"
    becomes "groove A"/"groove B" where a confident split exists) plus an honest
    summary :class:`Assessment` (or ``None`` when there are fewer than two
    grooves to compare).
    """
    display = list(labels)
    groove_idx = [i for i, lab in enumerate(labels) if lab == "groove"]
    if len(groove_idx) < 2:
        return display, None

    sigs = [_groove_signature(y, sections[i].startSec, sections[i].endSec) for i in groove_idx]
    variants, conf = assign_groove_variants(sigs)
    if all(v is None for v in variants):
        return display, _groove_assessment(len(groove_idx), ab=False, conf=0.0)

    for gi, v in zip(groove_idx, variants, strict=True):
        if v is None:
            continue
        sections[gi].grooveVariant = v
        sections[gi].grooveConfidence = conf
        display[gi] = f"groove {v}"
    return display, _groove_assessment(len(groove_idx), ab=True, conf=conf)


def _groove_assessment(count: int, *, ab: bool, conf: float) -> Assessment:
    if ab:
        return Assessment(
            id="groove_variants",
            label="Groove variation",
            value="groove A vs groove B",
            numeric=float(count),
            unit=None,
            reference="Self-similarity of per-section MFCC (timbre) + chroma (harmony)",
            kind="inferred",
            confidence=round(conf, 3),
            verdict="info",
            detail=(
                f"{count} groove sections; at least two are distinct material, so they "
                f"are labelled groove A vs groove B (self-similarity confidence "
                f"{conf:.0%}). A repeat of the first reuses groove A."
            ),
        )
    return Assessment(
        id="groove_variants",
        label="Groove variation",
        value=f"{count} grooves (one material)",
        numeric=float(count),
        unit=None,
        reference="Self-similarity of per-section MFCC (timbre) + chroma (harmony)",
        kind="inferred",
        confidence=0.5,
        verdict="info",
        detail=(
            f"{count} groove sections read as the same material (a repeat), or the A/B "
            "distinction was not confident, so they are kept as a plain groove rather "
            "than forcing an A/B split."
        ),
    )


def _mean_db_window(rms_db: np.ndarray, times: np.ndarray, t0: float, t1: float) -> float:
    """Mean dB over [t0, t1); ``-120`` when the window holds no frames."""
    if t1 <= t0:
        return -120.0
    mask = (times >= t0) & (times < t1)
    seg = rms_db[mask]
    return float(np.mean(seg)) if seg.size else -120.0


def _detect_transitions(
    segments: list[tuple[float, float, int]],
    labels: list[str],
    rms_db: np.ndarray,
    times: np.ndarray,
    duration: float,
) -> list[Transition]:
    """Discrete transition MOMENTS at section boundaries (drops first-class).

    A drop is the up-energy boundary that *precedes* a groove (the moment the
    sustained body enters). At the start of every groove section that follows a
    non-groove region we measure the energy lift as the larger of the boundary
    step (mean dB just after vs just before) and the section-mean contrast
    (groove onset vs the preceding section) -- so a smooth build that runs the
    level up before the groove still registers the entry as the drop. If the lift
    clears :data:`DROP_STEP_DB` the moment is a ``drop``; a big up-step into a
    *non*-groove louder section is a gentler ``lift``. This replaces the old
    habit of labelling the whole sustained span a "drop".
    """
    out: list[Transition] = []
    for i in range(1, len(segments)):
        t0 = segments[i][0]
        before = _mean_db_window(rms_db, times, max(0.0, t0 - TRANSITION_WIN_SEC), t0)
        after = _mean_db_window(rms_db, times, t0, min(duration, t0 + TRANSITION_WIN_SEC))
        prev_mean = _mean_db_window(rms_db, times, segments[i - 1][0], segments[i - 1][1])
        boundary_step = after - before
        section_step = after - prev_mean

        if labels[i] == "groove" and labels[i - 1] != "groove":
            lift = max(boundary_step, section_step)
            if lift < DROP_STEP_DB:
                continue
            # Confidence: ~0.45 at the gate, rising with a bigger jump, capped.
            norm = float(np.clip((lift - DROP_STEP_DB) / 9.0, 0.0, 1.0))
            conf = round(0.45 + 0.5 * norm, 3)
            out.append(
                Transition(
                    timeSec=round(float(t0), 2),
                    kind="drop",
                    confidence=conf,
                    stepDb=round(float(lift), 2),
                )
            )
        elif labels[i] != "groove" and boundary_step >= LIFT_STEP_DB:
            norm = float(np.clip((boundary_step - LIFT_STEP_DB) / 9.0, 0.0, 1.0))
            conf = round(0.35 + 0.3 * norm, 3)
            out.append(
                Transition(
                    timeSec=round(float(t0), 2),
                    kind="lift",
                    confidence=conf,
                    stepDb=round(float(boundary_step), 2),
                )
            )
    # De-dup near-identical timestamps, keep the strongest.
    out.sort(key=lambda tr: (tr.timeSec, -tr.confidence))
    deduped: list[Transition] = []
    for tr in out:
        if deduped and abs(deduped[-1].timeSec - tr.timeSec) < 0.5:
            continue
        deduped.append(tr)
    return deduped


def _relative_for(track_peak_db: float, energy_db: float) -> float:
    """Single-value relative loudness vs the track's loudest section (0..1)."""
    return float(np.clip(1.0 + (energy_db - track_peak_db) / LOUD_WINDOW_DB, 0.0, 1.0))


def _intra_dynamics(
    rms_db: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    rel_loud: float,
) -> tuple[str, list[float]]:
    """Characterise within-section energy movement.

    Returns a short descriptor and a coarse 0..1-normalised energy contour (a
    handful of points) so the UI can sketch the inner shape. The descriptor
    blends the net trend (second half vs first half) with the internal range and
    the section's relative loudness, so a flat loud body reads "sustained-high"
    while a quiet undulating passage reads "stripped-back" / "dynamic swell".
    """
    mask = (times >= t0) & (times < t1)
    seg = rms_db[mask]
    if seg.size < 4:
        return "sustained-high" if rel_loud >= 0.7 else "steady", []

    k = int(min(8, seg.size))
    edges = np.linspace(0, seg.size, k + 1, dtype=int)
    pts = np.array(
        [float(np.mean(seg[edges[j] : edges[j + 1]])) for j in range(k) if edges[j + 1] > edges[j]]
    )
    lo, hi = float(pts.min()), float(pts.max())
    rng = hi - lo
    shape = (
        [round((p - lo) / rng, 3) for p in pts] if rng > EPS else [0.5 for _ in pts]
    )

    h = pts.size // 2
    trend = float(np.mean(pts[h:]) - np.mean(pts[:h]))
    descriptor = _dynamics_descriptor(trend, rng, rel_loud)
    return descriptor, shape


def _dynamics_descriptor(trend_db: float, range_db: float, rel_loud: float) -> str:
    if range_db >= DYN_SWELL_RANGE_DB and abs(trend_db) < DYN_TREND_DB:
        return "dynamic swell"
    if trend_db >= DYN_TREND_DB:
        return "rising"
    if trend_db <= -DYN_TREND_DB:
        return "falling"
    if rel_loud >= 0.7:
        return "sustained-high"
    if rel_loud <= 0.35:
        return "stripped-back"
    return "steady"


def _subdivide_sections(
    merged: list[dict],
    rms_db: np.ndarray,
    times: np.ndarray,
    bar_times: np.ndarray,
    duration: float,
) -> list[dict]:
    """Split a sustained section at a single clear, sustained internal rise.

    Conservative by design (preserves the anti-over-indexing behaviour): at most
    one split per input section, only when the best internal cut yields a leading
    part that is clearly quieter and a trailing part at least
    :data:`SUBDIVIDE_RISE_DB` louder, with both parts above the minimum section
    length. The cut is snapped to the nearest bar when a grid is available. The
    quieter leading part is relabelled ``build`` when it rises into a groove
    (intro/build -> drop -> groove), otherwise the parent label is kept so two
    energy levels of the same character are still distinguished by their per-
    section dynamics descriptor.
    """
    min_dur = _min_section(duration)
    out: list[dict] = []
    for m in merged:
        t0, t1 = m["t0"], m["t1"]
        cut = _best_internal_cut(rms_db, times, t0, t1, bar_times, min_dur)
        if cut is None:
            out.append(m)
            continue
        # The quiet leading ramp resolving into a groove/section reads as a build.
        lead_label = "build" if m["label"] in ("groove", "section") else m["label"]
        out.append(
            {
                "t0": t0,
                "t1": round(float(cut), 3),
                "label": lead_label,
                "confidence": m["confidence"],
                "cluster": m["cluster"],
            }
        )
        out.append(
            {
                "t0": round(float(cut), 3),
                "t1": t1,
                "label": m["label"],
                "confidence": m["confidence"],
                "cluster": m["cluster"],
            }
        )
    return out


def _best_internal_cut(
    rms_db: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    bar_times: np.ndarray,
    min_dur: float,
) -> float | None:
    """Best bar-snapped cut for a sustained internal rise, or ``None``.

    Scans candidate cut points (every frame) inside the section, scoring the
    sustained energy step ``mean(after) - mean(before)``. Returns the cut with
    the largest qualifying rise that leaves both parts >= ``min_dur``; ``None``
    when no cut clears :data:`SUBDIVIDE_RISE_DB`.
    """
    if (t1 - t0) < 2.0 * min_dur:
        return None
    mask = (times >= t0) & (times < t1)
    seg_times = times[mask]
    seg = rms_db[mask]
    if seg.size < 6:
        return None

    best_step = SUBDIVIDE_RISE_DB
    best_cut: float | None = None
    for j in range(1, seg.size - 1):
        cut = float(seg_times[j])
        if (cut - t0) < min_dur or (t1 - cut) < min_dur:
            continue
        before = float(np.mean(seg[:j]))
        after = float(np.mean(seg[j:]))
        step = after - before
        if step > best_step:
            best_step = step
            best_cut = cut
    if best_cut is None:
        return None
    return _snap_time_to_bar(best_cut, bar_times, t0, t1, min_dur)


def _snap_time_to_bar(
    t: float, bar_times: np.ndarray, t0: float, t1: float, min_dur: float
) -> float:
    """Snap ``t`` to the nearest downbeat within half a bar, keeping both parts
    above ``min_dur``; returns the original ``t`` when no grid / no safe bar."""
    if bar_times.size < 2:
        return t
    bars = np.sort(np.asarray(bar_times, dtype=np.float64))
    bar_len = float(np.median(np.diff(bars)))
    if bar_len <= 0:
        return t
    j = int(np.argmin(np.abs(bars - t)))
    cand = float(bars[j])
    if abs(cand - t) <= 0.5 * bar_len and (cand - t0) >= min_dur and (t1 - cand) >= min_dur:
        return cand
    return t


# --------------------------------------------------------------------------- #
# Small numeric helpers                                                        #
# --------------------------------------------------------------------------- #
def _relative_loudness(values_db: np.ndarray, window_db: float) -> np.ndarray:
    """Loudness relative to the loudest section, mapped to [0, 1] over a dB window.

    ``1.0`` means as loud as the loudest section; ``0.0`` means ``window_db`` or
    more below it. Unlike min-max normalisation this is unaffected by a single
    near-silent intro/outro, so most sections do not get squashed into "loud".
    """
    if values_db.size == 0:
        return values_db
    top = float(np.max(values_db))
    out = 1.0 + (values_db.astype(np.float64) - top) / window_db
    return np.clip(out, 0.0, 1.0)


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo < EPS:
        return np.full_like(x, 0.5, dtype=np.float64)
    return (x.astype(np.float64) - lo) / (hi - lo)


def _ramp(
    values: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    scale: str = "db",
) -> float:
    """Signed rise across a segment in [-1, 1] (second half vs first half)."""
    mask = (times >= t0) & (times < t1)
    seg = values[mask]
    if seg.size < 2:
        return 0.0
    h = seg.size // 2
    first = float(np.mean(seg[:h])) if h else float(seg[0])
    second = float(np.mean(seg[h:]))
    delta = second - first
    if scale == "rel":
        return float(np.clip(delta / (abs(first) + EPS), -1.0, 1.0))
    return float(np.clip(delta / 6.0, -1.0, 1.0))  # ~6 dB rise -> full ramp


def _curve(times: np.ndarray, values: np.ndarray, n: int, round_to: int) -> TimeSeries:
    """Block-mean downsample a (times, values) curve to ~n points."""
    size = min(times.size, values.size)
    times = times[:size]
    values = values[:size]
    if size == 0:
        return TimeSeries(times=[0.0], values=[0.0])
    if size <= n:
        return TimeSeries(
            times=[round(float(t), 3) for t in times],
            values=[round(float(v), round_to) for v in values],
        )
    edges = np.linspace(0, size, n + 1, dtype=int)
    out_t: list[float] = []
    out_v: list[float] = []
    for i in range(n):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        out_t.append(round(float(np.mean(times[a:b])), 3))
        out_v.append(round(float(np.mean(values[a:b])), round_to))
    return TimeSeries(times=out_t, values=out_v)


def _label_runs(labels: list[str]) -> list[tuple[int, int]]:
    """Inclusive ``[start, end]`` index ranges of consecutive equal labels."""
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start, i - 1))
            start = i
    return runs


def _bridge_islands(
    labels: list[str],
    segments: list[tuple[float, float, int]],
    loud: np.ndarray,
    duration: float,
) -> list[str]:
    """Relabel a short island to the specialised label that flanks it on both
    sides at similar loudness, so a sustained region reads as one block.

    This keeps a sustained region (e.g. a calm middle) from being split into
    ``breakdown -> X -> breakdown`` by a brief sliver: the sliver is absorbed so
    it later merges into one block. It also directly enforces the rule that the
    user must never see one ``breakdown`` immediately follow another — once
    these islands are bridged, :func:`_label_runs` collapses the flanks into a
    single section, so a breakdown can never be split by a short sliver and then
    reappear adjacent.

    A neutral ``"section"`` island is absorbed up to a generous cap. A brief
    sliver of *another* specialised label (e.g. a short ``build``/``drop`` moment
    inside an otherwise continuous breakdown) is also absorbed, but only up to a
    tighter cap and only when its loudness matches the flanks — so a genuine,
    sustained, or loud section is never swallowed.
    """
    out = list(labels)
    bridge_max = max(_min_section(duration) * 1.5, 0.05 * duration)
    sliver_max = min(bridge_max, _min_section(duration))
    for i in range(1, len(out) - 1):
        left, right = out[i - 1], out[i + 1]
        # Only bridge when the *same* specialised label flanks both sides.
        if left != right or left == "section":
            continue
        if out[i] == left:
            continue  # already continuous; run-merge will collapse it
        # Neutral islands get the generous cap; other labels a tighter one so a
        # real, sustained drop/build between two breakdowns survives.
        cap = bridge_max if out[i] == "section" else sliver_max
        if (segments[i][1] - segments[i][0]) >= cap:
            continue
        # Loudness gate: protects a quiet breakdown from swallowing a loud drop.
        if abs(float(loud[i]) - float(loud[i - 1])) > 0.3:
            continue
        out[i] = left
    return out


def _form_string(labels: list[str]) -> str:
    collapsed: list[str] = []
    for lab in labels:
        if not collapsed or collapsed[-1] != lab:
            collapsed.append(lab)
    return " -> ".join(collapsed)


# --------------------------------------------------------------------------- #
# Assessments & trivial fallback                                              #
# --------------------------------------------------------------------------- #
def _assess(
    sections: list[Section],
    labels: list[str],
    drops: list[float],
    builds: list[float],
    method: str,
) -> list[Assessment]:
    out: list[Assessment] = []
    n = len(sections)

    out.append(
        Assessment(
            id="section_count",
            label="Detected sections",
            value=f"{n} sections",
            numeric=float(n),
            unit=None,
            reference="Boundaries from Laplacian spectral clustering",
            kind="measured",
            confidence=0.9,
            verdict="info",
            detail=f"Segmentation method: {method} (McFee & Ellis spectral clustering).",
        )
    )

    out.append(
        Assessment(
            id="drops_detected",
            label="Drops detected",
            value=f"{len(drops)}" if drops else "None detected",
            numeric=float(len(drops)),
            unit=None,
            reference="Up-energy transition moments entering a groove",
            kind="inferred",
            confidence=0.6,
            verdict="good" if drops else "info",
            detail=(
                f"Drop transitions at {', '.join(f'{d:.0f}s' for d in drops)} "
                "(each a moment preceding a sustained section, not a long block)."
                if drops
                else "No strong drop-style energy jumps were detected."
            ),
        )
    )

    out.append(
        Assessment(
            id="builds_detected",
            label="Build-ups detected",
            value=f"{len(builds)}" if builds else "None detected",
            numeric=float(len(builds)),
            unit=None,
            reference="Rising energy/brightness before a drop",
            kind="inferred",
            confidence=0.5,
            verdict="info",
            detail=(
                f"Ramps peak near {', '.join(f'{b:.0f}s' for b in builds)}."
                if builds
                else "No clear build-up ramps preceding a drop were detected."
            ),
        )
    )

    form = _form_string(labels)
    out.append(
        Assessment(
            id="arrangement_form",
            label="Arrangement form",
            value=form,
            numeric=None,
            unit=None,
            reference="Sustained sections (intro -> build -> groove); drops are transitions",
            kind="inferred",
            confidence=0.5,
            verdict="info",
            detail=(
                "Inferred running order of sustained sections; "
                "specific labels only where evidence is strong."
            ),
        )
    )

    if sections:
        li = max(range(len(sections)), key=lambda i: sections[i].endSec - sections[i].startSec)
        longest = sections[li]
        longest_label = labels[li] if li < len(labels) else longest.label
        dur = longest.endSec - longest.startSec
        out.append(
            Assessment(
                id="longest_section",
                label="Longest section",
                value=f"{dur:.0f}s ({longest_label})",
                numeric=round(dur, 1),
                unit="s",
                reference=None,
                kind="measured",
                confidence=0.75,
                verdict="info",
                detail=(
                    f"Runs {longest.startSec:.0f}-{longest.endSec:.0f}s; "
                    f"labelled '{longest_label}' at {longest.confidence:.0%} confidence."
                ),
            )
        )

    return out


def _trivial_report(audio: LoadedAudio, duration: float) -> StructureReport:
    """Honest single-section fallback for empty / very short input."""
    mono = audio.mono.astype(np.float64)
    energy_db = round(float(db(rms(mono))), 2) if mono.size else -120.0
    section = Section(
        index=0,
        startSec=0.0,
        endSec=round(max(duration, 0.0), 3),
        label="section",
        confidence=0.3,
        energyDb=energy_db,
        cluster=0,
        features=SectionFeatures(
            lowDb=energy_db,
            highDb=energy_db,
            onsetDensity=0.0,
            widthIndex=_segment_width(audio, 0.0, max(duration, EPS)),
            harmonicRatio=0.5,
        ),
    )
    flat = TimeSeries(times=[0.0], values=[energy_db])
    return StructureReport(
        durationSec=round(duration, 3),
        sections=[section],
        energyCurve=flat,
        noveltyCurve=TimeSeries(times=[0.0], values=[0.0]),
        drops=[],
        builds=[],
        form="section",
        assessments=[
            Assessment(
                id="section_count",
                label="Detected sections",
                value="1 section",
                numeric=1.0,
                unit=None,
                reference=None,
                kind="measured",
                confidence=0.4,
                verdict="info",
                detail="Track too short for reliable structural segmentation.",
            )
        ],
    )
