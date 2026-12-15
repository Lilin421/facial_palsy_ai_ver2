"""Automatic visual segmentation of the 13 facial-nerve exam states (FR-04).

Pipeline (single pass, no model download, MediaPipe stays optional):

1. :func:`fp.segment.features.extract_frame_features` converts frames into
   motion / deviation / expression-cue series;
2. an **activation** signal is derived from cue deviations against a robust
   rest baseline and combined with image motion / deviation;
3. hysteresis + run bridging + minimum durations cut *attempt windows*
   ("有没有尝试" first — tiny movements in severe palsy are still attempts);
4. :mod:`fp.segment.classify` guesses the expression cue-based, falling back
   to the expected exam order (FR-04 requires 13 classes even for silent,
   cue-less video);
5. quiet gaps become ``rest`` segments (confidence = how quiet), candidate
   windows become expression attempts (one segment per attempt);
6. :func:`fp.segment.postprocess.finalize_segments` enforces sorted,
   non-overlapping, valid-label output.

Known limitations (documented for the parent task): a video dominated by
continuous motion, or frames that start mid-expression, can shift the rest
baseline; without cue frames the label order prior is the only classifier;
"speech / preparation" is represented as low-confidence ``rest`` (the 13-class
contract has no speech label), and audio is only used as a confidence prior.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from ..core.labels import EXPRESSION_LABELS
from ..core.models import Segment, VideoMeta
from ._util import clamp, clamp01, mean, moving_average, quantile
from .audio import AudioActivity
from .classify import classify_attempt, count_peaks
from .features import CUE_NAMES, FrameFeatures, extract_frame_features
from .postprocess import finalize_segments

__all__ = [
    "SegmentationConfig",
    "detect_segments",
]


@dataclass
class SegmentationConfig:
    """Tunable heuristic thresholds for the first-pass segmenter."""

    #: Minimum duration of one expression attempt.
    min_attempt_sec: float = 0.5
    #: Minimum duration of a rest segment; shorter gaps are absorbed.
    min_rest_sec: float = 0.4
    #: Threshold = rest baseline + multiplier * quiet-band spread.
    activity_sigma: float = 2.0
    #: Absolute activation floor (keeps tiny movements detectable).
    activity_floor: float = 0.005
    #: Moving-average window applied to the activation signal.
    smoothing_sec: float = 0.12
    #: Hysteresis: exit an active run below this fraction of the enter level.
    hysteresis_ratio: float = 0.45
    #: Merge two active runs separated by a shorter dip (intra-attempt pause).
    bridge_sec: float = 0.25
    #: Minimum cue-classifier score; below it the order prior is used.
    min_attempt_score: float = 0.25
    #: Symmetric boundary padding (off by default: attempts already include
    #: the In/Out transition via the midpoint split).
    padding_sec: float = 0.0
    #: Absorb sub-``min_rest_sec`` holes into a neighbouring segment so the
    #: output covers the observed frame span without tiny gaps.
    cover_small_gaps: bool = True
    #: Expected action order used as the label fallback.
    default_exam_order: tuple[str, ...] = tuple(EXPRESSION_LABELS)


@dataclass
class _Window:
    """One candidate attempt window (inclusive feature indices + seconds)."""

    start_idx: int
    end_idx: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class _Label:
    label: str
    confidence: float
    quality: float


# --------------------------------------------------------------------------- #
# signal helpers
# --------------------------------------------------------------------------- #
def _median_dt(times: list[float]) -> float:
    deltas = [
        times[index + 1] - times[index]
        for index in range(len(times) - 1)
        if times[index + 1] > times[index]
    ]
    if not deltas:
        return 1.0 / 30.0
    return quantile(deltas, 0.5)


def _resolve_pool(
    config: SegmentationConfig, expected_labels: list[str] | tuple[str, ...] | None
) -> list[str]:
    if expected_labels is None:
        pool = [label for label in config.default_exam_order if label in EXPRESSION_LABELS]
        return pool or list(EXPRESSION_LABELS)
    pool: list[str] = []
    for label in expected_labels:
        if label not in EXPRESSION_LABELS:
            raise ValueError(
                f"expected_labels may only contain expression labels, got {label!r}"
            )
        if label not in pool:
            pool.append(label)
    if not pool:
        raise ValueError("expected_labels must contain at least one expression label")
    return pool


def _cue_baseline(feats: list[FrameFeatures]) -> dict[str, float]:
    """Per-cue rest baseline: the 10th percentile over the whole clip."""
    baseline: dict[str, float] = {}
    for cue in CUE_NAMES:
        values = [feature.cues.get(cue, 0.0) for feature in feats]
        baseline[cue] = quantile(values, 0.10) if values else 0.0
    return baseline


def _activation_series(
    feats: list[FrameFeatures], baseline: dict[str, float]
) -> list[float]:
    activation: list[float] = []
    for feature in feats:
        if not feature.face_present:
            activation.append(0.0)
            continue
        best = 0.0
        for cue in CUE_NAMES:
            delta = clamp01(feature.cues.get(cue, 0.0) - baseline.get(cue, 0.0))
            if delta > best:
                best = delta
        activation.append(best)
    return activation


def _thresholds(
    energy: list[float], config: SegmentationConfig
) -> tuple[float, float, float]:
    """Robust enter/exit thresholds from the quiet (lowest-energy) band."""
    if not energy:
        return 0.0, 0.0, 0.0
    ordered = sorted(energy)
    quiet_count = max(2, int(round(0.10 * len(ordered))))
    quiet = ordered[:quiet_count]
    base = quantile(quiet, 0.5)
    spread = max(quiet) - min(quiet)
    enter = base + max(config.activity_sigma * spread, config.activity_floor)
    exit_level = base + max(
        config.hysteresis_ratio * config.activity_sigma * spread,
        0.5 * config.activity_floor,
    )
    return enter, exit_level, base


def _find_runs(energy: list[float], enter: float, exit_level: float) -> list[list[int]]:
    runs: list[list[int]] = []
    start: int | None = None
    for index, value in enumerate(energy):
        if start is None:
            if value >= enter:
                start = index
        elif value < exit_level:
            runs.append([start, index - 1])
            start = None
    if start is not None:
        runs.append([start, len(energy) - 1])
    return runs


def _bridge_runs(
    runs: list[list[int]], times: list[float], bridge_sec: float
) -> list[list[int]]:
    if not runs:
        return []
    merged: list[list[int]] = [list(runs[0])]
    for start, end in runs[1:]:
        if times[start] - times[merged[-1][1]] <= bridge_sec:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def _window_bounds(
    start_idx: int,
    end_idx: int,
    times: list[float],
    cov_start: float,
    cov_end: float,
    padding_sec: float,
) -> tuple[float, float]:
    if start_idx > 0:
        start_sec = (times[start_idx - 1] + times[start_idx]) / 2.0
    else:
        start_sec = cov_start
    if end_idx + 1 < len(times):
        end_sec = (times[end_idx] + times[end_idx + 1]) / 2.0
    else:
        end_sec = cov_end
    start_sec = max(cov_start, start_sec - padding_sec)
    end_sec = min(cov_end, end_sec + padding_sec)
    return start_sec, end_sec


def _mean_in_range(
    times: list[float], values: list[float], start_sec: float, end_sec: float
) -> tuple[float | None, int, int]:
    low = bisect.bisect_left(times, start_sec - 1e-9)
    high = bisect.bisect_right(times, end_sec + 1e-9)
    if high <= low:
        return None, low, high
    return mean(values[low:high]), low, high


def _window_stats(
    feats: list[FrameFeatures],
    times: list[float],
    start_idx: int,
    end_idx: int,
    baseline: dict[str, float],
) -> tuple[dict[str, float], int]:
    window = feats[start_idx : end_idx + 1]
    window_times = times[start_idx : end_idx + 1]
    stats: dict[str, float] = {}
    for cue in CUE_NAMES:
        base = baseline.get(cue, 0.0)
        stats[cue] = max(
            (clamp01(feature.cues.get(cue, 0.0) - base) for feature in window),
            default=0.0,
        )
    blink_values = [feature.cues.get("blink", 0.0) for feature in window]
    blinks = count_peaks(
        blink_values,
        threshold=max(0.5, baseline.get("blink", 0.0) + 0.35),
        times=window_times,
        min_gap_sec=0.12,
    )
    if blinks == 0 and stats.get("eye_closure", 0.0) >= 0.4:
        closure_values = [feature.cues.get("eye_closure", 0.0) for feature in window]
        blinks = count_peaks(
            closure_values,
            threshold=max(0.5, baseline.get("eye_closure", 0.0) + 0.35),
            times=window_times,
            min_gap_sec=0.12,
        )
    return stats, blinks


# --------------------------------------------------------------------------- #
# segment builders
# --------------------------------------------------------------------------- #
def _apply_audio_prior(segment: Segment, audio: AudioActivity) -> None:
    """Use audio activity only as a confidence prior (never as a label)."""
    level = audio.level_in(segment.start_sec, segment.end_sec)
    if level is None:
        return
    segment.source = "fusion"
    if segment.label == "rest":
        # Speech over a "neutral" interval means it may be preparation/talking.
        if level > 0.35:
            segment.confidence = clamp01(segment.confidence * 0.8)
    else:
        # Heavy speech overlapping an expression can hide the command onset.
        if level > 0.75:
            segment.confidence = clamp01(segment.confidence * 0.9)


def _assign_labels(
    windows: list[_Window],
    feats: list[FrameFeatures],
    times: list[float],
    baseline: dict[str, float],
    pool: list[str],
    config: SegmentationConfig,
) -> list[_Label]:
    labels: list[_Label] = []
    used_in_round: set[str] = set()
    for window in windows:
        stats, blink_count = _window_stats(
            feats, times, window.start_idx, window.end_idx, baseline
        )
        cue_label, cue_score = classify_attempt(
            stats, blink_count, window.duration_sec
        )
        if (
            cue_label is not None
            and cue_score >= config.min_attempt_score
            and cue_label in pool
        ):
            label = cue_label
            confidence = clamp01(0.5 + 0.45 * cue_score)
            quality = clamp01(0.4 + 0.6 * cue_score)
        else:
            remaining = [candidate for candidate in pool if candidate not in used_in_round]
            if not remaining:
                used_in_round.clear()
                remaining = list(pool)
            label = remaining[0]
            # Order prior only: deliberately low confidence, per FR-12.
            confidence = 0.30 if cue_label is None else 0.35
            quality = 0.45
        used_in_round.add(label)
        if len(used_in_round) >= len(pool):
            used_in_round.clear()
        labels.append(_Label(label=label, confidence=confidence, quality=quality))
    return labels


def _rest_confidence(
    energy: list[float],
    times: list[float],
    feats: list[FrameFeatures],
    start_sec: float,
    end_sec: float,
    enter_level: float,
) -> float:
    mean_energy, low, high = _mean_in_range(times, energy, start_sec, end_sec)
    if mean_energy is None:
        return 0.6
    quiet = clamp(1.0 - mean_energy / max(enter_level, 1e-6), 0.0, 1.0)
    confidence = clamp(0.5 + 0.45 * quiet, 0.2, 0.95)
    face_ratio = mean(
        [1.0 if feats[index].face_present else 0.0 for index in range(low, high)],
        default=1.0,
    )
    return clamp(confidence * (0.6 + 0.4 * face_ratio), 0.15, 0.95)


def _rest_segments(
    windows: list[_Window],
    feats: list[FrameFeatures],
    energy: list[float],
    times: list[float],
    cov_start: float,
    cov_end: float,
    enter_level: float,
    config: SegmentationConfig,
) -> list[Segment]:
    gaps: list[tuple[float, float]] = []
    cursor = cov_start
    for window in windows:
        if window.start_sec > cursor + 1e-9:
            gaps.append((cursor, window.start_sec))
        cursor = max(cursor, window.end_sec)
    if cov_end > cursor + 1e-9:
        gaps.append((cursor, cov_end))

    segments: list[Segment] = []
    for start_sec, end_sec in gaps:
        if end_sec - start_sec < config.min_rest_sec - 1e-12:
            continue
        confidence = _rest_confidence(
            energy, times, feats, start_sec, end_sec, enter_level
        )
        segments.append(
            Segment(
                segment_id="",
                label="rest",
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=confidence,
                source="visual",
                attempt_index=0,
                quality=confidence,
            )
        )
    return segments


def _absorb_tiny_gaps(
    segments: list[Segment],
    cov_start: float,
    cov_end: float,
    min_rest_sec: float,
) -> list[Segment]:
    if not segments:
        return segments
    ordered = sorted(segments, key=lambda seg: seg.start_sec)
    lead_gap = ordered[0].start_sec - cov_start
    if 1e-9 < lead_gap < min_rest_sec:
        ordered[0].start_sec = cov_start
    for previous, current in zip(ordered, ordered[1:]):
        gap = current.start_sec - previous.end_sec
        if 1e-9 < gap < min_rest_sec:
            previous.end_sec = current.start_sec
    tail_gap = cov_end - ordered[-1].end_sec
    if 1e-9 < tail_gap < min_rest_sec:
        ordered[-1].end_sec = cov_end
    return ordered


# --------------------------------------------------------------------------- #
# public detection entry point
# --------------------------------------------------------------------------- #
def detect_segments(
    meta: VideoMeta,
    frames: list[tuple[float, object]],
    config: SegmentationConfig | None = None,
    audio: AudioActivity | None = None,
    expected_labels: list[str] | tuple[str, ...] | None = None,
) -> list[Segment]:
    """Locate ``rest`` + expression attempts from per-frame features.

    Returns a sorted, non-overlapping ``list[Segment]``; empty input yields an
    empty list.  See the module docstring for the heuristics and limitations.
    """
    if not isinstance(meta, VideoMeta):
        raise TypeError("meta must be a fp.core.models.VideoMeta instance")
    config = config or SegmentationConfig()
    pool = _resolve_pool(config, expected_labels)
    feats = extract_frame_features(frames or [], fps=meta.fps)
    if len(feats) < 2:
        return []

    duration = float(meta.duration_sec) if meta.duration_sec else 0.0
    if duration > 0:
        feats = [feature for feature in feats if feature.time_sec <= duration + 1e-6]
    if len(feats) < 2:
        return []
    times = [feature.time_sec for feature in feats]
    if times[-1] - times[0] <= 1e-9:
        return []

    dt = _median_dt(times)
    cov_start = max(0.0, times[0])
    cov_end = times[-1] + dt / 2.0
    if duration > 0:
        cov_end = min(duration, cov_end)
    if cov_end - cov_start <= 1e-9:
        return []

    baseline = _cue_baseline(feats)
    activation = _activation_series(feats, baseline)
    raw_energy: list[float] = []
    for feature, cue_activation in zip(feats, activation):
        if not feature.face_present:
            raw_energy.append(0.0)
            continue
        raw_energy.append(
            max(feature.motion_energy, feature.deviation_energy, cue_activation)
        )
    smoothing_window = max(1, int(round(config.smoothing_sec / max(dt, 1e-6))))
    energy = moving_average(raw_energy, smoothing_window)
    enter_level, exit_level, _ = _thresholds(energy, config)

    runs = _find_runs(energy, enter_level, exit_level)
    runs = _bridge_runs(runs, times, config.bridge_sec)

    windows: list[_Window] = []
    for start_idx, end_idx in runs:
        start_sec, end_sec = _window_bounds(
            start_idx, end_idx, times, cov_start, cov_end, config.padding_sec
        )
        if end_sec - start_sec < config.min_attempt_sec - 1e-12:
            continue
        windows.append(
            _Window(
                start_idx=start_idx,
                end_idx=end_idx,
                start_sec=start_sec,
                end_sec=end_sec,
            )
        )

    labels = _assign_labels(windows, feats, times, baseline, pool, config)

    segments: list[Segment] = []
    for window, label in zip(windows, labels):
        segment = Segment(
            segment_id="",
            label=label.label,
            start_sec=window.start_sec,
            end_sec=window.end_sec,
            confidence=label.confidence,
            source="visual",
            attempt_index=0,
            quality=label.quality,
        )
        if audio is not None:
            _apply_audio_prior(segment, audio)
        segments.append(segment)

    segments.extend(
        _rest_segments(
            windows,
            feats,
            energy,
            times,
            cov_start,
            cov_end,
            enter_level,
            config,
        )
    )
    if audio is not None:
        for segment in segments:
            if segment.label == "rest":
                _apply_audio_prior(segment, audio)
    if config.cover_small_gaps:
        segments = _absorb_tiny_gaps(
            segments, cov_start, cov_end, config.min_rest_sec
        )
    return finalize_segments(
        segments, duration_sec=duration if duration > 0 else None
    )
