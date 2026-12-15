"""Audio/visual fusion: feature windows -> :class:`ActionCandidate` list.

Design
------
1. Every visual action template names the features it expects and the sign of
   the expected change (``+1`` increase, ``-1`` decrease).  A frame scores
   ``0..1`` per template from robust z-scores against the patient's own rest
   baseline; a template with several side groups scores as its **best** group,
   which is what makes small/one-sided attempts still candidates
   (severity-adapted, no normal-face template).
2. Contiguous frames where one template passes its own threshold become a
   window.  Small holes up to ``max_gap_sec`` are bridged, windows shorter than
   the action minimum are dropped, and the best-scoring action of the peak
   frame labels the window.
3. ``repeated_blinking`` has no single-frame primary feature; it is detected
   from >=3 complete eye-aspect-ratio dips within 5 s.
4. Audio commands are a **weak prior**, never a hard label:
   * agreement -> label kept, ``source=fusion``, confidence boosted;
   * conflict -> visual label kept, confidence lowered, both recorded in
     ``notes``;
   * audio with no overlapping visual movement -> low-confidence ``audio``
     candidate (this is how ``platysma``, which the face mesh cannot see, can
     still be proposed);
   * a missing action simply produces no candidate.
5. Candidates are non-overlapping and get ``c<NNN>`` ids plus per-action
   ``attempt_index`` values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from .config import AgentConfig
from .features import (
    MIN_FEATURE_SCALE,
    MIN_MOTION_SCALE,
    MOTION_FEATURE,
    Z_REFERENCE,
    compute_baseline,
    compute_feature_scales,
)
from .models import ActionCandidate, AudioCommand, FeatureFrame

__all__ = [
    "ACTION_TEMPLATES",
    "ActionTemplate",
    "CandidateParams",
    "build_candidates",
    "detect_repeated_blinking_windows",
]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class ActionTemplate:
    """Expected visual signature of one action.

    ``groups`` maps a group name (usually ``left`` / ``right`` / ``centre``) to
    ``{feature: direction}``.  A group's score is the mean of its per-feature
    deviations; the template score is the max over groups so a unilateral
    movement still counts.
    """

    action: str
    groups: dict[str, dict[str, int]]
    min_score: float = 0.45
    min_duration_sec: float = 0.4
    specificity: int = 1
    note: str = ""


#: Visual templates, ordered from generic to more specific.  ``platysma`` is
#: deliberately absent: the 478-point face mesh has no neck landmarks, so it is
#: proposed only from an audio command (``source="audio"``).
ACTION_TEMPLATES: tuple[ActionTemplate, ...] = (
    ActionTemplate(
        action="raise_eyebrows",
        groups={
            "left": {"brow_height_left": +1},
            "right": {"brow_height_right": +1},
        },
        min_score=0.5,
        specificity=1,
    ),
    ActionTemplate(
        action="gentle_eye_closure",
        groups={
            "left": {"ear_left": -1},
            "right": {"ear_right": -1},
        },
        min_score=0.45,
        specificity=1,
    ),
    ActionTemplate(
        action="forced_eye_closure",
        groups={
            "left": {"ear_left": -1, "brow_height_left": -1},
            "right": {"ear_right": -1, "brow_height_right": -1},
        },
        min_score=0.5,
        specificity=2,
    ),
    ActionTemplate(
        action="gentle_smile",
        groups={
            "left": {"lip_corner_lift_left": +1, "mouth_width": +1},
            "right": {"lip_corner_lift_right": +1, "mouth_width": +1},
        },
        min_score=0.4,
        specificity=1,
    ),
    ActionTemplate(
        action="big_smile",
        groups={
            "left": {
                "lip_corner_lift_left": +1,
                "mouth_width": +1,
                "lip_gap": +1,
                "mouth_area": +1,
            },
            "right": {
                "lip_corner_lift_right": +1,
                "mouth_width": +1,
                "lip_gap": +1,
                "mouth_area": +1,
            },
        },
        min_score=0.45,
        specificity=2,
    ),
    ActionTemplate(
        action="puff_cheeks",
        groups={
            "left": {"cheek_width_left": +1, "mouth_area": +1},
            "right": {"cheek_width_right": +1, "mouth_area": +1},
        },
        min_score=0.5,
        specificity=2,
    ),
    ActionTemplate(
        action="nose_wrinkle",
        groups={
            "centre": {"nose_alar_width": +1, "upper_lip_height": -1},
        },
        min_score=0.4,
        specificity=2,
    ),
    ActionTemplate(
        action="raise_upper_lip",
        groups={
            "centre": {"upper_lip_height": -1, "lip_gap": +1},
        },
        min_score=0.4,
        specificity=1,
    ),
    ActionTemplate(
        action="depress_lower_lip",
        groups={
            "centre": {"lower_lip_height": +1, "lip_gap": +1},
        },
        min_score=0.45,
        specificity=1,
    ),
    ActionTemplate(
        action="lip_pucker",
        groups={
            "centre": {"mouth_width": -1, "mouth_area": -1, "lip_gap": -1},
        },
        min_score=0.45,
        specificity=2,
    ),
)

_TEMPLATE_BY_ACTION: dict[str, ActionTemplate] = {
    template.action: template for template in ACTION_TEMPLATES
}

#: Actions that have no face-mesh template and can only come from audio.
AUDIO_ONLY_ACTIONS: frozenset[str] = frozenset({"platysma"})

#: Eye-closure candidates replaced by a repeated-blinking detection.
_EYE_CLOSURE_ACTIONS = frozenset(
    {"gentle_eye_closure", "forced_eye_closure", "repeated_blinking"}
)


@dataclass(frozen=True)
class CandidateParams:
    """Tunable thresholds for :func:`build_candidates` (defaults are tuned
    for 10 fps coarse review, not final scoring)."""

    min_duration_sec: float = 0.4
    max_gap_sec: float = 0.5
    window_pad_sec: float = 0.2
    audio_overlap_sec: float = 0.4
    audio_only_min_duration_sec: float = 0.6
    audio_boost: float = 0.2
    audio_conflict_penalty: float = 0.35
    blink_threshold_ratio: float = 0.6
    blink_max_duration_sec: float = 0.6
    blink_min_count: int = 3
    blink_window_sec: float = 5.0


@dataclass
class _FrameEval:
    time_sec: float
    action: str | None
    score: float
    scores: dict[str, float]
    groups: dict[str, dict[str, float | None]]
    features: dict[str, float]


@dataclass
class _Window:
    action: str
    frames: list[_FrameEval]
    first_time: float
    last_time: float


def _augment_frames(feature_frames: Sequence[FeatureFrame]) -> list[FeatureFrame]:
    """Add the ``motion`` synthetic feature so templates can reference it."""
    augmented: list[FeatureFrame] = []
    for frame in feature_frames:
        if not frame.features:
            continue
        features = dict(frame.features)
        features[MOTION_FEATURE] = float(frame.motion)
        augmented.append(
            FeatureFrame(time_sec=float(frame.time_sec), features=features, motion=float(frame.motion))
        )
    return augmented


def _median_frame_interval(frames: Sequence[FeatureFrame], fps: float) -> float:
    if len(frames) >= 2:
        times = sorted(float(frame.time_sec) for frame in frames)
        diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
        if diffs:
            return float(sorted(diffs)[len(diffs) // 2])
    default_fps = float(fps) if fps and float(fps) > 0 else 10.0
    return 1.0 / default_fps


def _feature_floor(feature: str) -> float:
    return MIN_MOTION_SCALE if feature == MOTION_FEATURE else MIN_FEATURE_SCALE


def _group_score(
    group: dict[str, int],
    features: dict[str, float],
    baseline: dict[str, float],
    scales: dict[str, float],
) -> float | None:
    deviations: list[float] = []
    for feature, direction in group.items():
        value = _finite(features.get(feature))
        base = _finite(baseline.get(feature))
        if value is None or base is None:
            continue
        floor = _feature_floor(feature)
        scale = max(float(scales.get(feature, floor)), floor)
        z = float(direction) * (value - base) / scale
        deviations.append(_clamp01(z / Z_REFERENCE))
    if not deviations:
        return None
    return sum(deviations) / len(deviations)


def _score_frame(
    features: dict[str, float],
    baseline: dict[str, float],
    scales: dict[str, float],
) -> _FrameEval:
    """Score every template and pick the best one that passes its threshold."""
    best_action: str | None = None
    best_score = 0.0
    best_specificity = -1
    scores: dict[str, float] = {}
    groups: dict[str, dict[str, float | None]] = {}
    for template in ACTION_TEMPLATES:
        group_scores: dict[str, float | None] = {
            name: _group_score(group, features, baseline, scales)
            for name, group in template.groups.items()
        }
        valid = [value for value in group_scores.values() if value is not None]
        score = max(valid) if valid else 0.0
        scores[template.action] = score
        groups[template.action] = group_scores
        if score + 1e-9 < template.min_score:
            continue
        if score > best_score + 1e-9 or (
            abs(score - best_score) <= 1e-9 and template.specificity > best_specificity
        ):
            best_action = template.action
            best_score = score
            best_specificity = template.specificity
    return _FrameEval(
        time_sec=0.0,  # filled by the caller
        action=best_action,
        score=best_score,
        scores=scores,
        groups=groups,
        features=features,
    )


def _evaluate_frames(
    frames: Sequence[FeatureFrame],
    baseline: dict[str, float],
    scales: dict[str, float],
) -> list[_FrameEval]:
    """Score every template for every frame."""
    evaluations: list[_FrameEval] = []
    for frame in frames:
        scored = _score_frame(frame.features, baseline, scales)
        scored.time_sec = float(frame.time_sec)
        evaluations.append(scored)
    return evaluations


def _smooth_actions(evaluations: list[_FrameEval], radius: int = 1) -> None:
    """Majority-vote action smoothing per frame, in place.

    A single frame whose label differs from both neighbours is almost always
    landmark jitter.  Voting over the +/-*radius* neighbourhood removes those
    blips (and one-frame detection holes) so a continuous attempt is not split
    into several adjacent candidates.  Score/groups are re-read for the
    smoothed action from that frame's own template scores.
    """
    raw_actions = [evaluation.action for evaluation in evaluations]
    smoothed = list(raw_actions)
    for index, current in enumerate(raw_actions):
        neighbourhood = raw_actions[max(0, index - radius) : index + radius + 1]
        counts: dict[str, int] = {}
        for action in neighbourhood:
            if action is not None:
                counts[action] = counts.get(action, 0) + 1
        if not counts:
            continue
        best_action, best_count = max(
            counts.items(), key=lambda item: (item[1], item[0] == current)
        )
        # Require a real majority of the neighbourhood, not a single vote.
        if best_count >= 2:
            smoothed[index] = best_action
    for evaluation, action in zip(evaluations, smoothed):
        if evaluation.action == action:
            continue
        evaluation.action = action
        evaluation.score = evaluation.scores.get(action, 0.0) if action else 0.0


def _group_windows(
    evaluations: Sequence[_FrameEval],
    params: CandidateParams,
) -> list[_Window]:
    """Group consecutive frames carrying the same (smoothed) action."""
    windows: list[_Window] = []
    current: _Window | None = None
    for scored in evaluations:
        if scored.action is None:
            # Keep the open window; a short hole may still be bridged.
            continue
        if (
            current is not None
            and scored.action == current.action
            and (scored.time_sec - current.last_time) <= params.max_gap_sec
        ):
            current.frames.append(scored)
            current.last_time = scored.time_sec
        else:
            current = _Window(
                action=scored.action,
                frames=[scored],
                first_time=scored.time_sec,
                last_time=scored.time_sec,
            )
            windows.append(current)
    return windows


def _window_duration(window: _Window, frame_interval: float) -> float:
    return float(window.last_time + frame_interval - window.first_time)


def _window_required(window: _Window, params: CandidateParams) -> float:
    template = _TEMPLATE_BY_ACTION.get(window.action)
    template_minimum = template.min_duration_sec if template is not None else 0.0
    return max(params.min_duration_sec, template_minimum)


def _merge_adjacent_windows(
    windows: list[_Window],
    params: CandidateParams,
    frame_interval: float,
) -> list[_Window]:
    """Merge neighbouring windows of the same action into one attempt.

    Windows are dropped when shorter than the action minimum, then same-action
    windows separated by at most ``max_gap_sec`` are joined (this recovers a
    continuous expression that a fleeting mislabel briefly split).  Different
    actions are never merged.
    """
    valid = [
        window
        for window in windows
        if _window_duration(window, frame_interval) + 1e-9
        >= _window_required(window, params)
    ]
    merged: list[_Window] = []
    for window in valid:
        if merged and window.action == merged[-1].action:
            gap = float(window.first_time - merged[-1].last_time)
            if gap <= params.max_gap_sec:
                previous = merged[-1]
                previous.frames.extend(window.frames)
                previous.last_time = window.last_time
                continue
        merged.append(window)
    return merged


def _window_candidate(
    window: _Window,
    baseline: dict[str, float],
    params: CandidateParams,
    duration_sec: float,
    frame_interval: float,
) -> ActionCandidate | None:
    """Turn one scored window into an :class:`ActionCandidate`."""
    template = _TEMPLATE_BY_ACTION.get(window.action)
    if template is None:
        return None
    start = float(window.first_time)
    end = float(window.last_time) + frame_interval
    duration = end - start
    required = max(params.min_duration_sec, template.min_duration_sec)
    if duration + 1e-9 < required:
        return None
    start = max(0.0, start - params.window_pad_sec)
    end = end + params.window_pad_sec
    if duration_sec > 0:
        end = min(duration_sec, end)
    if end <= start:
        return None

    peak = max(window.frames, key=lambda item: item.score)
    group_scores = peak.groups.get(window.action, {})
    active_groups = [
        name for name, value in group_scores.items() if value is not None and value >= 0.5
    ]

    template_features: set[str] = set()
    for group in template.groups.values():
        template_features.update(group)
    feature_summary: dict[str, float] = {
        "peak_score": round(float(peak.score), 4),
        "duration_sec": round(float(duration), 4),
        "peak_time_sec": round(float(peak.time_sec), 4),
        "motion_peak": round(float(peak.features.get(MOTION_FEATURE, 0.0)), 6),
    }
    for feature in sorted(template_features):
        value = _finite(peak.features.get(feature))
        if value is None:
            continue
        feature_summary[feature] = round(value, 6)
        base = _finite(baseline.get(feature))
        if base is not None:
            feature_summary[f"delta_{feature}"] = round(value - base, 6)

    # Visual confidence deliberately tops out below 1.0 so audio agreement can
    # still raise it and so review always treats a visual-only call as coarse.
    confidence = (0.30 + 0.55 * float(peak.score)) * (
        0.75 + 0.25 * min(1.0, duration / max(required, 0.4))
    )
    unilateral = len(group_scores) > 1 and len(active_groups) == 1
    if unilateral:
        confidence *= 0.85

    notes: list[str] = ["visual template: " + window.action]
    if template.note:
        notes.append(template.note)
    if unilateral:
        notes.append(
            "one-sided/asymmetric movement only (one side group above threshold); "
            "kept as a severity-adapted attempt"
        )
    if peak.score < template.min_score + 0.15:
        notes.append("low-amplitude movement; candidate kept for review")

    return ActionCandidate(
        candidate_id="",
        action=window.action,
        start_sec=start,
        end_sec=end,
        confidence=_clamp01(confidence),
        audio_confidence=0.0,
        visual_confidence=_clamp01(confidence),
        source="visual",
        feature_summary=feature_summary,
        notes="; ".join(notes),
    )


def detect_repeated_blinking_windows(
    frames: Sequence[FeatureFrame],
    baseline: dict[str, float],
    params: CandidateParams | None = None,
) -> list[tuple[float, float, float, int]]:
    """Detect ``repeated_blinking`` windows from EAR dips.

    Returns ``[(start_sec, end_sec, score, cycles), ...]``.  A blink is a dip
    below ``threshold_ratio * rest_ear`` lasting at most
    ``blink_max_duration_sec``; ``>= blink_min_count`` complete dips inside
    ``blink_window_sec`` make a candidate.
    """
    params = params or CandidateParams()
    ear_series: list[tuple[float, float]] = []
    for frame in frames:
        ears = [
            float(frame.features[key])
            for key in ("ear_left", "ear_right")
            if key in frame.features
        ]
        if ears:
            ear_series.append((float(frame.time_sec), sum(ears) / len(ears)))
    if len(ear_series) < params.blink_min_count + 1:
        return []

    rest_values = [
        float(baseline[key])
        for key in ("ear_left", "ear_right")
        if key in baseline and math.isfinite(float(baseline[key]))
    ]
    rest = sum(rest_values) / len(rest_values) if rest_values else float(
        sorted(value for _, value in ear_series)[len(ear_series) // 2]
    )
    if rest <= 0:
        return []
    threshold = min(rest * params.blink_threshold_ratio, rest - 0.02)

    events: list[tuple[float, float]] = []
    blink_start: float | None = None
    for time_sec, value in ear_series:
        if blink_start is None and value < threshold:
            blink_start = time_sec
        elif blink_start is not None and value >= threshold:
            duration = time_sec - blink_start
            if duration <= params.blink_max_duration_sec:
                events.append((blink_start, time_sec))
            blink_start = None

    if len(events) < params.blink_min_count:
        return []

    windows: list[tuple[float, float, float, int]] = []
    for index, (first_start, _) in enumerate(events):
        group = [
            event
            for event in events[index:]
            if event[0] - first_start <= params.blink_window_sec
        ]
        if len(group) < params.blink_min_count:
            continue
        start = group[0][0]
        end = group[-1][1]
        score = _clamp01(0.5 + 0.1 * len(group))
        windows.append((start, end, score, len(group)))

    # Merge overlapping/adjacent groups so one burst gives one candidate.
    merged: list[tuple[float, float, float, int]] = []
    for window in sorted(windows, key=lambda item: item[0]):
        if merged and window[0] <= merged[-1][1] + params.max_gap_sec:
            previous = merged[-1]
            merged[-1] = (
                previous[0],
                max(previous[1], window[1]),
                max(previous[2], window[2]),
                max(previous[3], window[3]),
            )
        else:
            merged.append(window)
    return merged


def _blinking_candidate(
    start: float,
    end: float,
    score: float,
    cycles: int,
    frames: Sequence[FeatureFrame],
    params: CandidateParams,
    duration_sec: float,
) -> ActionCandidate:
    start = max(0.0, start - params.window_pad_sec)
    end = end + params.window_pad_sec
    if duration_sec > 0:
        end = min(duration_sec, end)
    ear_values = [
        float(frame.features[key])
        for frame in frames
        for key in ("ear_left", "ear_right")
        if key in frame.features
    ]
    feature_summary: dict[str, float] = {
        "peak_score": round(score, 4),
        "duration_sec": round(max(0.0, end - start), 4),
        "blink_cycles": float(cycles),
    }
    if ear_values:
        feature_summary["ear_min"] = round(min(ear_values), 6)
    confidence = _clamp01(0.5 + 0.1 * cycles)
    return ActionCandidate(
        candidate_id="",
        action="repeated_blinking",
        start_sec=start,
        end_sec=end,
        confidence=confidence,
        audio_confidence=0.0,
        visual_confidence=confidence,
        source="visual",
        feature_summary=feature_summary,
        notes=(
            f"repeated blinking: {cycles} complete EAR closure cycles within "
            f"{params.blink_window_sec:g} s"
        ),
    )


def _overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _apply_audio(
    candidates: list[ActionCandidate],
    audio_commands: Sequence[AudioCommand],
    params: CandidateParams,
    duration_sec: float,
) -> list[ActionCandidate]:
    """Fuse audio commands into the visual candidate list (weak prior)."""
    commands = [command for command in audio_commands if command.end_sec > command.start_sec]
    if not commands:
        return candidates

    fused: list[ActionCandidate] = []
    for candidate in candidates:
        best_command: AudioCommand | None = None
        best_overlap = 0.0
        for command in commands:
            overlap = _overlap_seconds(
                candidate.start_sec, candidate.end_sec, command.start_sec, command.end_sec
            )
            if overlap > best_overlap or (
                best_command is None and overlap > 0.0
            ):
                best_command = command
                best_overlap = overlap
        if best_command is None:
            fused.append(candidate)
            continue
        audio_confidence = _clamp01(getattr(best_command, "confidence", 0.0) or 0.0)
        asr_text = str(getattr(best_command, "text", "") or "")
        command_action = getattr(best_command, "action", None)
        if command_action is None:
            note = f"unmapped ASR text over candidate: {asr_text!r}"
            fused.append(replace(candidate, asr_text=asr_text, notes=_append_note(candidate.notes, note)))
            continue
        if command_action == candidate.action:
            boosted = _clamp01(candidate.confidence + params.audio_boost * audio_confidence)
            note = f"audio command agrees ({command_action}): {asr_text!r}"
            audio_candidate = replace(
                candidate,
                source="fusion",
                audio_confidence=audio_confidence,
                confidence=boosted,
                asr_text=asr_text,
                notes=_append_note(candidate.notes, note),
            )
        else:
            lowered = _clamp01(
                candidate.confidence * (1.0 - params.audio_conflict_penalty * audio_confidence)
            )
            note = (
                f"visual label {candidate.action} conflicts with audio command "
                f"{command_action} ({asr_text!r}); kept visual label"
            )
            audio_candidate = replace(
                candidate,
                audio_confidence=audio_confidence,
                confidence=lowered,
                asr_text=asr_text,
                notes=_append_note(candidate.notes, note),
            )
        fused.append(audio_candidate)

    # Audio commands without any overlapping visual candidate become weak
    # audio-only candidates (e.g. platysma, or a silently attempted action).
    for command in commands:
        if not getattr(command, "action", None):
            continue
        overlaps_any = any(
            _overlap_seconds(
                candidate.start_sec, candidate.end_sec, command.start_sec, command.end_sec
            )
            > 0.0
            for candidate in fused
        )
        if overlaps_any:
            continue
        fused.append(_audio_only_candidate(command, params, duration_sec))
    return fused


def _audio_only_candidate(
    command: AudioCommand,
    params: CandidateParams,
    duration_sec: float,
) -> ActionCandidate:
    start = float(command.start_sec)
    end = float(command.end_sec)
    minimum = params.audio_only_min_duration_sec
    if end - start < minimum:
        centre = (start + end) / 2.0
        start = centre - minimum / 2.0
        end = centre + minimum / 2.0
    start = max(0.0, start)
    if duration_sec > 0:
        end = min(duration_sec, end)
    if end <= start:
        end = start + minimum
    audio_confidence = _clamp01(getattr(command, "confidence", 0.0) or 0.0)
    confidence = _clamp01(0.15 + 0.5 * audio_confidence)
    action = str(command.action)
    return ActionCandidate(
        candidate_id="",
        action=action,
        start_sec=start,
        end_sec=end,
        confidence=confidence,
        audio_confidence=audio_confidence,
        visual_confidence=0.0,
        source="audio",
        asr_text=str(getattr(command, "text", "") or ""),
        feature_summary={"peak_score": 0.0, "duration_sec": round(end - start, 4)},
        notes=(
            f"audio-only candidate for {action!r}: no matching visual movement was "
            "detected (weak prior; kept for human review)"
        ),
    )


def _append_note(notes: str, note: str) -> str:
    return f"{notes}; {note}" if notes else note


def _resolve_overlaps(
    candidates: list[ActionCandidate],
    params: CandidateParams,
    duration_sec: float,
) -> list[ActionCandidate]:
    """Enforce the non-overlapping candidate invariant.

    Sequential examination attempts rarely overlap; when they do, the higher
    confidence candidate is kept and the other is trimmed to its remaining
    exclusive span, or dropped when nothing usable remains.
    """
    ordered = sorted(
        candidates,
        key=lambda candidate: (candidate.start_sec, -candidate.confidence, candidate.action),
    )
    kept: list[ActionCandidate] = []
    for candidate in ordered:
        if duration_sec > 0:
            candidate = replace(
                candidate,
                start_sec=max(0.0, min(candidate.start_sec, duration_sec)),
                end_sec=max(0.0, min(candidate.end_sec, duration_sec)),
            )
        if candidate.end_sec <= candidate.start_sec:
            continue
        if not kept:
            kept.append(candidate)
            continue
        previous = kept[-1]
        if candidate.start_sec >= previous.end_sec - 1e-6:
            kept.append(candidate)
            continue
        if candidate.confidence > previous.confidence + 1e-6:
            trimmed_end = candidate.start_sec
            if trimmed_end - previous.start_sec >= params.min_duration_sec:
                kept[-1] = replace(previous, end_sec=trimmed_end)
                kept.append(candidate)
            else:
                kept[-1] = candidate
        else:
            trimmed_start = previous.end_sec
            if candidate.end_sec - trimmed_start >= params.min_duration_sec:
                kept.append(replace(candidate, start_sec=trimmed_start))
    kept.sort(key=lambda candidate: (candidate.start_sec, candidate.end_sec))
    return kept


def _finalize(
    candidates: list[ActionCandidate],
    duration_sec: float,
) -> list[ActionCandidate]:
    """Assign sequential ids and per-action attempt indexes."""
    attempts: dict[str, int] = {}
    finalized: list[ActionCandidate] = []
    for index, candidate in enumerate(candidates):
        attempt = attempts.get(candidate.action, 0)
        attempts[candidate.action] = attempt + 1
        finalized.append(
            replace(
                candidate,
                candidate_id=f"c{index + 1:03d}",
                attempt_index=attempt,
                start_sec=round(float(candidate.start_sec), 3),
                end_sec=round(float(candidate.end_sec), 3),
                confidence=round(_clamp01(candidate.confidence), 4),
                audio_confidence=round(_clamp01(candidate.audio_confidence), 4),
                visual_confidence=round(_clamp01(candidate.visual_confidence), 4),
            )
        )
    return finalized


def _command_first_candidates(
    audio: Sequence[AudioCommand],
    evaluations: Sequence[_FrameEval],
    duration: float,
    params: CandidateParams,
) -> list[ActionCandidate]:
    """Build candidates from doctor commands, refined by visual scores.

    The doctor's command is the primary segmentation cue.  For each command we
    look in a bounded window around it, pick the frames where the expected
    action's visual score is strongest, and fall back to the command interval
    when the visual signal is weak.  This is intentionally conservative: a
    weak visual match still produces an audio-labelled candidate for human
    review instead of silently dropping the command.
    """
    ordered = sorted(evaluations, key=lambda item: item.time_sec)
    candidates: list[ActionCandidate] = []
    for command in sorted(audio, key=lambda item: item.start_sec):
        action = command.action
        if not action or action == "rest":
            continue
        # The action usually follows the instruction; focus on the end of the
        # spoken command rather than the whole utterance.
        search_start = max(0.0, float(command.end_sec) - 1.5)
        search_end = min(duration, float(command.end_sec) + 2.5)
        window = [item for item in ordered if search_start <= item.time_sec <= search_end]
        if not window:
            start = max(0.0, float(command.start_sec))
            end = min(duration, float(command.end_sec) + 1.0)
            visual = 0.0
        else:
            scores = [float(item.scores.get(action, 0.0)) for item in window]
            peak = max(scores) if scores else 0.0
            threshold = max(0.12, 0.5 * peak)
            selected = [
                item for item, score in zip(window, scores) if score >= threshold
            ]
            if selected and peak >= 0.15:
                start = max(search_start, float(selected[0].time_sec) - 0.2)
                end = min(search_end, float(selected[-1].time_sec) + 0.2)
            else:
                start = max(0.0, float(command.start_sec))
                end = min(duration, float(command.end_sec) + 1.0)
            visual = min(1.0, peak)
        if end - start < 0.6:
            end = min(duration, start + 0.6)
        if end <= start:
            continue
        confidence = min(0.95, _clamp01(0.35 + 0.45 * visual + 0.2 * float(command.confidence)))
        candidates.append(
            ActionCandidate(
                candidate_id=f"cmd-{len(candidates) + 1:03d}",
                action=action,
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                confidence=round(confidence, 3),
                audio_confidence=float(command.confidence),
                visual_confidence=round(visual, 3),
                source="fusion" if visual >= 0.15 else "audio",
                asr_text=command.text,
                notes=(
                    f"doctor command -> {action}; "
                    f"{'visual match' if visual >= 0.15 else 'audio-only, visual weak'}"
                ),
            )
        )
    return candidates


def build_candidates(
    feature_frames: Sequence[FeatureFrame],
    audio_commands: Sequence[AudioCommand] | None,
    duration_sec: float,
    config: AgentConfig,
    *,
    params: CandidateParams | None = None,
    command_first: bool = False,
) -> list[ActionCandidate]:
    """Build fused :class:`ActionCandidate` windows.

    Parameters
    ----------
    feature_frames:
        Normalised feature frames from :func:`fp.agent.features.build_feature_frames`.
    audio_commands:
        ASR-derived commands; ``None``/empty means visual-only.
    duration_sec:
        Video duration, used to clamp candidate boundaries.
    config:
        Agent configuration (``fps`` is used as the sampling-rate fallback).
    params:
        Optional threshold overrides (tests / per-patient tuning).

    Returns
    -------
    list[ActionCandidate]
        Non-overlapping, time-ordered candidates with ``c<NNN>`` ids and
        per-action ``attempt_index`` values.  Actions with no visual or audio
        evidence are simply absent.
    """
    params = params or CandidateParams()
    audio = list(audio_commands or [])
    frames = _augment_frames(feature_frames)
    fps = float(getattr(config, "fps", 10.0) or 10.0)
    frame_interval = _median_frame_interval(frames, fps)
    duration = float(duration_sec) if duration_sec and duration_sec > 0 else 0.0
    if duration <= 0 and frames:
        duration = float(frames[-1].time_sec) + frame_interval
    if duration <= 0:
        duration = max((float(command.end_sec) for command in audio), default=0.0)

    visual: list[ActionCandidate] = []
    if frames:
        baseline = compute_baseline(frames)
        scales = compute_feature_scales(frames, baseline)
        evaluations = _evaluate_frames(frames, baseline, scales)
        _smooth_actions(evaluations)
        windows = _merge_adjacent_windows(
            _group_windows(evaluations, params), params, frame_interval
        )
        for window in windows:
            candidate = _window_candidate(
                window, baseline, params, duration, frame_interval
            )
            if candidate is not None:
                visual.append(candidate)

        # Repeated blinking is a rhythm pattern, not a single-frame feature.
        blinking = detect_repeated_blinking_windows(frames, baseline, params)
        if blinking:
            blink_windows = [(start, end) for start, end, _, _ in blinking]
            visual = [
                candidate
                for candidate in visual
                if not (
                    candidate.action in _EYE_CLOSURE_ACTIONS
                    and any(
                        _overlap_seconds(
                            candidate.start_sec,
                            candidate.end_sec,
                            start,
                            end,
                        )
                        > 0.5 * max(candidate.end_sec - candidate.start_sec, 1e-6)
                        for start, end in blink_windows
                    )
                )
            ]
            for start, end, score, cycles in blinking:
                visual.append(
                    _blinking_candidate(
                        start, end, score, cycles, frames, params, duration
                    )
                )

    if command_first and audio:
        command_candidates = _command_first_candidates(audio, evaluations, duration, params)
        if command_candidates:
            commanded_actions = {candidate.action for candidate in command_candidates}
            # Keep only strong visual-only evidence for actions the doctor did
            # not command (e.g. a repeated-blink pattern); otherwise the command
            # list is the review spine.
            extras = [
                candidate
                for candidate in visual
                if candidate.action not in commanded_actions and candidate.confidence >= 0.75
            ]
            resolved = _resolve_overlaps(command_candidates + extras, params, duration)
            return _finalize(resolved, duration)

    fused = _apply_audio(visual, audio, params, duration)
    resolved = _resolve_overlaps(fused, params, duration)
    return _finalize(resolved, duration)
