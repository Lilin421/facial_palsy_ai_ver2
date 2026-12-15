"""Normalized MediaPipe evidence for uncertain clips.

The evidence is deliberately descriptive: feature change from the patient's own
rest baseline, left/right difference magnitude, and motion energy.  It is a
supportive signal for the critic/recheck, not a standalone clinical score.
Landmark features can be affected by glasses, head pose, lighting and landmark
noise; a difference alone does not prove pathology.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: Action -> features worth showing to the critic.
RELEVANT_FEATURES: dict[str, tuple[str, ...]] = {
    "rest": ("brow_height_left", "brow_height_right", "ear_left", "ear_right", "mouth_width", "mouth_area"),
    "raise_eyebrows": ("brow_height_left", "brow_height_right"),
    "gentle_eye_closure": ("ear_left", "ear_right"),
    "forced_eye_closure": ("ear_left", "ear_right"),
    "repeated_blinking": ("ear_left", "ear_right"),
    "gentle_smile": ("mouth_width", "mouth_area", "lip_corner_lift_left", "lip_corner_lift_right", "cheek_width_left", "cheek_width_right"),
    "big_smile": ("mouth_width", "mouth_area", "lip_corner_lift_left", "lip_corner_lift_right", "cheek_width_left", "cheek_width_right"),
    "puff_cheeks": ("cheek_width_left", "cheek_width_right", "mouth_area", "lip_gap"),
    "nose_wrinkle": ("nose_alar_width",),
    "raise_upper_lip": ("upper_lip_height", "lip_gap"),
    "depress_lower_lip": ("lower_lip_height", "lip_gap"),
    "platysma": ("face_height",),
    "lip_pucker": ("mouth_width", "lip_gap", "mouth_area"),
}

#: Paired features used for magnitude of left/right difference.  The feature
#: left/right is landmark-defined and is NOT asserted to equal image-left/right;
#: the critic should use the magnitude, not the sign, unless the mapping is known.
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("brow_height", "brow_height_left", "brow_height_right"),
    ("ear", "ear_left", "ear_right"),
    ("lip_corner_lift", "lip_corner_lift_left", "lip_corner_lift_right"),
    ("cheek_width", "cheek_width_left", "cheek_width_right"),
)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def _frames(features: Sequence[Mapping[str, Any]], start: float, end: float) -> list[Mapping[str, Any]]:
    return [item for item in features if start <= float(item.get("time_sec", 0.0)) <= end]


def _baseline(features: Sequence[Mapping[str, Any]], rest_start: float = 0.0, rest_end: float = 2.5) -> list[Mapping[str, Any]]:
    frames = _frames(features, rest_start, rest_end)
    return frames or list(features[: min(len(features), 10)])


def _feature_evidence(features: Sequence[Mapping[str, Any]], frames: Sequence[Mapping[str, Any]], names: Sequence[str]) -> dict[str, Any]:
    base_frames = _baseline(features)
    if not frames:
        return {}
    out: dict[str, Any] = {}
    for name in names:
        base_values = [float(f["features"].get(name, 0.0)) for f in base_frames if "features" in f]
        clip_values = [float(f["features"].get(name, 0.0)) for f in frames if "features" in f]
        if not base_values or not clip_values:
            continue
        base_mean = _mean(base_values)
        base_std = _std(base_values)
        peak_value = max(clip_values, key=lambda value: abs(value - base_mean))
        delta = peak_value - base_mean
        out[name] = {
            "rest_mean": round(base_mean, 4),
            "clip_peak": round(peak_value, 4),
            "delta": round(delta, 4),
            "z_vs_rest": round(delta / max(base_std, 1e-4), 2),
            "relative_pct": round(100.0 * delta / max(abs(base_mean), 1e-4), 1),
        }
    return out


def _pair_evidence(features: Sequence[Mapping[str, Any]], frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base_frames = _baseline(features)
    if not frames:
        return {}
    out: dict[str, Any] = {}
    for label, left, right in PAIRS:
        def diff(frame: Mapping[str, Any]) -> float:
            values = frame.get("features", {})
            return float(values.get(left, 0.0)) - float(values.get(right, 0.0))

        base = [diff(frame) for frame in base_frames]
        clip = [diff(frame) for frame in frames]
        if not base or not clip:
            continue
        base_abs = _mean([abs(value) for value in base])
        clip_abs = _mean([abs(value) for value in clip])
        out[label] = {
            "rest_abs_diff": round(base_abs, 4),
            "clip_abs_diff": round(clip_abs, 4),
            "delta_abs_diff": round(clip_abs - base_abs, 4),
            "clip_signed_diff": round(_mean(clip), 4),
        }
    return out


def build_mediapipe_evidence(
    features: Sequence[Mapping[str, Any]],
    action: str,
    start_sec: float,
    end_sec: float,
) -> dict[str, Any]:
    """Return normalized, descriptive evidence for one clip."""
    frames = _frames(features, float(start_sec), float(end_sec))
    base_frames = _baseline(features)
    motion_base = [float(f.get("motion", 0.0)) for f in base_frames]
    motion_clip = [float(f.get("motion", 0.0)) for f in frames]
    motion = {
        "rest_mean": round(_mean(motion_base), 4),
        "clip_mean": round(_mean(motion_clip), 4),
        "clip_peak": round(max(motion_clip), 4) if motion_clip else 0.0,
        "relative_pct": round(
            100.0 * (_mean(motion_clip) - _mean(motion_base)) / max(abs(_mean(motion_base)), 1e-4), 1
        ),
    }
    return {
        "action": action,
        "window_sec": [round(float(start_sec), 2), round(float(end_sec), 2)],
        "feature_units": "normalized by face width; not absolute millimetres",
        "feature_left_right_mapping": "landmark-defined; do not assume feature-left = image-left",
        "motion": motion,
        "features": _feature_evidence(features, frames, RELEVANT_FEATURES.get(action, ())),
        "pairs": _pair_evidence(features, frames),
        "caveats": [
            "Supportive only; not a clinical score.",
            "Glasses, head pose, lighting and landmark noise can create apparent asymmetry.",
            "platysma/neck is not measured by 478 face landmarks; motion/face_height is a weak proxy.",
            "Use magnitude of left/right difference; feature side mapping to image side is not verified.",
        ],
    }
