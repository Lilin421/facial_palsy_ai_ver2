"""Per-frame feature extraction for T3 temporal localisation.

The segmenter accepts frames in two forms, both as ``(time_sec, frame)`` pairs:

* ``dict`` — normalised expression cues in ``[0, 1]``, i.e. the interface a
  downstream face-mesh / landmark module is expected to emit (see
  :data:`CUE_NAMES`).  Optional ``motion_energy`` / ``deviation_energy`` /
  ``face_present`` keys override the defaults; when ``motion_energy`` is
  omitted it is derived from the frame-to-frame cue change.
* image-like — a numpy array or nested list (grayscale or BGR/RGB).  No
  landmark model is downloaded here (mediapipe stays optional and belongs to
  the measurement stage); the segmenter falls back to cheap luminance
  statistics: inter-frame motion and deviation from the first frame.

This keeps T3 runnable in a pure-stdlib / offline environment, and lets tests
drive it with synthetic time series.  The module never imports mediapipe; the
only optional dependency is numpy for the image fast path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ._util import clamp01, mean

__all__ = [
    "CUE_NAMES",
    "FrameFeatures",
    "extract_frame_features",
]

#: Canonical expression-cue names (normalised to ``[0, 1]`` inside a frame).
#: The mapping cue -> expression label lives in :mod:`fp.segment.classify`.
CUE_NAMES: tuple[str, ...] = (
    "smile",
    "teeth",
    "mouth_open",
    "mouth_wide",
    "eye_closure",
    "blink",
    "brow_raise",
    "brow_lower",
    "cheek_raise",
    "cheek_puff",
    "nose_wrinkle",
    "upper_lip_raise",
    "lower_lip_depress",
    "neck_tension",
    "lip_pucker",
)

#: Luminance variance (0-255 scale) above which an image frame is assumed to
#: contain a face.  A flat/blank frame has variance ~0.
_FACE_VARIANCE_MIN = 2.0


@dataclass
class FrameFeatures:
    """Cheap per-frame features consumed by the detector/classifier."""

    time_sec: float
    #: Frame-to-frame motion energy (normalised, ``0..1``).
    motion_energy: float = 0.0
    #: Deviation from the first frame / rest appearance (normalised, ``0..1``).
    #: Kept for image frames; cue frames are handled via the cue baseline.
    deviation_energy: float = 0.0
    #: False when the frame is blank / unreadable as a face.
    face_present: bool = True
    #: Normalised expression cues (missing cues default to 0.0).
    cues: dict[str, float] = field(default_factory=dict)
    #: Mean luminance when the frame was image-like, else None.
    brightness: float | None = None


# --------------------------------------------------------------------------- #
# small numeric / image helpers
# --------------------------------------------------------------------------- #
def _optional_numpy() -> Any:
    try:  # pragma: no cover - environment dependent, exercised when installed
        import numpy

        return numpy
    except Exception:  # noqa: BLE001 - numpy is optional here
        return None


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _luma(frame: Any) -> Any:
    """Return a 2-D luminance array for an image-like frame."""
    numpy = _optional_numpy()
    if numpy is not None:
        array = numpy.asarray(frame, dtype=numpy.float64)
        if array.ndim == 3:
            array = array.mean(axis=2)
        elif array.ndim != 2:
            raise ValueError(
                "image frames must be 2-D (grayscale) or 3-D (channels last), "
                f"got shape {array.shape!r}"
            )
        if array.size == 0:
            raise ValueError("image frame is empty")
        return array
    # Pure-python fallback: nested lists only.
    rows = list(frame)  # type: ignore[arg-type]
    if not rows:
        raise ValueError("image frame is empty")
    first = rows[0]
    if isinstance(first, (list, tuple)):
        pixel = first[0] if first else None
        if isinstance(pixel, (list, tuple)):
            return [[_channel_mean(value) for value in row] for row in rows]
        return [[_as_float(value) for value in row] for row in rows]
    return [[_as_float(value) for value in rows]]


def _channel_mean(pixel: Sequence[Any]) -> float:
    values = [_as_float(channel) for channel in pixel]
    return mean(values)


def _mean_abs_diff(left: Any, right: Any) -> float:
    """Mean absolute difference of two luminance arrays (0-255 scale)."""
    numpy = _optional_numpy()
    if numpy is not None:
        if left.shape != right.shape:
            raise ValueError(
                "all image frames must have the same shape, "
                f"got {left.shape!r} and {right.shape!r}"
            )
        return float(numpy.mean(numpy.abs(left - right)))
    left_rows = [list(row) for row in left]  # type: ignore[arg-type]
    right_rows = [list(row) for row in right]  # type: ignore[arg-type]
    if len(left_rows) != len(right_rows):
        raise ValueError("all image frames must have the same shape")
    total = 0.0
    count = 0
    for left_row, right_row in zip(left_rows, right_rows):
        if len(left_row) != len(right_row):
            raise ValueError("all image frames must have the same shape")
        for left_value, right_value in zip(left_row, right_row):
            total += abs(float(left_value) - float(right_value))
            count += 1
    return total / float(count) if count else 0.0


def _variance(values: Any) -> float:
    numpy = _optional_numpy()
    if numpy is not None:
        return float(numpy.var(values))
    rows = [list(row) for row in values]  # type: ignore[arg-type]
    flat = [float(value) for row in rows for value in row]
    if not flat:
        return 0.0
    center = mean(flat)
    return sum((value - center) ** 2 for value in flat) / float(len(flat))


def _mean_value(values: Any) -> float:
    numpy = _optional_numpy()
    if numpy is not None:
        return float(numpy.mean(values))
    rows = [list(row) for row in values]  # type: ignore[arg-type]
    flat = [float(value) for row in rows for value in row]
    return mean(flat)


# --------------------------------------------------------------------------- #
# main extraction
# --------------------------------------------------------------------------- #
def _coerce_frame_pair(item: Any, index: int) -> tuple[float, Any]:
    if not isinstance(item, (tuple, list)) or len(item) < 2:
        raise ValueError(
            "frames must be (time_sec, frame) pairs, "
            f"got item {index}: {type(item).__name__!r}"
        )
    try:
        time_sec = float(item[0])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"frame time at index {index} is not numeric: {item[0]!r}") from exc
    if not math.isfinite(time_sec):
        raise ValueError(f"frame time at index {index} is not finite: {item[0]!r}")
    return time_sec, item[1]


def extract_frame_features(
    frames: Iterable[tuple[float, Any]], fps: float | None = None
) -> list[FrameFeatures]:
    """Convert accepted frame inputs into a time-sorted feature series.

    Duplicate timestamps are collapsed (the last frame wins).  ``fps`` is
    accepted for interface parity but not required: timestamps are used as-is.
    """
    del fps  # timestamps are the source of truth
    if frames is None:
        return []
    raw_features: list[FrameFeatures] = []
    motion_missing: list[bool] = []
    previous_luma: Any = None
    baseline_luma: Any = None

    for index, item in enumerate(frames):
        time_sec, frame = _coerce_frame_pair(item, index)
        if isinstance(frame, dict):
            cues = {
                name: clamp01(_as_float(frame.get(name, 0.0))) for name in CUE_NAMES
            }
            face_present = bool(frame.get("face_present", True))
            if frame.get("motion_energy") is not None:
                motion = clamp01(_as_float(frame.get("motion_energy")))
                missing = False
            else:
                motion = 0.0
                missing = True
            deviation = clamp01(_as_float(frame.get("deviation_energy", 0.0)))
            brightness = (
                _as_float(frame.get("brightness"))
                if frame.get("brightness") is not None
                else None
            )
        else:
            luma = _luma(frame)
            if previous_luma is None:
                motion = 0.0
            else:
                motion = clamp01(_mean_abs_diff(luma, previous_luma) / 255.0)
            if baseline_luma is None:
                baseline_luma = luma
                deviation = 0.0
            else:
                deviation = clamp01(_mean_abs_diff(luma, baseline_luma) / 255.0)
            previous_luma = luma
            face_present = _variance(luma) >= _FACE_VARIANCE_MIN
            cues = {name: 0.0 for name in CUE_NAMES}
            brightness = _mean_value(luma)
            missing = False

        raw_features.append(
            FrameFeatures(
                time_sec=time_sec,
                motion_energy=motion,
                deviation_energy=deviation,
                face_present=face_present,
                cues=cues,
                brightness=brightness,
            )
        )
        motion_missing.append(missing)

    if not raw_features:
        return []

    # Stable sort by time; collapse duplicate timestamps (last one wins).
    order = sorted(range(len(raw_features)), key=lambda i: raw_features[i].time_sec)
    ordered = [raw_features[i] for i in order]
    ordered_missing = [motion_missing[i] for i in order]
    deduped: list[FrameFeatures] = []
    deduped_missing: list[bool] = []
    for feature, missing in zip(ordered, ordered_missing):
        if deduped and abs(feature.time_sec - deduped[-1].time_sec) <= 1e-9:
            deduped[-1] = feature
            deduped_missing[-1] = missing
            continue
        deduped.append(feature)
        deduped_missing.append(missing)

    # Fill implicit motion for cue-only frames from the frame-to-frame cue delta.
    for index in range(1, len(deduped)):
        if not deduped_missing[index]:
            continue
        previous = deduped[index - 1].cues
        current = deduped[index].cues
        if not previous:
            continue
        squared = 0.0
        for name in CUE_NAMES:
            delta = current[name] - previous.get(name, 0.0)
            squared += delta * delta
        deduped[index].motion_energy = clamp01(math.sqrt(squared / len(CUE_NAMES)))

    return deduped
