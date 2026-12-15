"""Normalised facial features and motion energy for the agent candidate stage.

The candidate stage only needs *relative* geometry, so every length here is
normalised by the inter-ocular distance (IOD) and every feature is computed
from the plain ``(N, 2)`` landmark array produced by
:func:`fp.agent.mediapipe.extract_landmarks`.  This module is pure geometry:
it never imports MediaPipe, OpenCV or the filesystem, so it can be unit-tested
with tiny synthetic point sets.

Feature families (all ``_ratio`` units unless noted)
----------------------------------------------------
``brow_height_left`` / ``brow_height_right``
    Mean vertical distance from the brow arc to the same-side eye contour,
    divided by IOD. Larger means a higher brow (``raise_eyebrows``).
``ear_left`` / ``ear_right``
    Eye aspect ratio ``(d(p1,p5) + d(p2,p4)) / (2 * d(p0,p3))``. Smaller means
    the eye is closing (``gentle_eye_closure`` / ``forced_eye_closure``).
``mouth_width``
    Mouth-corner distance / IOD. Larger on smiles, smaller on ``lip_pucker``.
``lip_gap``
    Vertical distance between the inner lips / IOD.
``mouth_area``
    Polygon area of the outer lip ring / IOD^2.
``lip_corner_lift_left`` / ``lip_corner_lift_right``
    Upward corner displacement relative to the *same patient's rest baseline*
    (positive = lifted). Baseline relative, so rest is ~0.
``upper_lip_height``
    Subnasale -> upper inner lip / IOD. Smaller when the upper lip is raised.
``lower_lip_height``
    Lower inner lip -> chin / IOD. Larger when the lower lip is depressed.
``cheek_width_left`` / ``cheek_width_right``
    Half-face cheek width from the nose-bridge midline / IOD.
``face_width`` / ``face_height``
    Face-edge and forehead-to-chin spans / IOD (head-pose sanity proxies).
``nose_alar_width``
    Nostril-to-nostril width / IOD (weak ``nose_wrinkle`` proxy).

Side convention
---------------
Keys ending in ``_left`` refer to the **image-left** landmark group (unmirrored
frontal video), which is the patient's anatomical **right** side.  This mirrors
the coordinate tables in ``agent/reference/mediapipe_api.md``; the analysis
stage resolves anatomical sides separately.

Missing data
------------
A frame without a usable face never becomes an all-zero feature row: it is
dropped (see :func:`build_feature_frames`) so the window logic can treat the
gap explicitly.  Individual features that cannot be computed from partial
landmarks are omitted from the dict instead of being fabricated.
"""

from __future__ import annotations

import math

import numpy as np

from .models import FeatureFrame, LandmarkFrame

__all__ = [
    "FEATURE_NAMES",
    "MOTION_FEATURE",
    "SIDE_CONVENTION",
    "MIN_MESH_POINTS",
    "IRIS_MIN_POINTS",
    "MIN_FEATURE_SCALE",
    "MIN_MOTION_SCALE",
    "Z_REFERENCE",
    "interocular_distance",
    "eye_aspect_ratio",
    "brow_height",
    "mouth_width",
    "lip_gap",
    "mouth_area",
    "upper_lip_height",
    "lower_lip_height",
    "cheek_width",
    "face_width",
    "nose_alar_width",
    "face_height",
    "motion_energy",
    "compute_features",
    "low_motion_frames",
    "compute_baseline",
    "compute_feature_scales",
    "build_feature_frames",
]

#: Minimum number of mesh points considered usable (468 = no iris refinement).
MIN_MESH_POINTS = 468

#: Point count at which the iris centres (468/473) are available.
IRIS_MIN_POINTS = 478

#: Degenerate IOD guard; smaller scales are treated as "no usable face".
MIN_SCALE_PX = 1e-6

#: Feature names produced by :func:`compute_features` (union of all families).
FEATURE_NAMES: tuple[str, ...] = (
    "brow_height_left",
    "brow_height_right",
    "ear_left",
    "ear_right",
    "mouth_width",
    "lip_gap",
    "mouth_area",
    "lip_corner_lift_left",
    "lip_corner_lift_right",
    "upper_lip_height",
    "lower_lip_height",
    "cheek_width_left",
    "cheek_width_right",
    "face_width",
    "face_height",
    "nose_alar_width",
)

#: Synthetic per-frame feature that mirrors :attr:`FeatureFrame.motion`.
MOTION_FEATURE = "motion"

#: Human-readable statement of the ``_left`` / ``_right`` key convention.
SIDE_CONVENTION = (
    "feature keys use image sides for an unmirrored frontal video: "
    "'_left' = image-left = patient's anatomical right; "
    "'_right' = image-right = patient's anatomical left"
)

#: Minimum robust z-score denominator for geometry features (in IOD units).
MIN_FEATURE_SCALE = 0.02

#: Minimum robust z-score denominator for motion energy.
MIN_MOTION_SCALE = 0.01

#: A deviation of this many robust standard deviations scores 1.0.
Z_REFERENCE = 2.0

# --------------------------------------------------------------------------
# Canonical 478-point landmark groups (see agent/reference/mediapipe_api.md).
# --------------------------------------------------------------------------
#: Image-left 6-point eye contour (patient's anatomical right eye).
IMAGE_LEFT_EYE: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
#: Image-right 6-point eye contour (patient's anatomical left eye).
IMAGE_RIGHT_EYE: tuple[int, ...] = (263, 387, 385, 362, 380, 373)
#: Image-left upper brow arc.
IMAGE_LEFT_BROW: tuple[int, ...] = (70, 63, 105, 66, 107)
#: Image-right upper brow arc.
IMAGE_RIGHT_BROW: tuple[int, ...] = (336, 296, 334, 293, 300)
IMAGE_LEFT_IRIS = 468
IMAGE_RIGHT_IRIS = 473
MOUTH_CORNER_IMAGE_LEFT = 61
MOUTH_CORNER_IMAGE_RIGHT = 291
UPPER_INNER_LIP = 13
LOWER_INNER_LIP = 14
SUBNASALE = 2
MENTOLABIAL = 17
CHIN = 152
FOREHEAD_TOP = 10
OUTER_LIP_RING: tuple[int, ...] = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409)
CHEEK_IMAGE_LEFT = 127
CHEEK_IMAGE_RIGHT = 356
FACE_EDGE_IMAGE_LEFT = 234
FACE_EDGE_IMAGE_RIGHT = 454
NOSE_BRIDGE = 168
NOSE_ALAR_IMAGE_LEFT = 129
NOSE_ALAR_IMAGE_RIGHT = 358


def _as_points(points: object) -> np.ndarray | None:
    """Coerce *points* to a finite ``(N >= 468, 2)`` float array, else ``None``."""
    if points is None:
        return None
    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or array.shape[1] < 2 or array.shape[0] < MIN_MESH_POINTS:
        return None
    xy = array[:, :2]
    if not np.all(np.isfinite(xy)):
        return None
    return xy


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _mean_y(points: np.ndarray, indices: tuple[int, ...]) -> float:
    return float(np.mean(points[list(indices), 1]))


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def interocular_distance(points: object) -> float | None:
    """Scale reference: iris centres when available, else outer eye corners."""
    array = _as_points(points)
    if array is None:
        return None
    if array.shape[0] >= IRIS_MIN_POINTS:
        iod = _dist(array[IMAGE_LEFT_IRIS], array[IMAGE_RIGHT_IRIS])
        if iod > MIN_SCALE_PX:
            return iod
    iod = _dist(array[33], array[263])
    return iod if iod > MIN_SCALE_PX else None


def eye_aspect_ratio(points: object, eye: tuple[int, ...]) -> float | None:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|) on a 6-point eye contour."""
    array = _as_points(points)
    if array is None:
        return None
    p = array[list(eye)]
    vertical_1 = _dist(p[1], p[5])
    vertical_2 = _dist(p[2], p[4])
    horizontal = _dist(p[0], p[3])
    if horizontal <= MIN_SCALE_PX:
        return None
    return _finite((vertical_1 + vertical_2) / (2.0 * horizontal))


def brow_height(
    points: object,
    brow: tuple[int, ...],
    eye: tuple[int, ...],
) -> float | None:
    """Vertical brow-to-eye distance / IOD (positive = brow above the eye)."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite((_mean_y(array, eye) - _mean_y(array, brow)) / iod)


def mouth_width(points: object) -> float | None:
    """Mouth-corner distance / IOD."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(_dist(array[MOUTH_CORNER_IMAGE_LEFT], array[MOUTH_CORNER_IMAGE_RIGHT]) / iod)


def lip_gap(points: object) -> float | None:
    """Inner-lip vertical gap / IOD."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(abs(float(array[UPPER_INNER_LIP, 1]) - float(array[LOWER_INNER_LIP, 1])) / iod)


def mouth_area(points: object) -> float | None:
    """Approximate outer-lip polygon area, normalised by IOD^2."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    ring = array[list(OUTER_LIP_RING), :2]
    x, y = ring[:, 0], ring[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return _finite(area / (iod * iod))


def upper_lip_height(points: object) -> float | None:
    """Subnasale -> upper inner lip / IOD (smaller when the lip is raised)."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(abs(float(array[SUBNASALE, 1]) - float(array[UPPER_INNER_LIP, 1])) / iod)


def lower_lip_height(points: object) -> float | None:
    """Lower inner lip -> chin / IOD (larger when the lip is depressed)."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(abs(float(array[LOWER_INNER_LIP, 1]) - float(array[CHIN, 1])) / iod)


def cheek_width(points: object, cheek: int) -> float | None:
    """Half-face cheek width from the nose-bridge midline / IOD."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(abs(float(array[cheek, 0]) - float(array[NOSE_BRIDGE, 0])) / iod)


def face_width(points: object) -> float | None:
    """Face-edge span (234-454) / IOD."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(_dist(array[FACE_EDGE_IMAGE_LEFT], array[FACE_EDGE_IMAGE_RIGHT]) / iod)


def nose_alar_width(points: object) -> float | None:
    """Nostril-to-nostril width / IOD (weak nose-wrinkle proxy)."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(_dist(array[NOSE_ALAR_IMAGE_LEFT], array[NOSE_ALAR_IMAGE_RIGHT]) / iod)


def face_height(points: object) -> float | None:
    """Forehead-to-chin span / IOD."""
    array = _as_points(points)
    if array is None:
        return None
    iod = interocular_distance(array)
    if iod is None:
        return None
    return _finite(_dist(array[FOREHEAD_TOP], array[CHIN]) / iod)


def _eye_midline_y(points: np.ndarray) -> float | None:
    """Mean y of the two eye centres (iris when available, else contour)."""
    centres: list[float] = []
    for eye, iris in (
        (IMAGE_LEFT_EYE, IMAGE_LEFT_IRIS),
        (IMAGE_RIGHT_EYE, IMAGE_RIGHT_IRIS),
    ):
        if iris < points.shape[0]:
            centres.append(float(points[iris, 1]))
        else:
            centres.append(_mean_y(points, eye))
    if not centres:
        return None
    return float(np.mean(centres))


def _corner_lift(points: np.ndarray, corner: int, eye_mid_y: float, iod: float) -> float:
    """Raw upward corner displacement vs the eye midline / IOD."""
    return (eye_mid_y - float(points[corner, 1])) / iod


def motion_energy(previous: object, current: object) -> float | None:
    """Mean 2-D landmark displacement between two frames / IOD of *current*."""
    prev = _as_points(previous)
    cur = _as_points(current)
    if prev is None or cur is None or prev.shape != cur.shape:
        return None
    iod = interocular_distance(cur)
    if iod is None:
        return None
    delta = cur[:, :2] - prev[:, :2]
    return _finite(float(np.mean(np.linalg.norm(delta, axis=1))) / iod)


def compute_features(
    points: object,
    baseline: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute the normalised feature dict for one landmark frame.

    Returns an empty dict when the frame has no usable face.  Individual
    features that cannot be computed are omitted rather than zero-filled.
    When *baseline* is given, the lip-corner lifts are rebased so rest is ~0.
    """
    array = _as_points(points)
    if array is None:
        return {}
    iod = interocular_distance(array)
    if iod is None:
        return {}
    eye_mid_y = _eye_midline_y(array)
    baseline = baseline or {}

    def put(name: str, value: float | None) -> None:
        value = _finite(value)
        if value is not None:
            features[name] = value

    features: dict[str, float] = {}
    put("brow_height_left", brow_height(array, IMAGE_LEFT_BROW, IMAGE_LEFT_EYE))
    put("brow_height_right", brow_height(array, IMAGE_RIGHT_BROW, IMAGE_RIGHT_EYE))
    put("ear_left", eye_aspect_ratio(array, IMAGE_LEFT_EYE))
    put("ear_right", eye_aspect_ratio(array, IMAGE_RIGHT_EYE))
    put("mouth_width", mouth_width(array))
    put("lip_gap", lip_gap(array))
    put("mouth_area", mouth_area(array))
    put("upper_lip_height", upper_lip_height(array))
    put("lower_lip_height", lower_lip_height(array))
    put("cheek_width_left", cheek_width(array, CHEEK_IMAGE_LEFT))
    put("cheek_width_right", cheek_width(array, CHEEK_IMAGE_RIGHT))
    put("face_width", face_width(array))
    put("face_height", face_height(array))
    put("nose_alar_width", nose_alar_width(array))

    if eye_mid_y is not None:
        lift_left = _corner_lift(array, MOUTH_CORNER_IMAGE_LEFT, eye_mid_y, iod)
        lift_right = _corner_lift(array, MOUTH_CORNER_IMAGE_RIGHT, eye_mid_y, iod)
        lift_left -= float(baseline.get("lip_corner_lift_left", 0.0))
        lift_right -= float(baseline.get("lip_corner_lift_right", 0.0))
        put("lip_corner_lift_left", lift_left)
        put("lip_corner_lift_right", lift_right)
    return features


def _rebase_corner_lifts(
    features: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    """Subtract the rest baseline from the two baseline-relative corner lifts."""
    rebased = dict(features)
    for key in ("lip_corner_lift_left", "lip_corner_lift_right"):
        if key in rebased and key in baseline:
            rebased[key] = float(rebased[key]) - float(baseline[key])
    return rebased


def _feature_values(
    feature_frames: list[FeatureFrame],
    feature: str,
) -> list[float]:
    values = []
    for frame in feature_frames:
        value = frame.features.get(feature)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=float)))


def low_motion_frames(
    feature_frames: list[FeatureFrame],
    *,
    min_frames: int = 3,
    motion_ratio: float = 0.5,
) -> list[FeatureFrame]:
    """Return the quietest frames, used as the patient's rest baseline.

    Frames at or below ``motion_ratio * median_motion`` are selected.  When
    fewer than *min_frames* qualify (e.g. a very short or very active clip) the
    ``min_frames`` quietest frames are used instead, so callers always get a
    deterministic sample as long as data exists.
    """
    frames = [frame for frame in feature_frames if frame.features]
    if not frames:
        return []
    if len(frames) <= min_frames:
        return list(frames)
    motions = sorted(float(frame.motion) for frame in frames)
    median_motion = float(np.median(np.asarray(motions, dtype=float)))
    threshold = median_motion * motion_ratio + 1e-9
    selected = [frame for frame in frames if float(frame.motion) <= threshold]
    if len(selected) < min_frames:
        selected = sorted(frames, key=lambda frame: float(frame.motion))[:min_frames]
    selected.sort(key=lambda frame: frame.time_sec)
    return selected


def compute_baseline(
    feature_frames: list[FeatureFrame],
    *,
    min_frames: int = 3,
    motion_ratio: float = 0.5,
) -> dict[str, float]:
    """Median feature values over low-motion (rest) frames.

    Returns an empty dict when there are no usable frames.  This is a coarse
    rest baseline; the review stage can edit clips, but the patient's own
    baseline is what the candidate templates normalise against.
    """
    selected = low_motion_frames(
        feature_frames, min_frames=min_frames, motion_ratio=motion_ratio
    )
    if not selected:
        return {}
    baseline: dict[str, float] = {}
    keys: set[str] = set()
    for frame in selected:
        keys.update(frame.features)
    for key in sorted(keys):
        value = _median([float(frame.features[key]) for frame in selected if key in frame.features])
        if value is not None:
            baseline[key] = value
    return baseline


def compute_feature_scales(
    feature_frames: list[FeatureFrame],
    baseline: dict[str, float] | None = None,
    *,
    min_frames: int = 3,
    motion_ratio: float = 0.5,
) -> dict[str, float]:
    """Robust per-feature scale (1.4826 * MAD) from low-motion frames.

    A small absolute floor keeps near-constant rest features from turning sub-
    pixel jitter into huge z-scores.  Features without enough rest samples fall
    back to the floor.
    """
    del baseline  # Kept in the signature for a symmetric caller API.
    selected = low_motion_frames(
        feature_frames, min_frames=min_frames, motion_ratio=motion_ratio
    )
    keys: set[str] = set()
    for frame in feature_frames:
        keys.update(frame.features)
    scales: dict[str, float] = {}
    for key in sorted(keys):
        floor = MIN_MOTION_SCALE if key == MOTION_FEATURE else MIN_FEATURE_SCALE
        values = _feature_values(selected, key)
        if len(values) < 2:
            scales[key] = floor
            continue
        array = np.asarray(values, dtype=float)
        median = float(np.median(array))
        mad = float(np.median(np.abs(array - median)))
        robust = 1.4826 * mad
        scales[key] = float(max(robust, floor))
    return scales


def build_feature_frames(
    landmark_frames: list[LandmarkFrame],
    baseline: dict[str, float] | None = None,
    *,
    fps: float | None = None,
    max_gap_sec: float | None = None,
) -> list[FeatureFrame]:
    """Convert landmark frames into normalised feature frames.

    * frames without a usable face are skipped, never zero-filled;
    * motion energy is measured between consecutive *valid* frames and set to
      0 across a gap longer than *max_gap_sec* (default ``3 / fps`` when *fps*
      is given, else 0.75 s), because a large gap says nothing about speed;
    * the rest baseline is estimated with :func:`compute_baseline` unless one
      is supplied, so lip-corner lifts are baseline-relative.
    """
    if not landmark_frames:
        return []
    gap_limit = max_gap_sec
    if gap_limit is None:
        gap_limit = 3.0 / float(fps) if fps and float(fps) > 0 else 0.75

    entries: list[tuple[float, np.ndarray, float]] = []
    previous_points: np.ndarray | None = None
    previous_time: float | None = None
    for landmark in sorted(landmark_frames, key=lambda frame: frame.time_sec):
        points = _as_points(landmark.points)
        if points is None:
            # A missing face breaks the motion chain: do not interpolate.
            previous_points = None
            previous_time = None
            continue
        motion = 0.0
        if previous_points is not None and previous_time is not None:
            gap = float(landmark.time_sec) - previous_time
            if 0.0 < gap <= gap_limit:
                measured = motion_energy(previous_points, points)
                if measured is not None:
                    motion = measured
        entries.append((float(landmark.time_sec), points, motion))
        previous_points = points
        previous_time = float(landmark.time_sec)

    if not entries:
        return []

    raw_features = [compute_features(points) for _, points, _ in entries]
    preliminary = [
        FeatureFrame(time_sec=time_sec, features=features, motion=motion)
        for (time_sec, _, motion), features in zip(entries, raw_features)
    ]
    if baseline is None:
        baseline = compute_baseline(preliminary)

    frames: list[FeatureFrame] = []
    for preliminary_frame, raw in zip(preliminary, raw_features):
        features = _rebase_corner_lifts(raw, baseline) if baseline else dict(raw)
        frames.append(
            FeatureFrame(
                time_sec=preliminary_frame.time_sec,
                features=features,
                motion=preliminary_frame.motion,
            )
        )
    return frames
