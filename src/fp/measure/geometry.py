"""Pose-robust 2D facial geometry measurements (FR-07).

Design
------
* Everything here is **pure**: the functions take a point set and return
  numbers. They never touch a video, MediaPipe or the filesystem, so they can
  be unit-tested with tiny synthetic point sets (no real face detection).
* Two input shapes are accepted everywhere (see :func:`build_face_landmarks`):

  1. a full MediaPipe FaceMesh array of shape ``(N, 2)`` / ``(N, 3)`` with
     ``N >= 468`` points (the 468/478-point mesh); named points are looked up
     through :data:`FACE_MESH_INDICES`;
  2. a *simplified* mapping ``{name: (x, y)}`` using the same names, which is
     what tests use and what an alternative landmarker can emit.

* Every length is normalised by a facial scale — interpupillary distance when
  both eye centres are available, otherwise inner-canthal distance (FR-07:
  "以瞳距/内眦间距归一化").  Normalised measurements therefore have unit
  ``"ratio"`` and are comparable across resolutions / face sizes.
* A measurement is ``None`` (never fabricated) with ``quality == 0.0`` when a
  required landmark is missing or the normalisation scale is degenerate
  (FR-07: "关键点不可靠时输出 null，不硬编").

Measurement names (all ``ratio`` unless noted)
-----------------------------------------------
``interpupillary_distance_px`` / ``inner_canthal_distance_px`` (``px``),
``normalization_scale`` (``px``) plus, for each of the feature pairs below,
``<feature>_left``, ``<feature>_right`` and ``<feature>_delta`` (left minus
right, ``bilateral``)::

    eyebrow_height            brow above eye centre (vertical)
    palpebral_width           eye fissure outer-to-inner corner
    palpebral_height          eye fissure upper-to-lower lid
    mouth_corner_excursion    mouth corner horizontal distance from midline
    mouth_corner_lift         mouth corner vertical offset from eye midline
    nasolabial_fold           ​2D proxy for nasolabial fold prominence

The nasolabial "depth" cannot be measured from 2D landmarks; it is explicitly a
proxy: the perpendicular distance of a mid-cheek landmark from the
nose-ala -> mouth-corner line.  Relative changes (smile vs. rest) are still
informative, absolute values are not clinically calibrated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.models import Measurement

__all__ = [
    "FACE_MESH_INDICES",
    "MIN_MESH_POINTS",
    "FaceLandmarks",
    "build_face_landmarks",
    "eye_center",
    "interpupillary_distance",
    "inner_canthal_distance",
    "normalization_scale",
    "eyebrow_height",
    "palpebral_fissure",
    "mouth_corner_offset",
    "nasolabial_fold_depth",
    "face_measurements",
    "measurement_map",
]

#: Name -> index into the standard 468/478-point MediaPipe FaceMesh.
#:
#: "left"/"right" follow the image as produced by MediaPipe's front-facing
#: convention used by this project: ``left`` = viewer's left side of the frame.
#: Indices 468/473 are iris centres and only exist when ``refine_landmarks`` /
#: the 478-point model is used; they fall back to eye-corner centres otherwise.
FACE_MESH_INDICES: dict[str, int] = {
    "eye_left_outer": 33,
    "eye_left_inner": 133,
    "eye_left_upper": 159,
    "eye_left_lower": 145,
    "iris_left_center": 468,
    "eye_right_inner": 362,
    "eye_right_outer": 263,
    "eye_right_upper": 386,
    "eye_right_lower": 374,
    "iris_right_center": 473,
    "brow_left": 105,
    "brow_left_inner": 107,
    "brow_right": 334,
    "brow_right_inner": 336,
    "mouth_left_corner": 61,
    "mouth_right_corner": 291,
    "mouth_upper": 13,
    "mouth_lower": 14,
    "nose_tip": 1,
    "nose_left_ala": 129,
    "nose_right_ala": 358,
    "cheek_left": 117,
    "cheek_right": 346,
    "chin": 152,
}

#: Minimum number of mesh points accepted as a full FaceMesh (468 without
#: refined iris landmarks, 478 with them).
MIN_MESH_POINTS = 468

#: Normalisation scales smaller than this (pixels) are considered degenerate.
MIN_SCALE = 1e-6

#: The six feature pairs reported by :func:`face_measurements`.
FEATURE_PAIRS: tuple[str, ...] = (
    "eyebrow_height",
    "palpebral_width",
    "palpebral_height",
    "mouth_corner_excursion",
    "mouth_corner_lift",
    "nasolabial_fold",
)


@dataclass(frozen=True)
class FaceLandmarks:
    """A named subset of face landmarks in pixel space.

    ``points`` maps names from :data:`FACE_MESH_INDICES` to ``(x, y)`` arrays.
    ``raw`` keeps the original ``(N, 2+)`` mesh when the input was a full mesh
    (used by the overlay renderer); it is ``None`` for simplified point sets.
    """

    points: dict[str, np.ndarray]
    source: str = "named"  # "mesh" | "named"
    raw: np.ndarray | None = None

    def get(self, name: str) -> np.ndarray | None:
        """Return the 2D point for *name* or ``None`` when it is unavailable."""
        point = self.points.get(name)
        if point is None:
            return None
        return np.asarray(point[:2], dtype=float)

    def has(self, *names: str) -> bool:
        return all(name in self.points for name in names)


def _as_point(value: Any) -> np.ndarray | None:
    """Coerce *value* to a finite float ``(2,)`` point, else ``None``."""
    try:
        point = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if point.size < 2 or not np.all(np.isfinite(point[:2])):
        return None
    return point[:2].copy()


def build_face_landmarks(source: Any) -> FaceLandmarks | None:
    """Build :class:`FaceLandmarks` from a mesh array or a named mapping.

    Parameters
    ----------
    source:
        * ``None`` -> ``None``;
        * a :class:`FaceLandmarks` -> returned unchanged;
        * a :class:`Mapping` of ``name -> (x, y[, z])`` (simplified point set);
        * an array-like ``(N, 2+)`` with ``N >= 468`` (MediaPipe FaceMesh).

    Raises
    ------
    ValueError
        For an unrecognisable array shape, a mesh with too few points, or an
        empty / all-invalid mapping.
    """
    if source is None:
        return None
    if isinstance(source, FaceLandmarks):
        return source
    if isinstance(source, Mapping):
        points: dict[str, np.ndarray] = {}
        for name, value in source.items():
            point = _as_point(value)
            if point is not None:
                points[str(name)] = point
        if not points:
            raise ValueError("simplified landmark mapping contains no valid points")
        return FaceLandmarks(points=points, source="named")

    array = np.asarray(source, dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(
            f"expected a (N, 2) or (N, 3) landmark array, got shape {array.shape}"
        )
    if array.shape[0] < MIN_MESH_POINTS:
        raise ValueError(
            f"expected at least {MIN_MESH_POINTS} mesh points, got {array.shape[0]}"
        )
    points = {}
    for name, index in FACE_MESH_INDICES.items():
        if index >= array.shape[0]:
            continue
        point = _as_point(array[index])
        if point is not None:
            points[name] = point
    if not points:
        raise ValueError("mesh has no finite landmark points")
    return FaceLandmarks(points=points, source="mesh", raw=array[:, :2].copy())


def _as_face(source: Any) -> FaceLandmarks:
    face = build_face_landmarks(source)
    if face is None:
        raise ValueError("face landmarks are required for this measurement")
    return face


def _distance(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    value = float(np.hypot(*(a[:2] - b[:2])))
    return value if np.isfinite(value) else None


def _point_line_distance(
    point: np.ndarray, line_a: np.ndarray, line_b: np.ndarray
) -> float | None:
    ab = line_b - line_a
    length = float(np.hypot(ab[0], ab[1]))
    if not np.isfinite(length) or length < MIN_SCALE:
        return None
    ap = point - line_a
    return float(abs(ab[0] * ap[1] - ab[1] * ap[0]) / length)


def _valid_scale(scale: float | None) -> bool:
    return scale is not None and np.isfinite(scale) and float(scale) > MIN_SCALE


def _norm(value: float | None, scale: float | None) -> float | None:
    if value is None or not _valid_scale(scale):
        return None
    normalised = float(value) / float(scale)  # type: ignore[arg-type]
    return normalised if np.isfinite(normalised) else None


def eye_center(face: Any, side: str) -> np.ndarray | None:
    """Eye centre: iris centre when present, else mean of the four lid corners."""
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    face = _as_face(face)
    iris = face.get(f"iris_{side}_center")
    if iris is not None:
        return iris
    corners = [
        face.get(f"eye_{side}_outer"),
        face.get(f"eye_{side}_inner"),
        face.get(f"eye_{side}_upper"),
        face.get(f"eye_{side}_lower"),
    ]
    valid = [corner for corner in corners if corner is not None]
    # A single corner is not an eye centre; require at least two lid corners so
    # a partially tracked eye does not silently masquerade as a pupil distance.
    if len(valid) < 2:
        return None
    return np.mean(np.vstack(valid), axis=0)


def interpupillary_distance(face: Any) -> float | None:
    """Distance between the two eye centres, in input units (pixels)."""
    face = _as_face(face)
    return _distance(eye_center(face, "left"), eye_center(face, "right"))


def inner_canthal_distance(face: Any) -> float | None:
    """Distance between the two inner eye corners, in input units (pixels)."""
    face = _as_face(face)
    return _distance(face.get("eye_left_inner"), face.get("eye_right_inner"))


def normalization_scale(
    face: Any, method: str = "auto"
) -> tuple[float | None, str]:
    """Return ``(scale_px, basis)`` used to normalise lengths.

    ``method`` is ``"auto"`` (pupil distance, else inner-canthal distance),
    ``"interpupillary"`` or ``"inner_canthal"``.  When nothing usable is
    available the result is ``(None, "none")``.
    """
    face = _as_face(face)
    method = method.lower()
    if method not in {"auto", "interpupillary", "inner_canthal"}:
        raise ValueError(
            "method must be 'auto', 'interpupillary' or 'inner_canthal', "
            f"got {method!r}"
        )

    ipd = interpupillary_distance(face)
    if method in {"auto", "interpupillary"} and _valid_scale(ipd):
        return float(ipd), "interpupillary"  # type: ignore[arg-type]

    icd = inner_canthal_distance(face)
    if method in {"auto", "inner_canthal"} and _valid_scale(icd):
        return float(icd), "inner_canthal"  # type: ignore[arg-type]
    return None, "none"


def _vertical_reference(face: FaceLandmarks) -> float | None:
    """Reference y for "lift": mean eye-centre y, else nose tip y."""
    eyes = [eye_center(face, "left"), eye_center(face, "right")]
    valid = [eye for eye in eyes if eye is not None]
    if valid:
        return float(np.mean([eye[1] for eye in valid]))
    nose = face.get("nose_tip")
    if nose is not None:
        return float(nose[1])
    return None


def _midline_x(face: FaceLandmarks) -> float | None:
    """Reference x for the face midline: nose tip x, else mean eye-centre x."""
    nose = face.get("nose_tip")
    if nose is not None:
        return float(nose[0])
    eyes = [eye_center(face, "left"), eye_center(face, "right")]
    valid = [eye for eye in eyes if eye is not None]
    if valid:
        return float(np.mean([eye[0] for eye in valid]))
    return None


def eyebrow_height(face: Any, side: str, scale: float) -> float | None:
    """Vertical brow height above the eye centre, normalised by *scale*."""
    face = _as_face(face)
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not _valid_scale(scale):
        return None
    eye = eye_center(face, side)
    brow = face.get(f"brow_{side}")
    if eye is None or brow is None:
        return None
    return _norm(float(eye[1] - brow[1]), scale)


def palpebral_fissure(
    face: Any, side: str, scale: float
) -> tuple[float | None, float | None]:
    """Return ``(width, height)`` of one eye fissure, normalised by *scale*."""
    face = _as_face(face)
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    outer = face.get(f"eye_{side}_outer")
    inner = face.get(f"eye_{side}_inner")
    upper = face.get(f"eye_{side}_upper")
    lower = face.get(f"eye_{side}_lower")
    width = _norm(_distance(outer, inner), scale)
    height = _norm(_distance(upper, lower), scale)
    return width, height


def mouth_corner_offset(
    face: Any, side: str, scale: float
) -> tuple[float | None, float | None]:
    """Return ``(horizontal_excursion, vertical_lift)`` of a mouth corner.

    Horizontal excursion is the distance of the corner from the face midline
    (positive = corner is lateral); all values are normalised by *scale*.
    """
    face = _as_face(face)
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not _valid_scale(scale):
        return None, None
    corner = face.get(f"mouth_{side}_corner")
    midline_x = _midline_x(face)
    reference_y = _vertical_reference(face)
    if corner is None or midline_x is None or reference_y is None:
        return None, None
    if side == "left":
        horizontal = (midline_x - float(corner[0])) / float(scale)
    else:
        horizontal = (float(corner[0]) - midline_x) / float(scale)
    lift = (reference_y - float(corner[1])) / float(scale)
    return (
        float(horizontal) if np.isfinite(horizontal) else None,
        float(lift) if np.isfinite(lift) else None,
    )


def nasolabial_fold_depth(face: Any, side: str, scale: float) -> float | None:
    """2D proxy for nasolabial fold prominence (perpendicular cheek offset).

    Computed as the perpendicular distance of a mid-cheek landmark from the
    nose-ala -> mouth-corner line, normalised by *scale*.  Absolute values are
    not clinically calibrated; use relative changes (e.g. smile vs. rest).
    """
    face = _as_face(face)
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not _valid_scale(scale):
        return None
    ala = face.get(f"nose_{side}_ala")
    corner = face.get(f"mouth_{side}_corner")
    cheek = face.get(f"cheek_{side}")
    if ala is None or corner is None or cheek is None:
        return None
    distance = _point_line_distance(cheek, ala, corner)
    return _norm(distance, scale)


def face_measurements(
    source: Any,
    *,
    quality: float = 1.0,
    method: str = "auto",
) -> list[Measurement]:
    """Compute the full FR-07 measurement table for one frame.

    *source* follows :func:`build_face_landmarks`.  ``quality`` is the caller's
    frame-level landmark confidence (e.g. detector confidence) and scales every
    reported measurement; measurements that cannot be computed get
    ``value=None`` and ``quality=0.0``.
    """
    face = _as_face(source)
    base_quality = min(1.0, max(0.0, float(quality)))
    scale, scale_basis = normalization_scale(face, method=method)

    measurements: list[Measurement] = []

    def add(
        name: str,
        value: float | None,
        *,
        side: str = "bilateral",
        unit: str = "ratio",
    ) -> None:
        if value is None:
            measurements.append(
                Measurement(name=name, value=None, unit=unit, side=side, quality=0.0)
            )
        else:
            measurements.append(
                Measurement(
                    name=name,
                    value=float(value),
                    unit=unit,
                    side=side,
                    quality=base_quality,
                )
            )

    add("interpupillary_distance_px", interpupillary_distance(face), unit="px")
    add("inner_canthal_distance_px", inner_canthal_distance(face), unit="px")
    add("normalization_scale", scale, unit="px")
    add(
        "normalization_basis",
        None if scale is None else (1.0 if scale_basis == "interpupillary" else 0.0),
        unit="flag",
    )

    def add_pair(
        feature: str,
        left: float | None,
        right: float | None,
    ) -> None:
        add(f"{feature}_left", left, side="left")
        add(f"{feature}_right", right, side="right")
        if left is None or right is None:
            add(f"{feature}_delta", None)
        else:
            add(f"{feature}_delta", float(left) - float(right))

    add_pair(
        "eyebrow_height",
        eyebrow_height(face, "left", scale),
        eyebrow_height(face, "right", scale),
    )

    left_width, left_height = palpebral_fissure(face, "left", scale)
    right_width, right_height = palpebral_fissure(face, "right", scale)
    add_pair("palpebral_width", left_width, right_width)
    add_pair("palpebral_height", left_height, right_height)

    left_excursion, left_lift = mouth_corner_offset(face, "left", scale)
    right_excursion, right_lift = mouth_corner_offset(face, "right", scale)
    add_pair("mouth_corner_excursion", left_excursion, right_excursion)
    add_pair("mouth_corner_lift", left_lift, right_lift)

    add_pair(
        "nasolabial_fold",
        nasolabial_fold_depth(face, "left", scale),
        nasolabial_fold_depth(face, "right", scale),
    )

    # Keep the normalisation basis traceable without changing the contract
    # fields; 1.0 = interpupillary distance, 0.0 = inner-canthal distance.
    if scale_basis != "none":
        measurements.append(
            Measurement(
                name=f"normalization_basis_{scale_basis}",
                value=1.0,
                unit="flag",
                side="bilateral",
                quality=base_quality if scale is not None else 0.0,
            )
        )
    return measurements


def measurement_map(measurements: list[Measurement]) -> dict[str, float | None]:
    """Convenience helper: ``{name: value}`` for a measurement list."""
    return {measurement.name: measurement.value for measurement in measurements}
