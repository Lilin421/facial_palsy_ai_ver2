"""Landmark / measurement overlay rendering for evidence images (FR-08).

The overlay is what the clinician sees next to a score: the keyframe with the
landmarks and the measured features drawn on top, plus a compact panel showing
the frame's quality and the most asymmetry-relevant normalised deltas.

Only OpenCV drawing primitives are used and all annotation text is ASCII
(``cv2.putText`` cannot render CJK), so the output is deterministic and easy to
inspect.  Rendering never fails the pipeline: on unusable landmarks the frame
is returned with a "NO FACE DETECTED" banner instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core.models import Measurement
from .geometry import FaceLandmarks, build_face_landmarks

__all__ = ["draw_overlay", "measurement_summary_lines", "SUMMARY_MEASUREMENTS"]

#: Deltas worth showing in the overlay panel (most diagnostic for asymmetry).
SUMMARY_MEASUREMENTS: tuple[str, ...] = (
    "eyebrow_height_delta",
    "palpebral_height_delta",
    "mouth_corner_lift_delta",
    "mouth_corner_excursion_delta",
    "nasolabial_fold_delta",
)

_PANEL_ALPHA = 0.55
_FONT = None  # resolved lazily to avoid importing cv2.graphical constants early


def _font():
    global _FONT
    if _FONT is None:
        import cv2

        _FONT = cv2.FONT_HERSHEY_SIMPLEX
    return _FONT


def _draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.42,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    import cv2

    cv2.putText(
        image,
        text,
        origin,
        _font(),
        scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def _point_tuple(point: np.ndarray | None) -> tuple[int, int] | None:
    if point is None:
        return None
    x, y = float(point[0]), float(point[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return int(round(x)), int(round(y))


def _line(image: np.ndarray, first: Any, second: Any, color, thickness: int = 1) -> None:
    import cv2

    a, b = _point_tuple(first), _point_tuple(second)
    if a is None or b is None:
        return
    cv2.line(image, a, b, color, thickness, lineType=cv2.LINE_AA)


def _circle(image: np.ndarray, point: Any, radius: int, color) -> None:
    import cv2

    centre = _point_tuple(point)
    if centre is None:
        return
    cv2.circle(image, centre, radius, color, -1, lineType=cv2.LINE_AA)


def measurement_summary_lines(
    measurements: Sequence[Measurement] | None,
    max_lines: int = 5,
) -> list[str]:
    """Return short ``name=value`` lines for the overlay panel."""
    if not measurements:
        return []
    by_name = {measurement.name: measurement.value for measurement in measurements}
    lines: list[str] = []
    for name in SUMMARY_MEASUREMENTS:
        if name not in by_name:
            continue
        value = by_name[name]
        lines.append(f"{name}={value:+.3f}" if value is not None else f"{name}=n/a")
        if len(lines) >= max_lines:
            break
    return lines


def draw_overlay(
    frame_bgr: np.ndarray,
    landmarks: Any = None,
    measurements: Sequence[Measurement] | None = None,
    *,
    title: str = "",
    subtitle: str = "",
) -> np.ndarray:
    """Render the evidence overlay for one keyframe.

    Parameters
    ----------
    frame_bgr:
        Original BGR frame (must be a valid ``H x W x 3`` uint8 image).
    landmarks:
        Full mesh array / named mapping / :class:`FaceLandmarks`, or ``None``.
    measurements:
        Measurements to summarise in the panel.
    title / subtitle:
        Short ASCII annotation lines (segment id, label, phase, quality, ...).
    """
    image = np.asarray(frame_bgr)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    image = image.copy()

    face: FaceLandmarks | None = None
    if landmarks is not None:
        try:
            face = build_face_landmarks(landmarks)
        except (ValueError, TypeError):
            face = None

    if face is not None:
        _draw_landmarks(image, face)
        _draw_measurement_features(image, face)
    else:
        _draw_no_face_banner(image)

    panel_lines = [line for line in (title, subtitle) if line]
    panel_lines.extend(measurement_summary_lines(measurements))
    if panel_lines:
        _draw_panel(image, panel_lines)
    return image


def _draw_landmarks(image: np.ndarray, face: FaceLandmarks) -> None:
    # Full mesh: tiny green pixels so the clinician sees tracking is sane.
    if face.raw is not None:
        height, width = image.shape[:2]
        for raw_point in face.raw[:478]:
            if not np.all(np.isfinite(raw_point)):
                continue
            x, y = int(round(float(raw_point[0]))), int(round(float(raw_point[1])))
            if 0 <= x < width and 0 <= y < height:
                image[y, x] = (0, 255, 0)
    # Named landmarks used by the measurements: highlighted magenta dots.
    for point in face.points.values():
        _circle(image, point, 2, (255, 0, 255))


def _draw_measurement_features(image: np.ndarray, face: FaceLandmarks) -> None:
    eye_colour = (255, 200, 0)  # cyan-ish BGR
    brow_colour = (0, 165, 255)  # orange
    mouth_colour = (0, 0, 255)  # red
    fold_colour = (255, 0, 0)  # blue

    for side in ("left", "right"):
        outer = face.get(f"eye_{side}_outer")
        inner = face.get(f"eye_{side}_inner")
        upper = face.get(f"eye_{side}_upper")
        lower = face.get(f"eye_{side}_lower")
        brow = face.get(f"brow_{side}")
        corner = face.get(f"mouth_{side}_corner")
        ala = face.get(f"nose_{side}_ala")
        cheek = face.get(f"cheek_{side}")

        _line(image, outer, inner, eye_colour, 1)
        _line(image, upper, lower, eye_colour, 1)
        # Brow height: vertical drop from the brow landmark to the eye centre.
        _line(image, brow, _eye_centre(face, side), brow_colour, 1)
        # Nasolabial proxy: cheek offset from the ala -> mouth-corner line.
        _line(image, ala, corner, mouth_colour, 1)
        _line(image, ala, cheek, fold_colour, 1)

    _line(
        image,
        face.get("mouth_left_corner"),
        face.get("mouth_right_corner"),
        mouth_colour,
        1,
    )


def _eye_centre(face: FaceLandmarks, side: str) -> np.ndarray | None:
    from .geometry import eye_center

    try:
        return eye_center(face, side)
    except ValueError:
        return None


def _draw_no_face_banner(image: np.ndarray) -> None:
    height, width = image.shape[:2]
    text = "NO FACE DETECTED"
    _draw_text(
        image,
        text,
        (max(8, width // 2 - 70), height // 2),
        scale=0.6,
        color=(0, 0, 255),
        thickness=2,
    )


def _draw_panel(image: np.ndarray, lines: list[str]) -> None:
    import cv2

    line_height = 16
    padding = 6
    height, width = image.shape[:2]
    panel_height = min(height, padding * 2 + line_height * len(lines))
    text_width = max(
        cv2.getTextSize(line, _font(), 0.38, 1)[0][0] for line in lines
    )
    panel_width = min(width, text_width + padding * 2)
    panel = image[:panel_height, :panel_width].copy()
    overlay = np.zeros_like(panel)
    overlay[:] = (0, 0, 0)
    blended = cv2.addWeighted(overlay, _PANEL_ALPHA, panel, 1 - _PANEL_ALPHA, 0)
    image[:panel_height, :panel_width] = blended
    for index, line in enumerate(lines):
        _draw_text(
            image,
            line,
            (padding, padding + line_height * index + 10),
            scale=0.38,
            color=(255, 255, 255),
        )
