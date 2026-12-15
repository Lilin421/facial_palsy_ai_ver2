"""T4 — face landmarks, geometry measurements and evidence bundles.

This package implements FR-07 (kinematic / symmetry measurements) and the
video-side half of FR-08 (keyframe + landmark-overlay evidence) for the
facial-nerve scoring pipeline.

Public API
----------
``measure_segments(video_path, segments, out_dir)``
    The stage entry point used by the T7 pipeline: for every
    :class:`fp.core.models.Segment` it writes onset/peak/offset keyframes and
    overlays and returns :class:`fp.core.models.Evidence` objects with the
    measurement table.

``face_measurements(points)`` / ``build_face_landmarks(points)``
    Pure geometry over a 468/478-point MediaPipe mesh or a simplified named
    point mapping — unit-testable without any real face detection.

``MeasureLandmarker`` backends
    ``resolve_landmarker()`` picks MediaPipe (when a local model is
    configured) or a "no face" fallback; ``FunctionLandmarker`` injects a
    custom detector (used by the tests).

Nothing in this package downloads models or requires a network connection.
"""

from __future__ import annotations

from .evidence import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_SAMPLE_FPS,
    PHASES,
    measure_segments,
)
from .geometry import (
    FACE_MESH_INDICES,
    FaceLandmarks,
    build_face_landmarks,
    eyebrow_height,
    face_measurements,
    inner_canthal_distance,
    interpupillary_distance,
    measurement_map,
    mouth_corner_offset,
    nasolabial_fold_depth,
    normalization_scale,
    palpebral_fissure,
)
from .landmarks import (
    FunctionLandmarker,
    LandmarkResult,
    Landmarker,
    LegacyFaceMeshLandmarker,
    MediaPipeFaceLandmarker,
    NullLandmarker,
    resolve_landmarker,
)
from .overlay import draw_overlay

__all__ = [
    # stage entry point
    "measure_segments",
    "DEFAULT_SAMPLE_FPS",
    "DEFAULT_JPEG_QUALITY",
    "PHASES",
    # geometry
    "FACE_MESH_INDICES",
    "FaceLandmarks",
    "build_face_landmarks",
    "face_measurements",
    "measurement_map",
    "interpupillary_distance",
    "inner_canthal_distance",
    "normalization_scale",
    "eyebrow_height",
    "palpebral_fissure",
    "mouth_corner_offset",
    "nasolabial_fold_depth",
    # landmark backends
    "LandmarkResult",
    "Landmarker",
    "FunctionLandmarker",
    "NullLandmarker",
    "MediaPipeFaceLandmarker",
    "LegacyFaceMeshLandmarker",
    "resolve_landmarker",
    # overlay
    "draw_overlay",
]
