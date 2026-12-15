"""Pluggable face-landmark backends.

The measurement stage only needs three things from a landmarker: given a BGR
frame, return 468/478 pixel-space landmark points (or ``None`` for "no face"),
a quality in ``[0, 1]``, and a short note.  That is the :class:`Landmarker`
protocol implemented here.

Backends
--------
* :class:`MediaPipeFaceLandmarker` — MediaPipe **Tasks** API
  (``mediapipe.tasks.python.vision.FaceLandmarker``).  MediaPipe >= 0.10.30 no
  longer ships the legacy ``mp.solutions.face_mesh`` API and does not bundle a
  model, so this backend is **lazy**: the model file is only loaded on the
  first frame and a missing model degrades to "no face" instead of raising.
  Point the model path at a local ``face_landmarker.task`` file via the
  ``model_path`` argument or the ``FP_FACE_LANDMARKER_MODEL`` environment
  variable (this project must not download models).
* :class:`LegacyFaceMeshLandmarker` — the pre-0.10.30
  ``mp.solutions.face_mesh.FaceMesh`` API, used when explicitly requested via
  ``FP_MEASURE_LANDMARKER_BACKEND=legacy`` on an older mediapipe install.
* :class:`NullLandmarker` — always "no face"; used when no backend is
  configured so the pipeline still produces keyframes + empty measurements
  (graceful degradation required by T4).
* :class:`FunctionLandmarker` — adapter for tests or custom detectors: wraps
  ``frame_bgr -> points | None | LandmarkResult``.

Nothing here opens a network connection or downloads a model.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "LandmarkResult",
    "Landmarker",
    "FunctionLandmarker",
    "NullLandmarker",
    "MediaPipeFaceLandmarker",
    "LegacyFaceMeshLandmarker",
    "resolve_landmarker",
]

#: Environment variable naming a local MediaPipe ``face_landmarker.task`` file.
MODEL_ENV_VAR = "FP_FACE_LANDMARKER_MODEL"
#: Environment variable selecting the default backend ("legacy" / "null").
BACKEND_ENV_VAR = "FP_MEASURE_LANDMARKER_BACKEND"


@dataclass
class LandmarkResult:
    """Output of one landmark detection.

    ``points`` is either ``None`` (no face) or an ``(N, 2+)`` pixel-space array
    (or a named mapping accepted by :func:`fp.measure.geometry.build_face_landmarks`).
    ``quality`` is the detector confidence in ``[0, 1]`` (``0.0`` for no face).
    """

    points: Any = None
    quality: float = 0.0
    backend: str = "none"
    note: str = ""

    @property
    def has_face(self) -> bool:
        return self.points is not None


@runtime_checkable
class Landmarker(Protocol):
    """Minimal detector interface consumed by the measurement stage."""

    def detect(self, frame_bgr: np.ndarray) -> LandmarkResult:
        """Detect landmarks in one BGR frame."""

    def close(self) -> None:
        """Release backend resources (safe to call multiple times)."""


class FunctionLandmarker:
    """Adapter wrapping a plain callable, mainly for tests / custom detectors.

    The callable receives a BGR frame and returns either ``None``, a
    ``(N, 2+)`` point array, a named mapping, or a :class:`LandmarkResult`.
    """

    def __init__(
        self,
        function: Callable[[np.ndarray], Any],
        *,
        backend: str = "function",
        quality: float = 1.0,
    ) -> None:
        self._function = function
        self.backend = backend
        self._quality = float(quality)

    def detect(self, frame_bgr: np.ndarray) -> LandmarkResult:
        output = self._function(frame_bgr)
        if isinstance(output, LandmarkResult):
            return output
        if output is None:
            return LandmarkResult(None, 0.0, self.backend, "no face")
        if isinstance(output, Mapping):
            return LandmarkResult(dict(output), self._quality, self.backend, "")
        points = np.asarray(output, dtype=float)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError(
                f"landmark function must return an (N, 2) array, got {points.shape}"
            )
        return LandmarkResult(points[:, :2].copy(), self._quality, self.backend, "")

    def close(self) -> None:  # pragma: no cover - nothing to release
        return None


class NullLandmarker:
    """Always reports "no face" — the graceful-degradation default."""

    backend = "null"

    def __init__(self, note: str = "no landmarker configured") -> None:
        self.note = note

    def detect(self, frame_bgr: np.ndarray) -> LandmarkResult:
        return LandmarkResult(None, 0.0, self.backend, self.note)

    def close(self) -> None:
        return None


def _landmarks_to_pixels(landmarks: Any, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalised landmarks to ``(N, 2)`` pixel coordinates."""
    points = np.asarray(
        [[float(landmark.x) * width, float(landmark.y) * height] for landmark in landmarks],
        dtype=float,
    )
    return points


class MediaPipeFaceLandmarker:
    """Lazy MediaPipe Tasks ``FaceLandmarker`` backend (468/478 points).

    The mediapipe import and model load happen on the first :meth:`detect`
    call.  If mediapipe is missing or the model cannot be loaded, every frame
    degrades to "no face" with an explanatory note — measurement never crashes
    because of a missing optional dependency.
    """

    backend = "mediapipe-tasks"

    def __init__(self, model_path: str | None = None) -> None:
        self._model_path = model_path or os.environ.get(MODEL_ENV_VAR)
        self._landmarker: Any = None
        self._error: str | None = None
        self._loaded = False
        self.note = ""

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._model_path:
            self._error = f"no model configured (set {MODEL_ENV_VAR})"
            return
        try:  # pragma: no cover - requires mediapipe + a local model
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
            self._mp = mp
        except Exception as exc:  # noqa: BLE001 - degrade, never crash
            self._error = f"{type(exc).__name__}: {exc}"

    def detect(self, frame_bgr: np.ndarray) -> LandmarkResult:  # pragma: no cover
        self._ensure_loaded()
        if self._landmarker is None:
            return LandmarkResult(None, 0.0, self.backend, self._error or "unavailable")
        try:
            height, width = frame_bgr.shape[:2]
            rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
            image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=rgb
            )
            result = self._landmarker.detect(image)
            if not result.face_landmarks:
                return LandmarkResult(None, 0.0, self.backend, "no face detected")
            points = _landmarks_to_pixels(result.face_landmarks[0], width, height)
            if points.shape[0] < 468:
                return LandmarkResult(
                    None, 0.0, self.backend, f"only {points.shape[0]} landmarks"
                )
            return LandmarkResult(points, 1.0, self.backend, "")
        except Exception as exc:  # noqa: BLE001
            return LandmarkResult(
                None, 0.0, self.backend, f"detect failed: {type(exc).__name__}: {exc}"
            )

    def close(self) -> None:  # pragma: no cover - requires mediapipe
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:  # noqa: BLE001
                pass
            self._landmarker = None


class LegacyFaceMeshLandmarker:
    """Pre-0.10.30 ``mp.solutions.face_mesh.FaceMesh`` backend.

    Only useful on older mediapipe installs; newer versions removed the legacy
    solutions API, in which case this degrades to "no face" with a note.
    """

    backend = "mediapipe-legacy"

    def __init__(self) -> None:
        self._mesh: Any = None
        self._error: str | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:  # pragma: no cover - requires an older mediapipe
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                raise RuntimeError(
                    "mediapipe legacy 'solutions' API is unavailable in this version"
                )
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
        except Exception as exc:  # noqa: BLE001 - degrade, never crash
            self._error = f"{type(exc).__name__}: {exc}"

    def detect(self, frame_bgr: np.ndarray) -> LandmarkResult:  # pragma: no cover
        self._ensure_loaded()
        if self._mesh is None:
            return LandmarkResult(None, 0.0, self.backend, self._error or "unavailable")
        try:
            height, width = frame_bgr.shape[:2]
            rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
            result = self._mesh.process(rgb)
            if not result.multi_face_landmarks:
                return LandmarkResult(None, 0.0, self.backend, "no face detected")
            points = _landmarks_to_pixels(
                result.multi_face_landmarks[0].landmark, width, height
            )
            return LandmarkResult(points, 1.0, self.backend, "")
        except Exception as exc:  # noqa: BLE001
            return LandmarkResult(
                None, 0.0, self.backend, f"detect failed: {type(exc).__name__}: {exc}"
            )

    def close(self) -> None:  # pragma: no cover - requires an older mediapipe
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:  # noqa: BLE001
                pass
            self._mesh = None


def resolve_landmarker(
    landmarker: Landmarker | None = None,
    *,
    model_path: str | None = None,
) -> Landmarker:
    """Return *landmarker*, or pick a sensible default backend.

    Selection order:

    1. an explicitly supplied landmarker;
    2. ``model_path`` argument or ``FP_FACE_LANDMARKER_MODEL`` env var ->
       :class:`MediaPipeFaceLandmarker` (lazy load, degrades if unavailable);
    3. ``FP_MEASURE_LANDMARKER_BACKEND=legacy`` -> :class:`LegacyFaceMeshLandmarker`;
    4. :class:`NullLandmarker` (no optional dependency import at all).

    The default path deliberately avoids importing mediapipe (a ~25 s import in
    this environment) unless a model/backend is configured.
    """
    if landmarker is not None:
        return landmarker
    resolved_model = model_path or os.environ.get(MODEL_ENV_VAR)
    if resolved_model:
        return MediaPipeFaceLandmarker(resolved_model)
    backend = os.environ.get(BACKEND_ENV_VAR, "").strip().lower()
    if backend == "legacy":
        return LegacyFaceMeshLandmarker()
    if backend == "mediapipe":
        return MediaPipeFaceLandmarker()
    return NullLandmarker(
        note=(
            "no landmarker configured "
            f"(set {MODEL_ENV_VAR} to a local face_landmarker.task model)"
        )
    )
