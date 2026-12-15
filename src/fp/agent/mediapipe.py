"""MediaPipe Face Landmarker extraction (478 points) for the agent pipeline.

Hard requirements implemented here (see ``agent/skills/mediapipe_landmarks``):

* MediaPipe **Tasks** ``FaceLandmarker`` in ``VIDEO`` running mode, not the
  removed legacy ``mp.solutions.face_mesh`` API;
* the native library cannot open non-ASCII paths, so the ``.task`` model is
  copied to an ASCII cache (``~/.cache/fp_agent/face_landmarker.task``) and
  MediaPipe is imported/loaded while the process working directory is that
  ASCII cache (restored in ``finally``);
* TensorFlow/GLOG/protobuf noise is silenced before the import;
* no face -> ``points=None`` and ``quality=0.0`` (never fabricated points);
* ``< 468`` points -> unusable frame; ``468-477`` -> usable mesh without iris,
  recorded in ``note``.

MediaPipe is imported lazily inside :func:`extract_landmarks` so importing
this module stays fast for tests and ``--mock`` runs.  The extraction loop is
single-threaded by design: the temporary ``chdir`` is process-global state.
"""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from .models import LandmarkFrame

__all__ = [
    "DEFAULT_FPS",
    "LANDMARK_COUNT",
    "MIN_LANDMARK_COUNT",
    "TASK_CACHE_DIR",
    "TASK_CACHE_NAME",
    "LandmarkExtractionError",
    "prepare_ascii_model",
    "extract_landmarks",
]

#: Full FaceMesh point count including iris refinement.
LANDMARK_COUNT = 478

#: Minimum point count accepted as a usable mesh (468 without iris points).
MIN_LANDMARK_COUNT = 468

#: Sampling rate used when the caller does not pass ``fps``.
DEFAULT_FPS = 10.0

#: ASCII-only cache directory for the ``.task`` model.
TASK_CACHE_DIR = Path.home() / ".cache" / "fp_agent"

#: File name of the cached landmarker bundle.
TASK_CACHE_NAME = "face_landmarker.task"

#: Face-box coverage outside this range is reported as low quality (QC proxy).
FACE_COVERAGE_MIN = 0.15
FACE_COVERAGE_MAX = 0.85


class LandmarkExtractionError(RuntimeError):
    """Raised when a video cannot be opened/decoded for landmark extraction."""


def _silence_native_logs() -> None:
    """Set TF/GLOG/protobuf environment flags before importing MediaPipe."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


def prepare_ascii_model(model_path: str | Path) -> Path:
    """Copy the landmarker bundle to an ASCII cache path and return it.

    The copy is skipped when the cached file already has the same size.  A
    missing source model raises :class:`FileNotFoundError` (configuration
    error, not a video error).
    """
    source = Path(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"face_landmarker.task not found: {source}")
    TASK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = TASK_CACHE_DIR / TASK_CACHE_NAME
    if (not target.is_file()) or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)
    return target


@contextmanager
def _ascii_cwd(path: str | Path):
    """Temporarily change the working directory to an ASCII path."""
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


def _import_mediapipe():
    """Import and return the MediaPipe symbols needed for VIDEO-mode detection."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )

    return mp, BaseOptions, FaceLandmarker, FaceLandmarkerOptions, RunningMode


def _face_quality(
    points_px,
    frame_width: int,
    frame_height: int,
) -> tuple[float, list[str]]:
    """Return ``(quality_0_1, notes)`` from the detected face bounding box.

    The landmarker itself does not expose a per-frame face confidence, so the
    face-box coverage is used as the QC proxy: a very small or very large face
    is hard to measure reliably.
    """
    xs = points_px[:, 0]
    ys = points_px[:, 1]
    width = float(xs.max() - xs.min())
    height = float(ys.max() - ys.min())
    coverage = max(width / max(frame_width, 1), height / max(frame_height, 1))
    notes: list[str] = []
    if coverage < FACE_COVERAGE_MIN:
        notes.append(f"face box small ({coverage:.2f} of frame)")
        return 0.3, notes
    if coverage > FACE_COVERAGE_MAX:
        notes.append(f"face box large ({coverage:.2f} of frame)")
        return 0.4, notes
    return 1.0, notes


def extract_landmarks(
    video: str | Path,
    task_path: str | Path,
    fps: float = DEFAULT_FPS,
) -> list[LandmarkFrame]:
    """Extract FaceMesh landmarks from *video* at approximately *fps*.

    Parameters
    ----------
    video:
        Input video path (mp4/mov/avi). Non-ASCII paths are fine for OpenCV;
        only the MediaPipe model path has the ASCII restriction.
    task_path:
        Path to ``face_landmarker.task``; copied to ``~/.cache/fp_agent``
        before loading.
    fps:
        Target sampling rate. Frames are sampled by striding the native frame
        rate, so the returned timestamps are ``frame_index / native_fps``.

    Returns
    -------
    list[LandmarkFrame]
        One entry per sampled frame, in increasing time order.  A frame where
        no face was found keeps ``points=None`` and ``quality=0.0`` so gaps stay
        explicit.

    Raises
    ------
    ValueError
        If *fps* is not positive.
    FileNotFoundError
        If *task_path* does not exist.
    LandmarkExtractionError
        If the video cannot be opened or no frame can be decoded, or if
        OpenCV/NumPy are unavailable.
    """
    try:
        fps = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fps must be a number, got {fps!r}") from exc
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    video_path = Path(video)
    ascii_model = prepare_ascii_model(task_path)
    _silence_native_logs()

    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise LandmarkExtractionError(
            "landmark extraction requires opencv-python and numpy; "
            f"could not import them: {exc}"
        ) from exc

    capture = cv2.VideoCapture(str(video_path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise LandmarkExtractionError(f"cannot open video for landmark extraction: {video}")
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not native_fps > 0:
            native_fps = 25.0
        step = max(1, int(round(native_fps / fps)))
        frames: list[LandmarkFrame] = []
        last_timestamp_ms = -1
        index = 0

        with _ascii_cwd(TASK_CACHE_DIR):
            (
                mp,
                BaseOptions,
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            ) = _import_mediapipe()
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ascii_model)),
                running_mode=RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            landmarker = FaceLandmarker.create_from_options(options)
            try:
                while True:
                    ok, frame_bgr = capture.read()
                    if not ok:
                        break
                    if index % step != 0:
                        index += 1
                        continue
                    time_sec = index / native_fps
                    timestamp_ms = int(round(time_sec * 1000.0))
                    # VIDEO mode requires strictly increasing integer ms.
                    if timestamp_ms <= last_timestamp_ms:
                        timestamp_ms = last_timestamp_ms + 1
                    last_timestamp_ms = timestamp_ms
                    frame_height, frame_width = frame_bgr.shape[:2]

                    notes: list[str] = []
                    points_px = None
                    quality = 0.0
                    try:
                        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        result = landmarker.detect_for_video(image, timestamp_ms)
                        landmarks = (
                            result.face_landmarks[0] if result.face_landmarks else None
                        )
                    except Exception as exc:  # native errors must not kill the run
                        landmarks = None
                        notes.append(f"detection error: {exc}")

                    if landmarks is not None:
                        count = len(landmarks)
                        if count < MIN_LANDMARK_COUNT:
                            notes.append(f"partial detection ({count} points)")
                        else:
                            points_px = np.array(
                                [
                                    [float(point.x) * frame_width, float(point.y) * frame_height]
                                    for point in landmarks
                                ],
                                dtype=np.float64,
                            )
                            if not np.all(np.isfinite(points_px)):
                                points_px = None
                                notes.append("non-finite landmark coordinates")
                            else:
                                quality, quality_notes = _face_quality(
                                    points_px, frame_width, frame_height
                                )
                                notes.extend(quality_notes)
                                if count < LANDMARK_COUNT:
                                    notes.append("iris landmarks unavailable")
                    else:
                        if not notes:
                            notes.append("no face detected")

                    frames.append(
                        LandmarkFrame(
                            time_sec=round(time_sec, 4),
                            points=(
                                None
                                if points_px is None
                                else points_px[:, :2].tolist()
                            ),
                            quality=float(quality) if points_px is not None else 0.0,
                            note="; ".join(notes),
                        )
                    )
                    index += 1
            finally:
                landmarker.close()

        if not frames:
            raise LandmarkExtractionError(
                f"no frames could be decoded from video: {video}"
            )
        return frames
    finally:
        capture.release()
