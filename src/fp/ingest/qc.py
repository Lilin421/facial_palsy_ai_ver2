"""Automatic quality control for one video (FR-02).

``run_qc(meta)`` samples frames (see :mod:`fp.ingest.probe`) and reports a
three-level verdict plus machine-readable issue tokens and numeric metrics.

Checks implemented
------------------
- **single face / face presence** -- OpenCV Haar cascade (bundled with
  ``opencv-python``; no model download, no network) counts faces per frame.
- **face box size** -- largest face width as a fraction of frame width
  (target >= 0.25 per the requirements; < 0.08 is a hard fail).
- **blur** -- variance of the Laplacian (median over sampled frames).
- **brightness / exposure** -- mean grey level (median), too dark / blown out.
- **frame freeze** -- fraction of consecutive sampled frame pairs that are
  virtually identical (median absolute difference below ``FREEZE_DIFF``).
- **duration / fps sanity** -- catches truncated or undersampled clips.
- **head pose (optional)** -- MediaPipe FaceMesh, only if the package happens
  to be installed *and* a face was detected.  It is never a hard dependency;
  when absent the corresponding metrics are simply omitted.

Design notes
------------
- Audio is optional (spec 2.2): a missing audio track is *not* an issue.  The
  ``has_audio`` metric is still reported so downstream stages can skip ASR.
- No face at all is a *warn*, not a fail: the synthetic/benchmark videos used
  by the smoke pipeline have no real face, and the clinical decision to reject
  a clip belongs to the reviewing doctor with the failure reasons attached
  (FR-02: fail blocks scoring, doctor may override).  A hard fail is reserved
  for things we are sure about (undecodable video, multiple faces, unusable
  size / exposure / freeze).
- Every metric value is a plain ``float`` so ``QcReport.to_dict()`` /
  ``fp.core.jsonio`` can persist it directly (``metrics: dict[str, float]``).

Issue tokens (stable, order: duration -> fps -> face -> blur -> light -> freeze)
--------------------------------------------------------------------------------
``too_short``, ``short_video``, ``long_video``, ``duration_unknown``,
``fps_unknown``, ``very_low_fps``, ``low_fps``, ``multiple_faces``,
``no_face_detected``, ``face_too_small``, ``face_small``, ``too_blurry``,
``blurry``, ``too_dark``, ``dark``, ``overexposed``, ``frame_freeze``,
``head_pose_yaw``, ``head_pose_pitch``, ``head_pose_roll``,
``no_frames_decoded``, ``video_unreadable``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fp.core.models import QcReport, VideoMeta

from .errors import IngestError
from .probe import sample_frames

__all__ = ["run_qc", "QC_METRIC_KEYS"]

# ---------------------------------------------------------------------------
# thresholds (documented in the module docstring; tune with pilot videos)
# ---------------------------------------------------------------------------

#: Frames sampled per QC run (spread over the whole clip) and sample rate.
MAX_QC_FRAMES = 24
QC_SAMPLE_FPS = 1.0

#: Duration sanity, seconds.  Typical exam clips are 40-60 s (spec 2.2).
MIN_DURATION_SEC = 3.0
SHORT_VIDEO_WARN_SEC = 15.0
LONG_VIDEO_WARN_SEC = 600.0

#: Frame-rate sanity, fps (spec asks >= 25, recommends 30/60).
LOW_FPS_FAIL = 5.0
LOW_FPS_WARN = 15.0

#: Largest face width / frame width.
FACE_RATIO_FAIL = 0.08
FACE_RATIO_WARN = 0.25

#: Variance of Laplacian (0 = flat frame, > 100 = crisp).
BLUR_FAIL = 20.0
BLUR_WARN = 60.0

#: Mean grey level (0-255).
DARK_FAIL = 30.0
DARK_WARN = 55.0
OVEREXPOSED_WARN = 215.0

#: Consecutive sampled frames with mean abs diff (grey levels) below this are
#: considered frozen; the ratio of frozen pairs drives warn/fail.
FREEZE_DIFF = 0.05
FREEZE_WARN_RATIO = 0.6
FREEZE_FAIL_RATIO = 0.9

#: Head pose limits from spec 2.2 (yaw/pitch <= 20 deg, roll <= 15 deg).
HEAD_YAW_WARN = 20.0
HEAD_PITCH_WARN = 20.0
HEAD_ROLL_WARN = 15.0
MAX_HEAD_POSE_FRAMES = 5

#: Keys always present in ``QcReport.metrics``; downstream may rely on them.
QC_METRIC_KEYS: tuple[str, ...] = (
    "duration_sec",
    "fps",
    "width",
    "height",
    "has_audio",
    "frames_sampled",
    "face_count_max",
    "face_ratio_max",
    "face_frames_fraction",
    "blur_score",
    "brightness",
    "contrast",
    "freeze_ratio",
    "frame_diff_median",
)


# ---------------------------------------------------------------------------
# optional backends (lazy, cached, never fatal)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _face_detector() -> Any | None:
    """Return the bundled Haar frontal-face detector, or ``None`` if missing."""
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    except AttributeError:  # exotic OpenCV build without cv2.data
        return None
    if not cascade_path.is_file():
        return None
    detector = cv2.CascadeClassifier(str(cascade_path))
    return None if detector.empty() else detector


def _detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect frontal faces in one grey frame (empty list on any failure)."""
    detector = _face_detector()
    if detector is None or gray.size == 0:
        return []
    try:
        found = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    except cv2.error:  # pragma: no cover - defensive for bad frame shapes
        return []
    return [tuple(int(value) for value in box) for box in found]


@lru_cache(maxsize=1)
def _face_mesh() -> Any | None:
    """Return a MediaPipe FaceMesh instance, or ``None`` when unavailable.

    Imported lazily inside the function so ``opencv``-only environments (and
    the unit tests) never pay the TensorFlow import cost.
    """
    try:
        import mediapipe as mp  # noqa: PLC0415 - optional heavy dependency
    except Exception:  # noqa: BLE001 - missing/broken optional install
        return None
    try:
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=2,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )
    except Exception:  # noqa: BLE001 - e.g. GraphConfig not found
        return None


def _rough_head_pose(frame: np.ndarray) -> tuple[float, float, float] | None:
    """Estimate ``(yaw, pitch, roll)`` degrees from 468 FaceMesh landmarks.

    Deliberately approximate and uncalibrated (no camera intrinsics): it is
    used only to *warn* when the head is clearly off-axis, never to hard-fail
    a clip.  Returns ``None`` when mediapipe is unavailable or no face is
    found.
    """
    mesh = _face_mesh()
    if mesh is None:
        return None
    try:
        result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except Exception:  # noqa: BLE001 - mediapipe raises on some frame shapes
        return None
    faces = getattr(result, "multi_face_landmarks", None)
    if not faces:
        return None
    landmarks = faces[0].landmark
    height, width = frame.shape[:2]

    def point(index: int) -> np.ndarray:
        landmark = landmarks[index]
        return np.array([landmark.x * width, landmark.y * height], dtype=np.float64)

    left_eye, right_eye = point(33), point(263)
    nose, chin, forehead = point(1), point(152), point(10)
    eye_vector = right_eye - left_eye
    eye_distance = float(np.linalg.norm(eye_vector)) or 1.0
    face_height = float(np.linalg.norm(chin - forehead)) or 1.0
    roll = math.degrees(math.atan2(float(eye_vector[1]), float(eye_vector[0])))
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    yaw = math.degrees(math.atan2(float(nose[0] - eye_mid_x), eye_distance))
    eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
    nose_vertical_ratio = (float(nose[1]) - eye_mid_y) / face_height
    pitch = math.degrees(math.atan((nose_vertical_ratio - 0.32) * 2.0))
    return yaw, pitch, roll


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> float:
    """Median of *values* as float, ``0.0`` when empty."""
    return float(np.median(values)) if values else 0.0


def _base_metrics(meta: VideoMeta) -> dict[str, float]:
    """Metadata-derived metrics always present in a report."""
    return {
        "duration_sec": float(meta.duration_sec),
        "fps": float(meta.fps),
        "width": float(meta.width),
        "height": float(meta.height),
        "has_audio": 1.0 if meta.has_audio else 0.0,
    }


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Grey view of a decoded frame (already-grey frames pass through)."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _analyse_frames(
    samples: list[tuple[float, np.ndarray]],
    meta: VideoMeta,
    use_head_pose: bool,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Compute QC metrics and return ``(metrics, fail_issues, warn_issues)``.

    Face / blur / brightness / freeze are computed per sampled frame and
    aggregated with medians, which keeps single bad frames (a blink, a hand
    passing) from dominating the verdict.
    """
    blurs: list[float] = []
    brightness_values: list[float] = []
    contrast_values: list[float] = []
    frame_diffs: list[float] = []
    face_counts: list[int] = []
    face_ratios: list[float] = []
    poses: list[tuple[float, float, float]] = []

    previous_gray: np.ndarray | None = None
    frozen_pairs = 0
    compared_pairs = 0
    pose_attempts = 0

    for _time_sec, frame in samples:
        gray = _to_gray(frame)
        blurs.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        brightness_values.append(float(gray.mean()))
        contrast_values.append(float(gray.std()))

        faces = _detect_faces(gray)
        face_counts.append(len(faces))
        if faces:
            largest_width = max(box[2] for box in faces)
            frame_width = max(1, gray.shape[1])
            face_ratios.append(float(largest_width) / float(frame_width))
            if use_head_pose and pose_attempts < MAX_HEAD_POSE_FRAMES:
                pose_attempts += 1
                pose = _rough_head_pose(frame)
                if pose is not None:
                    poses.append(pose)

        if previous_gray is not None:
            compared_pairs += 1
            difference = float(np.mean(cv2.absdiff(previous_gray, gray)))
            frame_diffs.append(difference)
            if difference < FREEZE_DIFF:
                frozen_pairs += 1
        previous_gray = gray

    metrics = _base_metrics(meta)
    metrics.update(
        {
            "frames_sampled": float(len(samples)),
            "face_count_max": float(max(face_counts)) if face_counts else 0.0,
            "face_count_mean": float(np.mean(face_counts)) if face_counts else 0.0,
            "face_ratio_max": float(max(face_ratios)) if face_ratios else 0.0,
            "face_frames_fraction": (
                float(len(face_ratios) / len(face_counts)) if face_counts else 0.0
            ),
            "blur_score": _median(blurs),
            "brightness": _median(brightness_values),
            "contrast": _median(contrast_values),
            "freeze_ratio": (
                float(frozen_pairs / compared_pairs) if compared_pairs else 0.0
            ),
            "frame_diff_median": _median(frame_diffs),
        }
    )
    if poses:
        metrics["head_yaw_abs_max"] = max(abs(pose[0]) for pose in poses)
        metrics["head_pitch_abs_max"] = max(abs(pose[1]) for pose in poses)
        metrics["head_roll_abs_max"] = max(abs(pose[2]) for pose in poses)
        metrics["head_pose_estimated"] = 1.0
    else:
        metrics["head_pose_estimated"] = 0.0

    fail_issues: list[str] = []
    warn_issues: list[str] = []

    # -- duration ---------------------------------------------------------
    duration = float(meta.duration_sec)
    if duration <= 0:
        warn_issues.append("duration_unknown")
    elif duration < MIN_DURATION_SEC:
        fail_issues.append("too_short")
    elif duration < SHORT_VIDEO_WARN_SEC:
        warn_issues.append("short_video")
    elif duration > LONG_VIDEO_WARN_SEC:
        warn_issues.append("long_video")

    # -- frame rate -------------------------------------------------------
    fps = float(meta.fps)
    if fps <= 0:
        warn_issues.append("fps_unknown")
    elif fps < LOW_FPS_FAIL:
        fail_issues.append("very_low_fps")
    elif fps < LOW_FPS_WARN:
        warn_issues.append("low_fps")

    # -- faces ------------------------------------------------------------
    face_count_max = metrics["face_count_max"]
    face_ratio_max = metrics["face_ratio_max"]
    if face_count_max >= 2:
        fail_issues.append("multiple_faces")
    elif face_count_max == 0:
        warn_issues.append("no_face_detected")
    elif face_ratio_max < FACE_RATIO_FAIL:
        fail_issues.append("face_too_small")
    elif face_ratio_max < FACE_RATIO_WARN:
        warn_issues.append("face_small")

    # -- blur / exposure --------------------------------------------------
    if metrics["blur_score"] < BLUR_FAIL:
        fail_issues.append("too_blurry")
    elif metrics["blur_score"] < BLUR_WARN:
        warn_issues.append("blurry")

    brightness = metrics["brightness"]
    if brightness < DARK_FAIL:
        fail_issues.append("too_dark")
    elif brightness < DARK_WARN:
        warn_issues.append("dark")
    elif brightness > OVEREXPOSED_WARN:
        warn_issues.append("overexposed")

    # -- frame freeze -----------------------------------------------------
    if metrics["freeze_ratio"] >= FREEZE_FAIL_RATIO:
        fail_issues.append("frame_freeze")
    elif metrics["freeze_ratio"] >= FREEZE_WARN_RATIO:
        warn_issues.append("frame_freeze")

    # -- head pose (optional) --------------------------------------------
    if metrics["head_pose_estimated"] > 0:
        if metrics["head_yaw_abs_max"] > HEAD_YAW_WARN:
            warn_issues.append("head_pose_yaw")
        if metrics["head_pitch_abs_max"] > HEAD_PITCH_WARN:
            warn_issues.append("head_pose_pitch")
        if metrics["head_roll_abs_max"] > HEAD_ROLL_WARN:
            warn_issues.append("head_pose_roll")

    return metrics, fail_issues, warn_issues


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def run_qc(
    meta: VideoMeta,
    *,
    max_frames: int = MAX_QC_FRAMES,
    sample_fps: float = QC_SAMPLE_FPS,
    use_head_pose: bool = True,
) -> QcReport:
    """Run quality control for the video described by *meta*.

    Parameters
    ----------
    meta:
        Probe result; ``meta.path`` is the file to decode.  The synthetic
        pipeline tests pass an unreadable path on purpose -- QC must then
        return a ``fail`` report, never raise.
    max_frames / sample_fps:
        Frame sampling budget for QC (spread across the clip).
    use_head_pose:
        Evaluate MediaPipe head pose when the package is installed and a face
        is detected.  Purely a warning signal; safe to disable.

    Returns
    -------
    QcReport
        ``status`` in ``pass`` / ``warn`` / ``fail``, stable issue tokens (see
        module docstring) and float metrics including all
        :data:`QC_METRIC_KEYS` (plus optional head-pose keys).
    """
    if not isinstance(meta, VideoMeta):
        raise TypeError(
            "run_qc expects a fp.core.models.VideoMeta from probe_video(), "
            f"got {type(meta).__name__}"
        )
    metrics = _base_metrics(meta)
    try:
        samples = sample_frames(meta.path, fps=float(sample_fps), max_frames=int(max_frames))
    except (IngestError, OSError):
        metrics["frames_sampled"] = 0.0
        return QcReport(status="fail", issues=["video_unreadable"], metrics=metrics)

    if not samples:
        metrics["frames_sampled"] = 0.0
        return QcReport(status="fail", issues=["no_frames_decoded"], metrics=metrics)

    try:
        frame_metrics, fail_issues, warn_issues = _analyse_frames(
            samples, meta, bool(use_head_pose)
        )
    except (cv2.error, ValueError):
        metrics["frames_sampled"] = float(len(samples))
        return QcReport(status="fail", issues=["video_unreadable"], metrics=metrics)

    metrics.update(frame_metrics)
    issues = fail_issues + warn_issues
    if fail_issues:
        status = "fail"
    elif warn_issues:
        status = "warn"
    else:
        status = "pass"
    return QcReport(status=status, issues=issues, metrics=metrics)
