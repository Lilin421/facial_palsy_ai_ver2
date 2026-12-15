"""Video probing + frame sampling for the ingest stage (FR-01).

Public API
----------
``probe_video(path, *, video_id=None) -> VideoMeta``
    Read duration / fps / width / height / ``has_audio`` for one video.
    ffprobe is preferred (precise, knows about audio tracks and rotation);
    OpenCV is the fallback when ffprobe is missing or fails on the container.
    Missing / unreadable inputs raise clear exceptions
    (:class:`~fp.ingest.errors.VideoNotFoundError`,
    :class:`~fp.ingest.errors.VideoProbeError`) instead of returning junk.
    ``video_id`` defaults to the file name stem (no PHI in the ID itself;
    research IDs stay a separate field, see FR-01).

``sample_frames(path, fps=1.0, max_frames=16) -> list[tuple[float, np.ndarray]]``
    Decode up to *max_frames* frames covering the whole video, sampled at
    roughly *fps* frames per second, as ``(time_sec, bgr_frame)`` tuples.
    Frames are plain ``numpy`` uint8 BGR arrays, so ingest / QC / measure all
    share one representation.  Both ffprobe and OpenCV report fps as floats,
    so the spacing is computed in native frame indices (no rounding drift that
    would duplicate or skip samples).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fp.core.models import VideoMeta

from .errors import VideoNotFoundError, VideoProbeError

__all__ = ["probe_video", "sample_frames"]

#: ffprobe must answer within this many seconds or we fall back to OpenCV.
FFPROBE_TIMEOUT_SEC = 30.0

#: Frames per second assumed only for timestamp reporting when a container does
#: not expose fps; it never changes which frames are decoded.
_FALLBACK_NOMINAL_FPS = 25.0


# ---------------------------------------------------------------------------
# small value parsers (ffprobe emits strings / "N/A" / zero denominators)
# ---------------------------------------------------------------------------


def _ffprobe_executable() -> str | None:
    """Return the ffprobe binary to use, or ``None`` when unavailable.

    Kept as a function (not a module constant) so tests / offline environments
    can monkeypatch it and exercise the OpenCV fallback path.
    """
    return shutil.which("ffprobe")


def _ffprobe_json(path: Path) -> dict[str, Any] | None:
    """Run ``ffprobe -show_format -show_streams`` and return parsed JSON.

    Returns ``None`` on *any* failure (binary missing, timeout, non-zero exit,
    bad JSON); callers fall back to OpenCV instead of raising.
    """
    executable = _ffprobe_executable()
    if executable is None:
        return None
    command = [
        executable,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        parsed = json.loads(completed.stdout or "")
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _to_float(value: Any, default: float = 0.0) -> float:
    """Parse a float from ffprobe output, tolerating "N/A" and ``None``."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _to_int(value: Any, default: int = 0) -> int:
    """Parse a positive int (ffprobe sometimes reports strings or ratios)."""
    parsed = _to_float(value, float(default))
    if parsed <= 0:
        return default
    return int(round(parsed))


def _parse_frame_rate(value: Any) -> float:
    """Parse ffprobe rational frame rates such as ``"30000/1001"``."""
    if value in (None, "", "0/0"):
        return 0.0
    text = str(value)
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        denominator_value = _to_float(denominator)
        if denominator_value <= 0:
            return 0.0
        return _to_float(numerator) / denominator_value
    return _to_float(text)


def _parse_tag_duration(value: Any) -> float:
    """Parse an ffprobe ``DURATION`` tag formatted ``HH:MM:SS.fraction``."""
    if not value:
        return 0.0
    parts = str(value).split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)
        return float(parts[0])
    except (TypeError, ValueError):
        return 0.0


def _rotation_degrees(video_stream: dict[str, Any]) -> int:
    """Extract display rotation (0/90/180/270) from an ffprobe video stream."""
    tags = video_stream.get("tags") or {}
    rotation = _to_float(tags.get("rotate"))
    for side_data in video_stream.get("side_data_list") or []:  # display matrix
        if not isinstance(side_data, dict):
            continue
        if "rotation" in side_data:
            rotation = _to_float(side_data.get("rotation"))
            break
    return int(round(rotation)) % 360


# ---------------------------------------------------------------------------
# probing
# ---------------------------------------------------------------------------


def _require_file(path: str | Path) -> Path:
    """Return *path* as a Path, raising a clear error if it is not a file."""
    source = Path(path)
    if not source.is_file():
        raise VideoNotFoundError(f"Video file not found: {source}")
    return source


def _probe_with_ffprobe(path: Path, video_id: str) -> VideoMeta | None:
    """Build :class:`VideoMeta` from ffprobe output; ``None`` if unusable."""
    data = _ffprobe_json(path)
    if data is None:
        return None
    streams = data.get("streams")
    if not isinstance(streams, list):
        return None
    container = data.get("format") or {}
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        return None

    width = _to_int(video_stream.get("width"))
    height = _to_int(video_stream.get("height"))
    if width <= 0 or height <= 0:
        return None
    if _rotation_degrees(video_stream) % 180 == 90:  # phone portrait clips
        width, height = height, width

    fps = _parse_frame_rate(video_stream.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_frame_rate(video_stream.get("r_frame_rate"))

    duration = _to_float(container.get("duration"))
    if duration <= 0:
        duration = _to_float(video_stream.get("duration"))
    if duration <= 0:
        duration = _parse_tag_duration((container.get("tags") or {}).get("DURATION"))

    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)

    return VideoMeta(
        video_id=video_id,
        path=str(path.resolve()),
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        has_audio=has_audio,
    )


def _open_capture(path: Path) -> cv2.VideoCapture:
    """Open *path* with OpenCV, raising :class:`VideoProbeError` on failure."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProbeError(
            f"Could not decode a video stream from {path!s} "
            "(ffprobe failed and OpenCV could not open it)"
        )
    return capture


def _probe_with_opencv(path: Path, video_id: str) -> VideoMeta:
    """OpenCV fallback probe.

    OpenCV exposes width / height / fps / frame-count but has no audio API, so
    ``has_audio`` is reported as ``False`` on this path.  That is a safe
    degradation for the visual pipeline (audio is optional per the spec); the
    pipeline can still probe with ffprobe elsewhere if it needs certainty.
    """
    capture = _open_capture(path)
    try:
        width = _to_int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = _to_int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _to_float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 0.0
        frame_count = _to_float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise VideoProbeError(
            f"OpenCV opened {path!s} but reported no usable frame size "
            f"(width={width}, height={height})"
        )
    return VideoMeta(
        video_id=video_id,
        path=str(path.resolve()),
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        has_audio=False,
    )


def probe_video(path: str | Path, *, video_id: str | None = None) -> VideoMeta:
    """Probe one video and return a :class:`~fp.core.models.VideoMeta`.

    Parameters
    ----------
    path:
        Path to an mp4/mov/avi file.  Raises
        :class:`~fp.ingest.errors.VideoNotFoundError` when missing and
        :class:`~fp.ingest.errors.VideoProbeError` when undecodable.
    video_id:
        Optional explicit internal ID (e.g. a de-identified hashed ID).
        Defaults to ``Path(path).stem``.

    ffprobe is tried first; if it is unavailable or cannot parse the file,
    OpenCV is used (``has_audio`` is then conservatively ``False``).
    """
    source = _require_file(path)
    resolved_id = (video_id or source.stem).strip() or source.stem
    ffprobe_meta = _probe_with_ffprobe(source, resolved_id)
    if ffprobe_meta is not None:
        return ffprobe_meta
    return _probe_with_opencv(source, resolved_id)


# ---------------------------------------------------------------------------
# frame sampling
# ---------------------------------------------------------------------------


def _decode_at_indices(
    capture: cv2.VideoCapture, indices: list[int]
) -> list[np.ndarray | None]:
    """Decode frames at the given native frame indices (ascending).

    Uses cheap sequential ``grab()`` between targets instead of random seeks
    (mp4 seeks are not reliably accurate), with a ``set(CAP_PROP_POS_FRAMES)``
    seek as recovery when a target cannot be decoded.  Missing frames stay
    ``None`` so the caller can keep the surviving samples.
    """
    frames: list[np.ndarray | None] = []
    current = 0
    for index in indices:
        while current < index:
            if not capture.grab():
                break
            current += 1
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
            current = index + 1
        else:
            frames.append(None)
            if capture.set(cv2.CAP_PROP_POS_FRAMES, index + 1):
                current = index + 1
    return frames


def _sample_known_length(
    capture: cv2.VideoCapture, native_fps: float, fps: float, max_frames: int
) -> list[tuple[float, np.ndarray]]:
    """Sample uniformly across a video whose frame count / fps are known."""
    total_frames = _to_int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        return []
    duration = total_frames / native_fps
    requested = max(1, int(math.ceil(duration * fps)))
    count = max(1, min(int(max_frames), requested))
    if count == 1:
        indices = [0]
    else:
        last = total_frames - 1
        indices = [int(round(position * last / (count - 1))) for position in range(count)]
    decoded = _decode_at_indices(capture, indices)
    samples = [
        (index / native_fps, frame)
        for index, frame in zip(indices, decoded)
        if frame is not None
    ]
    if not samples:  # pragma: no cover - depends on a corrupt codec
        raise VideoProbeError("OpenCV decoded no frames for a video with a frame count")
    return samples


def _sample_sequential(
    capture: cv2.VideoCapture, nominal_fps: float, fps: float, max_frames: int
) -> list[tuple[float, np.ndarray]]:
    """Sample by reading sequentially (used when fps/frame-count are unknown)."""
    step = max(1, int(round(nominal_fps / fps)))
    samples: list[tuple[float, np.ndarray]] = []
    frame_index = 0
    while len(samples) < max_frames:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame_index % step == 0:
            samples.append((frame_index / nominal_fps, frame))
        frame_index += 1
    if not samples:
        raise VideoProbeError("OpenCV decoded no frames from the video")
    return samples


def sample_frames(
    path: str | Path,
    fps: float = 1.0,
    max_frames: int = 16,
) -> list[tuple[float, np.ndarray]]:
    """Sample ``(time_sec, bgr_frame)`` pairs from one video.

    Parameters
    ----------
    path:
        Video file.  Missing file -> :class:`VideoNotFoundError`;
        undecodable file -> :class:`VideoProbeError`.
    fps:
        Target samples per second of video.  Must be > 0.  The actual spacing
        is quantised to native frames, so the count is approximate.
    max_frames:
        Hard upper bound on returned frames (>= 1).  When the video is shorter
        than ``max_frames / fps``, one sample per available frame interval is
        returned (at least one frame).

    Returns
    -------
    list[tuple[float, numpy.ndarray]]
        Ascending ``(time_sec, frame)`` tuples; ``frame`` is a uint8 BGR
        ``numpy`` array of shape ``(height, width, 3)``.
    """
    target_fps = float(fps)
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError(f"fps must be a positive number, got {fps!r}")
    frame_limit = int(max_frames)
    if frame_limit < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames!r}")

    source = _require_file(path)
    capture = _open_capture(source)
    try:
        native_fps = _to_float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(native_fps) or native_fps <= 0:
            native_fps = 0.0
        if native_fps > 0 and _to_int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0:
            return _sample_known_length(capture, native_fps, target_fps, frame_limit)
        nominal_fps = native_fps if native_fps > 0 else _FALLBACK_NOMINAL_FPS
        return _sample_sequential(capture, nominal_fps, target_fps, frame_limit)
    finally:
        capture.release()
