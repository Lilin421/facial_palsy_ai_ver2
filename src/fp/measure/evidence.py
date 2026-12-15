"""Per-segment evidence generation: keyframes + overlays + measurements (T4).

Public entry point
------------------
``measure_segments(video_path, segments, out_dir) -> list[Evidence]``

For every :class:`fp.core.models.Segment` it samples the video at
onset / peak / offset, runs the configured landmarker on those keyframes,
computes the FR-07 geometry measurements, and writes a keyframe JPEG plus a
landmark/measurement overlay JPEG whose file names contain the ``segment_id``
(traceability, FR-08).  Each segment always gets at least one ``Evidence``.

Degradation rules (never crash on a bad face)
---------------------------------------------
* no landmarker configured / no face detected / detection raised / geometry
  failed -> the keyframe and overlay are still written, ``measurements`` is
  empty, and the ``Evidence.note`` records ``quality=0.00`` plus the reason;
* the video itself cannot be opened or a frame cannot be decoded -> keyframe
  and overlay are still written from a placeholder frame (unless the video
  file is missing / unreadable, which raises a clear error).

Note: ``Evidence`` from the shared contract has no quality field, so the
frame-level quality is encoded in ``note`` (``quality=<0..1>``) and in each
:class:`Measurement.quality`; an empty measurement list therefore corresponds
to ``quality=0`` as required.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.models import Evidence, Measurement, Segment
from .geometry import FaceLandmarks, face_measurements
from .landmarks import (
    LandmarkResult,
    Landmarker,
    resolve_landmarker,
)
from .overlay import draw_overlay

__all__ = [
    "measure_segments",
    "DEFAULT_SAMPLE_FPS",
    "DEFAULT_JPEG_QUALITY",
    "PHASES",
]

#: Frames per second sampled inside each segment when looking for the peak.
DEFAULT_SAMPLE_FPS = 8.0

#: JPEG quality for keyframes / overlays.
DEFAULT_JPEG_QUALITY = 90

#: Keyframe phases (``single`` is used for segments shorter than two frames).
PHASES: tuple[str, ...] = ("onset", "peak", "offset")

#: Hard cap on frames sampled per segment (bounds runtime for long segments).
MAX_SAMPLES_PER_SEGMENT = 400

#: Down-scaled grayscale size used for motion-energy estimation.
_MOTION_SIZE = (64, 48)

#: Below this normalised motion energy a segment is considered static.
_MIN_MOTION = 1e-6

#: Placeholder frame size when the video metadata is unusable.
_PLACEHOLDER_SIZE = (640, 480)


def _safe_name(value: str) -> str:
    """Filesystem-safe token that still contains the original id."""
    cleaned = "".join(
        char if (char.isalnum() or char in {"-", "_", "."}) else "_" for char in value
    ).strip("._")
    return cleaned or "segment"


class _VideoReader:
    """Thin, tolerant ``cv2.VideoCapture`` wrapper that can seek/read frames."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")
        self.fps: float = 25.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self._cap: Any = None
        self._next_index: int = -1
        self._open()

    def _open(self) -> None:
        self._release_capture()
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise ValueError(
                f"cannot open video file (missing codec or corrupt file): {self.path}"
            )
        self._cap = capture
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if np.isfinite(fps) and fps > 1e-6:
            self.fps = fps
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count > 0:
            self.frame_count = count
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width > 0:
            self.width = width
        if height > 0:
            self.height = height
        self._next_index = 0

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001 - release must never raise
                pass
            self._cap = None

    def release(self) -> None:
        self._release_capture()

    def __enter__(self) -> "_VideoReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    def clamp_index(self, index: int) -> int:
        index = max(0, int(index))
        if self.frame_count > 0:
            index = min(index, self.frame_count - 1)
        return index

    def index_for_time(self, time_sec: float) -> int:
        return self.clamp_index(int(round(max(0.0, float(time_sec)) * self.fps)))

    def read_at(self, index: int) -> np.ndarray | None:
        """Read one frame by absolute index; ``None`` when the frame is lost."""
        index = self.clamp_index(index)
        # Fast path: sequential reads (the common case while sampling).
        if self._cap is not None and index == self._next_index:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self._next_index = index + 1
                return frame
        frame = self._seek_read(index)
        if frame is not None:
            return frame
        return self._sequential_read(index)

    def _seek_read(self, index: int) -> np.ndarray | None:
        try:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._cap.read()
        except Exception:  # noqa: BLE001 - fall back to sequential read
            return None
        if ok and frame is not None:
            self._next_index = index + 1
            return frame
        return None

    def _sequential_read(self, index: int) -> np.ndarray | None:
        try:
            self._open()
            frame = None
            for _ in range(index + 1):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self._release_capture()
                    return None
            self._next_index = index + 1
            return frame
        except Exception:  # noqa: BLE001 - degrade to placeholder frame
            self._release_capture()
            return None


def _sample_indices(
    start_sec: float,
    end_sec: float,
    fps: float,
    frame_count: int,
    sample_fps: float,
) -> list[int]:
    """Picked frame indices covering ``[start_sec, end_sec]``."""
    if frame_count > 0:
        last = frame_count - 1
    else:
        last = int(round(max(end_sec, 0.0) * fps)) or 1
    start_index = max(0, min(int(round(start_sec * fps)), last))
    end_index = max(0, min(int(round(end_sec * fps)), last))
    if end_index < start_index:
        end_index = start_index

    step = max(1, int(round(fps / max(sample_fps, 1e-3))))
    indices = list(range(start_index, end_index + 1, step))
    if not indices or indices[-1] != end_index:
        indices.append(end_index)

    if len(indices) > MAX_SAMPLES_PER_SEGMENT:
        positions = np.linspace(0, len(indices) - 1, MAX_SAMPLES_PER_SEGMENT)
        indices = sorted({indices[int(round(position))] for position in positions})
    return indices


def _motion_energies(reader: _VideoReader, indices: Sequence[int]) -> list[float]:
    """Mean absolute frame difference between consecutive sampled frames."""
    energies = [0.0] * len(indices)
    previous: np.ndarray | None = None
    for position, index in enumerate(indices):
        frame = reader.read_at(index)
        if frame is None:
            previous = None
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, _MOTION_SIZE, interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32) / 255.0
        if previous is not None:
            energies[position] = float(np.mean(np.abs(small - previous)))
        previous = small
    return energies


def _select_phases(
    indices: Sequence[int], energies: Sequence[float], label: str
) -> list[tuple[str, int]]:
    """Choose onset / peak / offset frame indices with distinct frames."""
    if not indices:
        return []
    if len(indices) == 1:
        return [("single", indices[0])]

    count = len(indices)
    if count == 2:
        return [("onset", indices[0]), ("offset", indices[1])]

    interior = list(range(1, count - 1))
    if label == "rest":
        # For rest the "peak" is the most stable moment, approximated by the
        # middle sample; the onset/offset frames still document segment edges.
        peak_position = interior[len(interior) // 2]
    else:
        peak_position = max(interior, key=lambda position: energies[position])
        if energies[peak_position] <= _MIN_MOTION:
            peak_position = interior[len(interior) // 2]

    return [
        ("onset", indices[0]),
        ("peak", indices[peak_position]),
        ("offset", indices[count - 1]),
    ]


def _placeholder_frame(width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        width, height = _PLACEHOLDER_SIZE
    frame = np.full((height, width, 3), 32, dtype=np.uint8)
    cv2.putText(
        frame,
        "FRAME UNAVAILABLE",
        (max(8, width // 2 - 90), max(20, height // 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
        lineType=cv2.LINE_AA,
    )
    return frame


def _write_image(image: np.ndarray, path: Path, quality: int) -> Path:
    """Write a JPEG with ``imencode`` (unicode-safe on Windows) and verify it."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    success, buffer = cv2.imencode(".jpg", image, params)
    if not success:
        raise RuntimeError(f"failed to encode JPEG for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"failed to write evidence image: {path}")
    return path


def _detect_safe(landmarker: Landmarker, frame: np.ndarray) -> LandmarkResult:
    """Run the landmarker, converting any failure into a "no face" result."""
    try:
        result = landmarker.detect(frame)
    except Exception as exc:  # noqa: BLE001 - detection must never crash T4
        return LandmarkResult(
            None, 0.0, "error", f"detect_failed={type(exc).__name__}: {exc}"
        )
    backend = getattr(landmarker, "backend", getattr(result, "backend", "unknown"))
    if result is None:
        return LandmarkResult(None, 0.0, str(backend), "no_result")
    points = result.points
    if points is None:
        return LandmarkResult(None, 0.0, str(backend), result.note or "no face")
    if hasattr(points, "shape"):
        array = np.asarray(points, dtype=float)
        if array.ndim != 2 or array.shape[1] < 2 or array.shape[0] < 2:
            return LandmarkResult(
                None,
                0.0,
                str(backend),
                f"invalid_landmarks_shape={array.shape}",
            )
        points = array[:, :2].copy()
    quality = float(result.quality)
    if not np.isfinite(quality):
        quality = 0.0
    return LandmarkResult(
        points,
        min(1.0, max(0.0, quality)),
        str(backend),
        result.note or "",
    )


def _build_evidence(
    *,
    reader: _VideoReader,
    segment: Segment,
    phase: str,
    frame_index: int,
    frame_dir: Path,
    landmarker: Landmarker,
    jpeg_quality: int,
    draw_overlays: bool,
) -> Evidence:
    segment_id = str(getattr(segment, "segment_id", "") or "segment")
    label = str(getattr(segment, "label", "rest") or "rest")
    safe_id = _safe_name(segment_id)

    frame = reader.read_at(frame_index)
    frame_failed = frame is None
    if frame is None:
        frame = _placeholder_frame(reader.width, reader.height)

    time_sec = frame_index / reader.fps if reader.fps > 0 else 0.0
    result = _detect_safe(landmarker, frame)
    measurements: list[Measurement] = []
    geometry_note = ""
    if result.points is not None:
        try:
            measurements = face_measurements(result.points, quality=result.quality)
        except Exception as exc:  # noqa: BLE001 - geometry must never crash T4
            measurements = []
            geometry_note = f"geometry_failed={type(exc).__name__}"

    quality = 0.0
    usable_measurements = [
        measurement
        for measurement in measurements
        if measurement.value is not None
        and measurement.name.endswith(("_left", "_right", "_delta"))
    ]
    if usable_measurements:
        quality = float(result.quality)
    landmark_count = 0
    if result.points is not None:
        landmark_count = len(result.points)

    note_parts = [
        f"phase={phase}",
        f"label={label}",
        f"quality={quality:.2f}",
        f"landmarker={result.backend}",
        f"landmarks={landmark_count}",
    ]
    if not measurements:
        note_parts.append("no_face")
    elif not usable_measurements:
        note_parts.append("no_usable_measurements")
    if frame_failed:
        note_parts.append("frame_read_failed")
    if result.note:
        note_parts.append(f"reason={result.note}")
    if geometry_note:
        note_parts.append(geometry_note)
    note = "; ".join(note_parts)

    keyframe_path = frame_dir / safe_id / f"{safe_id}__{phase}_keyframe.jpg"
    overlay_path = frame_dir / safe_id / f"{safe_id}__{phase}_overlay.jpg"

    _write_image(frame, keyframe_path, jpeg_quality)

    if draw_overlays:
        subtitle = (
            f"quality={quality:.2f} landmarks={landmark_count} "
            f"backend={result.backend}"
        )
        overlay = draw_overlay(
            frame,
            result.points,
            measurements,
            title=f"{segment_id} | {label} | {phase} | t={time_sec:.2f}s",
            subtitle=subtitle,
        )
        _write_image(overlay, overlay_path, jpeg_quality)

    return Evidence(
        evidence_id=f"ev-{safe_id}-{phase}",
        segment_id=segment_id,
        time_sec=round(float(time_sec), 4),
        keyframe_path=str(keyframe_path),
        overlay_path=str(overlay_path) if draw_overlays else None,
        measurements=measurements,
        note=note,
    )


def _clamp_segment_times(
    segment: Segment, duration_sec: float | None, fps: float
) -> tuple[float, float]:
    start = float(getattr(segment, "start_sec", 0.0) or 0.0)
    end = float(getattr(segment, "end_sec", start) or start)
    if not np.isfinite(start):
        start = 0.0
    if not np.isfinite(end):
        end = start
    if end < start:
        start, end = end, start
    start = max(0.0, start)
    if duration_sec is not None and duration_sec > 0:
        start = min(start, duration_sec)
        end = min(max(end, start), duration_sec)
    if end <= start:
        step = 1.0 / fps if fps > 0 else 1.0 / 25.0
        end = start + step
        if duration_sec is not None and duration_sec > 0:
            end = min(end, duration_sec)
    return start, end


def _measure_segment(
    reader: _VideoReader,
    segment: Segment,
    frame_dir: Path,
    landmarker: Landmarker,
    *,
    sample_fps: float,
    jpeg_quality: int,
    draw_overlays: bool,
) -> list[Evidence]:
    label = str(getattr(segment, "label", "rest") or "rest")
    duration = (
        reader.frame_count / reader.fps
        if reader.frame_count > 0 and reader.fps > 0
        else None
    )
    start_sec, end_sec = _clamp_segment_times(segment, duration, reader.fps)
    indices = _sample_indices(
        start_sec, end_sec, reader.fps, reader.frame_count, sample_fps
    )
    if not indices:
        indices = [reader.index_for_time(start_sec)]
    energies = _motion_energies(reader, indices)
    phases = _select_phases(indices, energies, label)
    return [
        _build_evidence(
            reader=reader,
            segment=segment,
            phase=phase,
            frame_index=index,
            frame_dir=frame_dir,
            landmarker=landmarker,
            jpeg_quality=jpeg_quality,
            draw_overlays=draw_overlays,
        )
        for phase, index in phases
    ]


def measure_segments(
    video_path: str | Path,
    segments: Iterable[Segment],
    out_dir: str | Path,
    *,
    landmarker: Landmarker | None = None,
    model_path: str | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    draw_overlays: bool = True,
) -> list[Evidence]:
    """Generate keyframes, overlays and measurements for every segment.

    Parameters
    ----------
    video_path:
        Input video.  Raises :class:`FileNotFoundError` when missing and
        :class:`ValueError` when it exists but cannot be opened/decoded.
    segments:
        The T3 segments to measure (``fp.core.models.Segment``); each one
        yields at least one :class:`Evidence`.
    out_dir:
        Output directory; evidence images go to ``out_dir/evidence/<segment_id>/``.
    landmarker:
        Optional injectable detector implementing :class:`Landmarker`
        (tests use :class:`FunctionLandmarker`).  When omitted,
        :func:`resolve_landmarker` picks a backend; with no model configured it
        returns a "no face" backend so the pipeline still runs.
    model_path:
        Optional local MediaPipe ``face_landmarker.task`` path.
    sample_fps:
        Frames per second sampled inside a segment to find the peak.
    jpeg_quality:
        JPEG quality for keyframes / overlays.
    draw_overlays:
        Set to ``False`` to skip the overlay image (keyframes are always
        written).

    Returns
    -------
    list[Evidence]
        Ordered per segment and per phase (onset / peak / offset), each with an
        existing ``keyframe_path`` (and ``overlay_path`` when enabled).
    """
    output_dir = Path(out_dir)
    frame_dir = output_dir / "evidence"
    owns_landmarker = landmarker is None
    active_landmarker = resolve_landmarker(landmarker, model_path=model_path)

    reader = _VideoReader(video_path)
    evidences: list[Evidence] = []
    try:
        for segment in segments or []:
            evidences.extend(
                _measure_segment(
                    reader,
                    segment,
                    frame_dir,
                    active_landmarker,
                    sample_fps=sample_fps,
                    jpeg_quality=jpeg_quality,
                    draw_overlays=draw_overlays,
                )
            )
    finally:
        reader.release()
        if owns_landmarker:
            try:
                active_landmarker.close()
            except Exception:  # noqa: BLE001 - cleanup must never raise
                pass
    return evidences
