"""Minimal evidence builder for the T7 smoke pipeline.

T4 (MediaPipe measurements) is intentionally skipped for this sprint.  This
module still guarantees that every located segment has a real keyframe on
disk, so the UI / JSON can link a score back to a frame.  It is deliberately
small and dependency-light (OpenCV + numpy only) and never needs a face model.

If T4 is re-enabled later, ``fp.measure.measure_segments`` can replace this
function without changing the pipeline contract: both return ``list[Evidence]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from fp.core.models import Evidence, Segment


def _safe_name(value: str) -> str:
    cleaned = "".join(
        char if (char.isalnum() or char in {"-", "_", "."}) else "_"
        for char in value
    ).strip("._")
    return cleaned or "segment"


def _placeholder(width: int = 640, height: int = 480) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        "NO FRAME DECODED",
        (20, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def _write_jpeg(path: Path, frame: np.ndarray, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"could not encode keyframe JPEG: {path}")
    path.write_bytes(encoded.tobytes())


def build_evidence(
    video_path: str | Path,
    segments: Sequence[Segment],
    out_dir: str | Path,
) -> list[Evidence]:
    """Write one peak keyframe per segment and return :class:`Evidence` objects.

    A missing/unreadable frame is not fatal: a placeholder image is written so
    the evidence link still resolves.  ``measurements`` stays empty until T4 is
    re-enabled; the note records that fact explicitly.
    """
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"video not found: {video}")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    if width <= 0:
        width = 640
    if height <= 0:
        height = 480

    evidence: list[Evidence] = []
    try:
        for index, segment in enumerate(segments):
            peak = max(segment.start_sec, min(segment.end_sec, (segment.start_sec + segment.end_sec) / 2.0))
            frame = None
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_POS_MSEC, peak * 1000.0)
                ok, candidate = capture.read()
                if ok and candidate is not None:
                    frame = candidate
            if frame is None:
                frame = _placeholder(width, height)

            seg_name = _safe_name(segment.segment_id or f"seg-{index}")
            keyframe = root / seg_name / f"{seg_name}__peak.jpg"
            _write_jpeg(keyframe, frame)

            evidence.append(
                Evidence(
                    evidence_id=f"{seg_name}-peak",
                    segment_id=segment.segment_id,
                    time_sec=round(float(peak), 3),
                    keyframe_path=str(keyframe),
                    overlay_path=None,
                    measurements=[],
                    note=(
                        "smoke-test keyframe; T4 landmark measurements skipped "
                        f"(label={segment.label}, fps={fps:.2f})"
                    ),
                )
            )
    finally:
        capture.release()

    return evidence
