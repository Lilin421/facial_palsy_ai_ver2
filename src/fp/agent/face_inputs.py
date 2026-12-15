"""Build compact face-cropped inputs for VLM analysis (token optimization).

The review clips stay full-frame.  For analysis we crop a square around the
patient's face plus the neck (so platysma remains visible) and downscale to
448x448.  This cuts visual tokens substantially while preserving the structures
the action skills need.  If no reliable face box exists, the full frame is
letterboxed instead.

The original manifest is never modified; a separate ``model_manifest.json``
points at the cropped inputs.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2

from .models import ActionCandidate, LandmarkFrame, ReviewManifest

__all__ = ["compute_face_bboxes", "build_model_manifest", "build_model_inputs"]

SIZE = 448


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def _frame_points(landmarks: list[LandmarkFrame], start: float, end: float) -> list[list[float]]:
    points: list[list[float]] = []
    for frame in landmarks:
        if start <= frame.time_sec <= end and frame.points:
            points.extend(frame.points)
    if not points:
        for frame in landmarks:
            if frame.points:
                points.extend(frame.points)
    return points


def compute_face_bboxes(
    landmarks: list[LandmarkFrame],
    candidates: list[ActionCandidate],
    video_width: int,
    video_height: int,
) -> dict[str, dict[str, int]]:
    """Compute one crop box per candidate from the candidate's landmark frames."""
    boxes: dict[str, dict[str, int]] = {}
    for candidate in candidates:
        # Platysma is a neck action: keep the full frame so neck bands remain
        # visible.  Face cropping is used for the other actions.
        if candidate.action == "platysma":
            continue
        points = _frame_points(landmarks, candidate.start_sec, candidate.end_sec)
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x0, x1 = _quantile(xs, 0.05), _quantile(xs, 0.95)
        y0, y1 = _quantile(ys, 0.05), _quantile(ys, 0.95)
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        # Include forehead and the neck: neck is required for platysma and for
        # oro-ocular/neck synkinesis.  Platysma gets the largest lower margin.
        bottom_factor = 0.90 if candidate.action == "platysma" else 0.55
        top = y0 - 0.18 * h
        bottom = y1 + bottom_factor * h
        side = max(w * 1.35, h * 1.55, bottom - top)
        side = min(side, float(min(video_width, video_height)))
        cx = (x0 + x1) / 2
        cy = (top + bottom) / 2
        x = max(0.0, min(float(video_width) - side, cx - side / 2))
        y = max(0.0, min(float(video_height) - side, cy - side / 2))
        boxes[candidate.candidate_id] = {
            "x": int(round(x)),
            "y": int(round(y)),
            "w": int(round(side)),
            "h": int(round(side)),
        }
    return boxes


def _crop_video(source: Path, target: Path, box: dict[str, int] | None, size: int = SIZE) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if box is not None:
        vf = f"crop={box['w']}:{box['h']}:{box['x']}:{box['y']},scale={size}:{size}"
    else:
        vf = f"scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and target.is_file() and target.stat().st_size > 0


def _crop_image(source: Path, target: Path, box: dict[str, int] | None, size: int = SIZE) -> bool:
    image = cv2.imread(str(source))
    if image is None:
        return False
    if box is not None:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        crop = image[y : y + h, x : x + w]
        if crop.size == 0:
            return False
        image = cv2.resize(crop, (size, size))
    else:
        image = cv2.resize(image, (size, size))
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return False
    target.write_bytes(buffer.tobytes())
    return True


def build_model_manifest(
    video: str | Path,
    manifest: ReviewManifest,
    bboxes: dict[str, dict[str, int]],
    out_dir: str | Path,
    *,
    size: int = SIZE,
) -> tuple[ReviewManifest, dict[str, Any]]:
    """Create ``model_manifest.json`` and cropped clip/keyframe inputs."""
    root = Path(out_dir)
    mapping: dict[str, Any] = {}
    candidates: list[ActionCandidate] = []
    for candidate in manifest.candidates:
        original_clip = Path(candidate.clip_path or "")
        if not original_clip.is_file():
            # Try relative to the run directory (manifests may be run-relative).
            original_clip = root / original_clip
        box = bboxes.get(candidate.candidate_id)
        clip_target = root / "model_inputs" / "clips" / f"{candidate.action}_{candidate.attempt_index + 1:02d}.mp4"
        if candidate.action == "platysma" and original_clip.is_file():
            # Full frame for neck; keep the original frames (do not downscale).
            candidates.append(
                replace(candidate, notes=(candidate.notes + " | model input: full frame (platysma/neck)").strip())
            )
            mapping[candidate.candidate_id] = {
                "original_clip": str(original_clip),
                "model_clip": str(original_clip),
                "bbox": None,
                "cropped": False,
                "reason": "platysma/neck requires full frame",
            }
            continue
        ok = original_clip.is_file() and _crop_video(original_clip, clip_target, box, size)
        keyframes: list[str] = []
        for index, raw in enumerate(candidate.keyframes or []):
            source = Path(raw)
            if not source.is_file():
                source = root / source
            target = root / "model_inputs" / "frames" / candidate.candidate_id / f"{index:02d}.jpg"
            if source.is_file() and _crop_image(source, target, box, size):
                keyframes.append(str(target))
        if ok:
            candidates.append(
                replace(
                    candidate,
                    clip_path=str(clip_target),
                    keyframes=keyframes or list(candidate.keyframes or []),
                    notes=(candidate.notes + " | model input: face crop 448").strip(),
                )
            )
            mapping[candidate.candidate_id] = {
                "original_clip": str(original_clip),
                "model_clip": str(clip_target),
                "bbox": box,
                "cropped": True,
            }
        else:
            # Fail open: use the original full-frame clip, never drop a clip.
            candidates.append(replace(candidate, notes=(candidate.notes + " | model input: original full frame (crop failed)").strip()))
            mapping[candidate.candidate_id] = {
                "original_clip": str(original_clip),
                "model_clip": str(original_clip),
                "bbox": box,
                "cropped": False,
            }
    model_manifest = ReviewManifest(
        video=manifest.video,
        duration_sec=manifest.duration_sec,
        candidates=candidates,
        status=manifest.status,
        reviewer=manifest.reviewer,
        reviewed_at=manifest.reviewed_at,
        created_at=manifest.created_at,
        notes=list(manifest.notes) + [f"model inputs: face crop {size}x{size} (original clips stay full-frame)"],
    )
    (root / "model_inputs.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_manifest, mapping


def build_model_inputs(
    video: str | Path,
    manifest: ReviewManifest,
    bboxes: dict[str, dict[str, int]],
    out_dir: str | Path,
    *,
    size: int = SIZE,
) -> tuple[ReviewManifest, dict[str, Any]]:
    """Alias with a clearer name for workflow callers."""
    return build_model_manifest(video, manifest, bboxes, out_dir, size=size)
