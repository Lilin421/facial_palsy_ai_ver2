"""FFmpeg clip export and keyframe extraction for reviewed action candidates.

Each :class:`ActionCandidate` becomes one re-encoded mp4 named
``<action>_<attempt>.mp4`` (attempt is 1-based, e.g. ``big_smile_01.mp4``) plus
onset/peak/offset JPEG keyframes under ``frames/<candidate_id>/``.

The exported clip is padded by :data:`CLIP_PADDING_SEC` on both sides so the
reviewer / VLM sees ~0.4 s of context before onset and after offset; ffmpeg
clamps the padding at the video boundaries.  When ffmpeg is unavailable or
fails, a small OpenCV re-encode fallback keeps the pipeline usable and records
the downgrade in ``notes`` instead of raising.  Export failures never abort the
batch: the candidate is returned with ``clip_path=None`` and an explanatory
note.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from .models import ActionCandidate

__all__ = [
    "CLIP_PADDING_SEC",
    "KEYFRAME_PHASES",
    "export_clips",
]

#: Context added before onset and after offset for the exported clip.
CLIP_PADDING_SEC = 0.4

#: Phases exported as evidence keyframes.
KEYFRAME_PHASES: tuple[str, ...] = ("onset", "peak", "offset")

#: Upper bound for a single ffmpeg invocation.
FFMPEG_TIMEOUT_SEC = 180


def _ffmpeg_executable() -> str | None:
    """Return the ffmpeg binary to use, or ``None`` when unavailable.

    ``FP_FFMPEG`` overrides PATH lookup for non-standard installs/tests.
    """
    override = os.environ.get("FP_FFMPEG", "").strip()
    if override:
        return override
    return shutil.which("ffmpeg")


def _probe_video(video_path: Path) -> tuple[float | None, float | None]:
    """Return ``(duration_sec, native_fps)`` via OpenCV when possible."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - environment-dependent
        return None, None
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return None, None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    finally:
        capture.release()
    duration = frame_count / fps if fps > 0 and frame_count > 0 else None
    return duration, (fps if fps > 0 else None)


def _run_ffmpeg(args: list[str]) -> tuple[bool, str]:
    """Run ffmpeg quietly; return ``(ok, stderr_excerpt)``."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if completed.returncode != 0:
        return False, (completed.stderr or "").strip()[:400]
    return True, ""


def _padded_bounds(
    candidate: ActionCandidate,
    duration_sec: float | None,
) -> tuple[float, float]:
    start = max(0.0, float(candidate.start_sec) - CLIP_PADDING_SEC)
    end = float(candidate.end_sec) + CLIP_PADDING_SEC
    if duration_sec is not None:
        start = min(start, max(0.0, duration_sec - 0.05))
        end = min(end, duration_sec)
    return start, end


def _export_with_ffmpeg(
    ffmpeg: str,
    video_path: Path,
    start: float,
    end: float,
    target: Path,
) -> tuple[bool, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{max(0.0, end - start):.3f}",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    ok, error = _run_ffmpeg(args)
    if not ok or not target.is_file() or target.stat().st_size == 0:
        return False, error or "ffmpeg produced no output"
    return True, ""


def _export_with_cv2(
    video_path: Path,
    start: float,
    end: float,
    target: Path,
) -> tuple[bool, str]:
    """Tiny OpenCV re-encode fallback used only when ffmpeg is unusable."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - environment-dependent
        return False, "opencv-python is unavailable"
    target.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return False, f"cannot open video: {video_path}"
    writer = None
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start) * 1000.0)
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 0:
            native_fps = 25.0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            position_sec = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if position_sec > end + 1e-6:
                break
            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(target), fourcc, native_fps, (width, height)
                )
                if not writer.isOpened():
                    writer = None
                    return False, "OpenCV VideoWriter could not create the clip"
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
        capture.release()
    if not target.is_file() or target.stat().st_size == 0:
        return False, "OpenCV produced no output"
    return True, ""


def _extract_keyframe(
    ffmpeg: str | None,
    video_path: Path,
    time_sec: float,
    target: Path,
) -> bool:
    """Write one JPEG at *time_sec*; ffmpeg first, OpenCV fallback."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg is not None:
        ok, _ = _run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, time_sec):.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(target),
            ]
        )
        if ok and target.is_file() and target.stat().st_size > 0:
            return True
    try:
        import cv2
    except ImportError:  # pragma: no cover - environment-dependent
        return False
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return False
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            return False
        return bool(cv2.imwrite(str(target), frame))
    finally:
        capture.release()


def _keyframe_times(
    candidate: ActionCandidate,
    duration_sec: float | None,
    native_fps: float | None,
) -> dict[str, float]:
    """Onset / peak / offset times for the evidence frames."""
    start = float(candidate.start_sec)
    end = float(candidate.end_sec)
    peak = candidate.feature_summary.get("peak_time_sec")
    peak_time = float(peak) if peak is not None else (start + end) / 2.0
    peak_time = min(max(peak_time, start), end)
    times = {"onset": start, "peak": peak_time, "offset": end}
    limit = None
    if duration_sec is not None:
        limit = max(0.0, duration_sec - (1.0 / native_fps if native_fps else 0.05))
    if limit is not None:
        times = {phase: min(value, limit) for phase, value in times.items()}
    # Nudge onset off a frame boundary so the seek lands on an existing frame.
    times["onset"] = max(0.0, times["onset"] + 0.02)
    return times


def export_clips(
    video: str | Path,
    candidates: list[ActionCandidate],
    out_dir: str | Path,
) -> list[ActionCandidate]:
    """Export padded, re-encoded clips and keyframes for *candidates*.

    Parameters
    ----------
    video:
        Source examination video (read-only; never modified).
    candidates:
        Candidates to export; ``clip_path``/``keyframes`` are filled in the
        returned copies.
    out_dir:
        Run output directory. Clips go to ``<out_dir>/clips/`` and keyframes to
        ``<out_dir>/frames/<candidate_id>/``.

    Returns
    -------
    list[ActionCandidate]
        New candidate objects (the inputs are not mutated).  On failure the
        candidate keeps ``clip_path=None`` and ``notes`` explains why; other
        candidates are still exported.
    """
    video_path = Path(video).resolve()
    out = Path(out_dir)
    clips_dir = out / "clips"
    frames_root = out / "frames"
    clips_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_executable()
    duration, native_fps = _probe_video(video_path)

    exported: list[ActionCandidate] = []
    used_names: set[str] = set()
    for candidate in candidates:
        notes = candidate.notes
        base_name = f"{candidate.action}_{candidate.attempt_index + 1:02d}"
        clip_name = f"{base_name}.mp4"
        suffix = 1
        while clip_name in used_names:
            suffix += 1
            clip_name = f"{base_name}_r{suffix}.mp4"
        used_names.add(clip_name)

        start, end = _padded_bounds(candidate, duration)
        clip_target = clips_dir / clip_name
        clip_path: str | None = None
        clip_ok = False
        reasons: list[str] = []
        if end > start:
            if ffmpeg is not None:
                clip_ok, error = _export_with_ffmpeg(
                    ffmpeg, video_path, start, end, clip_target
                )
                if not clip_ok:
                    reasons.append(f"ffmpeg clip export failed: {error}")
            else:
                reasons.append("ffmpeg unavailable")
            if not clip_ok:
                clip_ok, error = _export_with_cv2(video_path, start, end, clip_target)
                if clip_ok:
                    reasons = ["ffmpeg unavailable/failed; used OpenCV re-encode"]
                else:
                    reasons.append(f"OpenCV clip export failed: {error}")
        else:
            reasons.append(
                f"invalid padded clip bounds ({start:.2f}-{end:.2f}); candidate not exported"
            )
        if clip_ok:
            clip_path = str(clip_target)
            if reasons:
                notes = _combine_notes(notes, "; ".join(reasons))
        else:
            notes = _combine_notes(notes, "; ".join(reasons) or "clip export failed")

        keyframes: list[str] = []
        if clip_ok:
            frame_dir = frames_root / candidate.candidate_id
            times = _keyframe_times(candidate, duration, native_fps)
            for phase in KEYFRAME_PHASES:
                target = frame_dir / f"{phase}.jpg"
                if _extract_keyframe(ffmpeg, video_path, times[phase], target):
                    keyframes.append(str(target))
            if len(keyframes) < len(KEYFRAME_PHASES):
                notes = _combine_notes(
                    notes,
                    f"only {len(keyframes)}/{len(KEYFRAME_PHASES)} keyframes extracted",
                )

        exported.append(
            replace(candidate, clip_path=clip_path, keyframes=keyframes, notes=notes)
        )
    return exported


def _combine_notes(existing: str, addition: str) -> str:
    if not addition:
        return existing
    return f"{existing}; {addition}" if existing else addition
