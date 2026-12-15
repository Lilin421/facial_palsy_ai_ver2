"""Tests for T2 video ingest + QC (:mod:`fp.ingest`).

Standard library ``unittest`` only -- pytest is not installed in this env::

    python -m unittest discover -s tests -p "test_ingest.py" -v

All synthetic media is generated with OpenCV inside the workspace under
``tests/_tmp_artifacts_ingest`` (``Path.mkdir``; the restricted Windows
sandbox cannot write to ``tempfile``-created directories).  The generated
clips deliberately contain **no real face**: the ingest layer must degrade
gracefully (``no_face_detected`` warning, never a crash), which is exactly what
the smoke-test pipeline needs.
"""

from __future__ import annotations

import array
import json
import math
import shutil
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from unittest import mock

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from fp.core.models import QcReport, VideoMeta  # noqa: E402
from fp.ingest import (  # noqa: E402
    IngestError,
    VideoNotFoundError,
    VideoProbeError,
    extract_audio,
    has_audio_stream,
    probe_video,
    run_qc,
    sample_frames,
)
from fp.ingest.qc import QC_METRIC_KEYS  # noqa: E402

_ARTIFACTS = Path(__file__).resolve().parent / "_tmp_artifacts_ingest"
_WIDTH = 320
_HEIGHT = 240
_FPS = 10.0
_FRAMES = 40  # 4.0 s at 10 fps: passes the "too_short" hard-fail, hits "short_video" warn
_AUDIO_TONE_SEC = 4.0

_FIXTURES: dict[str, Path | None] | None = None


# ---------------------------------------------------------------------------
# synthetic media helpers
# ---------------------------------------------------------------------------


def _moving_frame(index: int) -> np.ndarray:
    """Deterministic noisy frame; consecutive frames differ (not frozen)."""
    rng = np.random.default_rng(index)
    return rng.integers(30, 220, (_HEIGHT, _WIDTH, 3), dtype=np.uint8)


def _static_frame(_index: int) -> np.ndarray:
    """Constant grey frame -> flat, frozen, no face."""
    return np.full((_HEIGHT, _WIDTH, 3), 120, dtype=np.uint8)


def _write_video(
    path: Path,
    frame_factory,
    frame_count: int = _FRAMES,
    fps: float = _FPS,
) -> Path:
    """Encode a synthetic mp4 with OpenCV's ``mp4v`` writer."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (_WIDTH, _HEIGHT)
    )
    if not writer.isOpened():
        raise unittest.SkipTest("cv2.VideoWriter could not open an mp4v encoder")
    try:
        for index in range(frame_count):
            writer.write(frame_factory(index))
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise unittest.SkipTest("cv2.VideoWriter produced no mp4 output")
    return path


def _write_tone(path: Path, duration_sec: float = _AUDIO_TONE_SEC) -> Path:
    """Write a 440 Hz mono 16-bit WAV using only the stdlib ``wave`` module."""
    sample_rate = 16000
    sample_count = int(duration_sec * sample_rate)
    samples = array.array(
        "h",
        (
            int(12000.0 * math.sin(2.0 * math.pi * 440.0 * index / sample_rate))
            for index in range(sample_count)
        ),
    )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


def _mux_audio(video_path: Path, wav_path: Path, out_path: Path) -> Path | None:
    """Remux the tone into the video with ffmpeg; ``None`` when unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(wav_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 or not out_path.is_file():
        return None
    return out_path


def _fixtures() -> dict[str, Path | None]:
    """Create the shared synthetic clips once per test module."""
    global _FIXTURES
    if _FIXTURES is not None:
        return _FIXTURES
    _ARTIFACTS.mkdir(parents=True, exist_ok=True)
    moving = _write_video(_ARTIFACTS / "moving_no_audio.mp4", _moving_frame)
    static = _write_video(_ARTIFACTS / "static_no_audio.mp4", _static_frame)
    tone = _write_tone(_ARTIFACTS / "tone.wav")
    with_audio = _mux_audio(moving, tone, _ARTIFACTS / "moving_with_audio.mp4")
    _FIXTURES = {
        "moving": moving,
        "static": static,
        "tone": tone,
        "with_audio": with_audio,
    }
    return _FIXTURES


def tearDownModule() -> None:
    shutil.rmtree(_ARTIFACTS, ignore_errors=True)


# ---------------------------------------------------------------------------
# probe_video
# ---------------------------------------------------------------------------


class ProbeVideoTests(unittest.TestCase):
    def test_probe_returns_video_meta(self) -> None:
        meta = probe_video(_fixtures()["moving"])
        self.assertIsInstance(meta, VideoMeta)
        self.assertEqual(meta.video_id, "moving_no_audio")
        self.assertEqual(meta.width, _WIDTH)
        self.assertEqual(meta.height, _HEIGHT)
        self.assertAlmostEqual(meta.fps, _FPS, delta=0.1)
        self.assertAlmostEqual(meta.duration_sec, _FRAMES / _FPS, delta=0.2)
        self.assertFalse(meta.has_audio)
        self.assertTrue(Path(meta.path).is_file())
        self.assertTrue(Path(meta.path).is_absolute())

    def test_probe_meta_is_json_serialisable(self) -> None:
        payload = probe_video(_fixtures()["moving"]).to_dict()
        self.assertEqual(payload["video_id"], "moving_no_audio")
        json.dumps(payload)  # must not raise

    def test_probe_custom_video_id(self) -> None:
        meta = probe_video(_fixtures()["moving"], video_id="vid_0001")
        self.assertEqual(meta.video_id, "vid_0001")

    def test_probe_missing_file_raises_clear_error(self) -> None:
        missing = _ARTIFACTS / "does_not_exist.mp4"
        with self.assertRaises(VideoNotFoundError) as context:
            probe_video(missing)
        self.assertIn("does_not_exist.mp4", str(context.exception))
        self.assertIsInstance(context.exception, FileNotFoundError)
        self.assertIsInstance(context.exception, IngestError)

    def test_probe_garbage_file_raises(self) -> None:
        garbage = _ARTIFACTS / "garbage.mp4"
        garbage.write_bytes(b"this is not a video container")
        with self.assertRaises(VideoProbeError):
            probe_video(garbage)

    def test_probe_opencv_fallback_without_ffprobe(self) -> None:
        with mock.patch("fp.ingest.probe._ffprobe_executable", return_value=None):
            meta = probe_video(_fixtures()["moving"])
        self.assertEqual(meta.width, _WIDTH)
        self.assertEqual(meta.height, _HEIGHT)
        self.assertAlmostEqual(meta.fps, _FPS, delta=0.1)
        self.assertAlmostEqual(meta.duration_sec, _FRAMES / _FPS, delta=0.2)

    def test_probe_detects_audio_track(self) -> None:
        with_audio = _fixtures()["with_audio"]
        if with_audio is None:
            self.skipTest("ffmpeg not available to mux a synthetic audio track")
        meta = probe_video(with_audio)
        self.assertTrue(meta.has_audio)
        self.assertAlmostEqual(meta.duration_sec, _FRAMES / _FPS, delta=0.3)


# ---------------------------------------------------------------------------
# sample_frames
# ---------------------------------------------------------------------------


class SampleFramesTests(unittest.TestCase):
    def test_sample_frames_shape_time_and_order(self) -> None:
        frames = sample_frames(_fixtures()["moving"], fps=2.0, max_frames=4)
        self.assertEqual(len(frames), 4)
        times = [time_sec for time_sec, _ in frames]
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], 0.0, delta=1e-6)
        self.assertAlmostEqual(times[-1], (_FRAMES - 1) / _FPS, delta=0.2)
        for time_sec, frame in frames:
            self.assertGreaterEqual(time_sec, 0.0)
            self.assertLessEqual(time_sec, _FRAMES / _FPS + 0.1)
            self.assertIsInstance(frame, np.ndarray)
            self.assertEqual(frame.shape, (_HEIGHT, _WIDTH, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_sample_frames_decodes_moving_content(self) -> None:
        frames = sample_frames(_fixtures()["moving"], fps=1.0, max_frames=4)
        self.assertFalse(np.array_equal(frames[0][1], frames[-1][1]))

    def test_sample_frames_respects_max_frames(self) -> None:
        frames = sample_frames(_fixtures()["moving"], fps=100.0, max_frames=3)
        self.assertEqual(len(frames), 3)

    def test_sample_frames_single_frame(self) -> None:
        frames = sample_frames(_fixtures()["moving"], fps=0.01, max_frames=2)
        self.assertEqual(len(frames), 1)
        self.assertAlmostEqual(frames[0][0], 0.0, delta=1e-6)

    def test_sample_frames_invalid_arguments(self) -> None:
        video = _fixtures()["moving"]
        with self.assertRaises(ValueError):
            sample_frames(video, fps=0.0, max_frames=4)
        with self.assertRaises(ValueError):
            sample_frames(video, fps=1.0, max_frames=0)

    def test_sample_frames_missing_file(self) -> None:
        with self.assertRaises(VideoNotFoundError):
            sample_frames(_ARTIFACTS / "nope.mp4", fps=1.0, max_frames=2)


# ---------------------------------------------------------------------------
# run_qc
# ---------------------------------------------------------------------------


class RunQcTests(unittest.TestCase):
    def _moving_meta(self) -> VideoMeta:
        return probe_video(_fixtures()["moving"])

    def test_qc_report_structure(self) -> None:
        report = run_qc(self._moving_meta())
        self.assertIsInstance(report, QcReport)
        self.assertIn(report.status, {"pass", "warn", "fail"})
        self.assertIsInstance(report.issues, list)
        for issue in report.issues:
            self.assertIsInstance(issue, str)
            self.assertTrue(issue)
        for key in QC_METRIC_KEYS:
            self.assertIn(key, report.metrics)
        for value in report.metrics.values():
            self.assertIsInstance(value, float)
        json.dumps(report.to_dict())  # must not raise

    def test_qc_no_face_degrades_without_crashing(self) -> None:
        report = run_qc(self._moving_meta())
        # Synthetic clip: 4 s long, no real face -> at least "short_video".
        self.assertIn("short_video", report.issues)
        self.assertIn(report.status, {"warn", "fail"})
        if report.metrics["face_count_max"] == 0:
            self.assertIn("no_face_detected", report.issues)
        self.assertNotIn("frame_freeze", report.issues)
        self.assertNotIn("video_unreadable", report.issues)

    def test_qc_static_video_flagged_as_frozen_and_blurry(self) -> None:
        report = run_qc(probe_video(_fixtures()["static"]))
        self.assertEqual(report.status, "fail")
        self.assertIn("frame_freeze", report.issues)
        self.assertIn("too_blurry", report.issues)
        self.assertGreaterEqual(report.metrics["freeze_ratio"], 0.9)

    def test_qc_missing_video_returns_fail_report(self) -> None:
        meta = VideoMeta(
            video_id="missing",
            path=str(_ARTIFACTS / "missing_video.mp4"),
            duration_sec=4.0,
            fps=_FPS,
            width=_WIDTH,
            height=_HEIGHT,
            has_audio=False,
        )
        report = run_qc(meta)  # must not raise
        self.assertEqual(report.status, "fail")
        self.assertIn("video_unreadable", report.issues)
        self.assertEqual(report.metrics["frames_sampled"], 0.0)

    def test_qc_no_audio_is_not_an_issue(self) -> None:
        report = run_qc(self._moving_meta())
        self.assertEqual(report.metrics["has_audio"], 0.0)
        self.assertFalse(any("audio" in issue for issue in report.issues))

    def test_qc_rejects_non_meta_argument(self) -> None:
        with self.assertRaises(TypeError):
            run_qc(str(_fixtures()["moving"]))  # type: ignore[arg-type]

    def test_qc_accepts_frame_budget_and_head_pose_toggle(self) -> None:
        report = run_qc(self._moving_meta(), max_frames=2, use_head_pose=False)
        self.assertEqual(report.metrics["frames_sampled"], 2.0)
        self.assertEqual(report.metrics["head_pose_estimated"], 0.0)


# ---------------------------------------------------------------------------
# extract_audio (optional capability)
# ---------------------------------------------------------------------------


class ExtractAudioTests(unittest.TestCase):
    def test_extract_audio_returns_none_without_audio_track(self) -> None:
        destination = _ARTIFACTS / "no_track.wav"
        result = extract_audio(_fixtures()["moving"], destination)
        self.assertIsNone(result)
        self.assertFalse(destination.exists())

    def test_extract_audio_missing_video(self) -> None:
        with self.assertRaises(VideoNotFoundError):
            extract_audio(_ARTIFACTS / "nope.mp4", _ARTIFACTS / "x.wav")

    def test_extract_audio_from_video_with_track(self) -> None:
        with_audio = _fixtures()["with_audio"]
        if with_audio is None:
            self.skipTest("ffmpeg not available to mux a synthetic audio track")
        destination = _ARTIFACTS / "out" / "extracted.wav"
        result = extract_audio(with_audio, destination)
        self.assertIsNotNone(result)
        assert result is not None  # narrow for type checkers
        self.assertTrue(result.is_file())
        self.assertGreater(result.stat().st_size, 44)
        with wave.open(str(result), "rb") as handle:
            self.assertEqual(handle.getnchannels(), 1)
            self.assertEqual(handle.getframerate(), 16000)
            self.assertGreater(handle.getnframes(), 0)

    def test_has_audio_stream_matches_probe(self) -> None:
        silent = has_audio_stream(_fixtures()["moving"])
        if silent is None:
            self.skipTest("ffprobe not available to inspect streams")
        self.assertFalse(silent)
        with_audio = _fixtures()["with_audio"]
        if with_audio is not None:
            self.assertTrue(has_audio_stream(with_audio))


if __name__ == "__main__":
    unittest.main()
