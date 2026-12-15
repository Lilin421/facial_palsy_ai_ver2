"""Tests for T13 -- MediaPipe landmarks, features, candidates and clip export.

Standard-library ``unittest`` only (pytest is not installed in this
environment).  Run from the repo root::

    python -m unittest discover -s tests -p "test_agent_mediapipe.py" -v

Coverage
--------
* pure feature geometry on a synthetic 478-point mesh (no face detection);
* feature-frame assembly, rest baseline and motion gaps;
* candidate windows for smile / eye closure / pucker, one-sided
  (severity-adapted) attempts, attempts, repeated blinking;
* audio/visual fusion: agreement, conflict, no-audio and audio-only paths;
* clip + keyframe export on a tiny synthetic video, plus graceful failure;
* real MediaPipe extraction on ``data/video/mock_video.mp4`` at 1 fps (skipped
  when the model / video / MediaPipe are unavailable).

Scratch files live under ``tests/_tmp_artifacts`` (workspace-local) rather
than system TEMP.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.agent import candidates as candidates_module  # noqa: E402
from fp.agent import features as features_module  # noqa: E402
from fp.agent import mediapipe as mediapipe_module  # noqa: E402
from fp.agent.clips import export_clips  # noqa: E402
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.models import (  # noqa: E402
    ActionCandidate,
    AudioCommand,
    FeatureFrame,
    LandmarkFrame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"
MOCK_VIDEO = REPO_ROOT / "data" / "video" / "mock_video.mp4"
LANDMARKER_MODEL = REPO_ROOT / "face_landmarker.task"

_HAS_CV2 = importlib.util.find_spec("cv2") is not None
# ``find_spec`` does not import MediaPipe (importing it from a non-ASCII cwd is
# exactly what this task's ASCII-path workaround avoids).
_HAS_MEDIAPIPE = importlib.util.find_spec("mediapipe") is not None


def _scratch_dir(test_name: str) -> Path:
    directory = SCRATCH_ROOT / f"{test_name}_{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Synthetic 478-point face
# ---------------------------------------------------------------------------
# Landmark coordinates below are synthetic and only need to be geometrically
# consistent for the feature formulas; they are not patient data.
_NEUTRAL_EYE_VERTICAL = 8.4  # -> EAR = 0.3 with a 56 px wide eye and IOD = 140
_NEUTRAL_BROW_Y = 165.0
_NEUTRAL_MOUTH_CENTRE = (320.0, 330.0)
_NEUTRAL_MOUTH_RX = 40.0
_NEUTRAL_MOUTH_RY = 12.0


def _set(points: np.ndarray, index: int, x: float, y: float) -> None:
    points[index, 0] = float(x)
    points[index, 1] = float(y)


def make_face_points(
    *,
    eye_closure: float = 0.0,
    smile: float = 0.0,
    brow_raise: float = 0.0,
    pucker: float = 0.0,
    cheek_puff: float = 0.0,
    upper_lip_raise: float = 0.0,
) -> np.ndarray:
    """Return a ``(478, 3)`` synthetic face mesh with the requested changes.

    The neutral mesh is a 640x480 frontal face: IOD 140 px, EAR 0.3, neutral
    brows above the eyes and a closed mouth.  Each keyword scales one movement
    so feature/candidate expectations stay readable.
    """
    points = np.zeros((478, 3), dtype=np.float64)
    for side, centre_x in (("left", 250.0), ("right", 390.0)):
        eye = (
            (33, 160, 158, 133, 153, 144)
            if side == "left"
            else (263, 387, 385, 362, 380, 373)
        )
        half_width = 28.0
        outer_x = centre_x - half_width if side == "left" else centre_x + half_width
        inner_x = centre_x + half_width if side == "left" else centre_x - half_width
        vertical = _NEUTRAL_EYE_VERTICAL * (1.0 - 0.95 * eye_closure)
        _set(points, eye[0], outer_x, 200.0)
        _set(points, eye[3], inner_x, 200.0)
        _set(points, eye[1], centre_x - half_width * 0.35, 200.0 - vertical)
        _set(points, eye[5], centre_x - half_width * 0.35, 200.0 + vertical)
        _set(points, eye[2], centre_x + half_width * 0.35, 200.0 - vertical)
        _set(points, eye[4], centre_x + half_width * 0.35, 200.0 + vertical)
    _set(points, 468, 250.0, 200.0)
    _set(points, 473, 390.0, 200.0)

    brow_y = _NEUTRAL_BROW_Y - 12.0 * brow_raise
    for index, x in zip((70, 63, 105, 66, 107), (230.0, 240.0, 250.0, 260.0, 270.0)):
        _set(points, index, x, brow_y)
    for index, x in zip((336, 296, 334, 293, 300), (370.0, 380.0, 390.0, 400.0, 410.0)):
        _set(points, index, x, brow_y)

    centre_x, centre_y = _NEUTRAL_MOUTH_CENTRE
    corner_lift = 12.0 * smile
    widen = 8.0 * smile
    purse = 20.0 * pucker
    left_corner_x = centre_x - _NEUTRAL_MOUTH_RX - widen + purse
    right_corner_x = centre_x + _NEUTRAL_MOUTH_RX + widen - purse
    corner_y = centre_y - corner_lift
    _set(points, 61, left_corner_x, corner_y)
    _set(points, 291, right_corner_x, corner_y)

    gap = 10.0 + 10.0 * smile
    inner_top_y = centre_y - gap / 2.0 - 8.0 * upper_lip_raise
    inner_bottom_y = centre_y + gap / 2.0
    _set(points, 13, centre_x, inner_top_y)
    _set(points, 14, centre_x, inner_bottom_y)
    _set(points, 2, centre_x, 300.0)
    _set(points, 152, centre_x, 400.0)
    _set(points, 17, centre_x, inner_bottom_y + (inner_bottom_y - inner_top_y) * 0.5)

    ring_rx = _NEUTRAL_MOUTH_RX + 6.0 * smile - 10.0 * pucker + 4.0 * cheek_puff
    ring_ry = _NEUTRAL_MOUTH_RY + 6.0 * smile + 4.0 * cheek_puff
    ring = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409)
    for position, index in enumerate(ring):
        angle = 2.0 * math.pi * position / len(ring)
        _set(
            points,
            index,
            centre_x + ring_rx * math.cos(angle),
            centre_y + ring_ry * math.sin(angle),
        )
    # Keep the corners on the explicit corner coordinates for the lift formula.
    _set(points, 61, left_corner_x, corner_y)
    _set(points, 291, right_corner_x, corner_y)

    _set(points, 127, 240.0 - 8.0 * cheek_puff, 280.0)
    _set(points, 356, 400.0 + 8.0 * cheek_puff, 280.0)
    _set(points, 168, centre_x, 220.0)
    _set(points, 129, 305.0, 290.0)
    _set(points, 358, 335.0, 290.0)
    _set(points, 234, 180.0, 300.0)
    _set(points, 454, 460.0, 300.0)
    _set(points, 10, centre_x, 120.0)
    return points


# ---------------------------------------------------------------------------
# Synthetic feature frames
# ---------------------------------------------------------------------------
BASE_FEATURES: dict[str, float] = {
    "brow_height_left": 0.25,
    "brow_height_right": 0.25,
    "ear_left": 0.30,
    "ear_right": 0.30,
    "mouth_width": 0.57,
    "lip_gap": 0.07,
    "mouth_area": 0.077,
    "lip_corner_lift_left": 0.0,
    "lip_corner_lift_right": 0.0,
    "upper_lip_height": 0.18,
    "lower_lip_height": 0.46,
    "cheek_width_left": 0.57,
    "cheek_width_right": 0.57,
    "face_width": 2.0,
    "face_height": 2.0,
    "nose_alar_width": 0.21,
}

SMILE_FEATURES: dict[str, float] = {
    "lip_corner_lift_left": 0.18,
    "lip_corner_lift_right": 0.18,
    "mouth_width": 0.68,
    "mouth_area": 0.12,
    "lip_gap": 0.15,
}
EYE_CLOSURE_FEATURES = {"ear_left": 0.10, "ear_right": 0.10}
PUCKER_FEATURES = {
    "mouth_width": 0.40,
    "mouth_area": 0.035,
    "lip_gap": 0.05,
}


def make_feature_series(
    duration_sec: float = 6.0,
    fps: float = 10.0,
    overrides: list[tuple[float, float, dict[str, float]]] | None = None,
) -> list[FeatureFrame]:
    """Build a feature-frame time series with piecewise constant overrides."""
    overrides = overrides or []
    frames: list[FeatureFrame] = []
    for index in range(int(round(duration_sec * fps))):
        time_sec = index / fps
        features = dict(BASE_FEATURES)
        motion = 0.0
        for start, end, update in overrides:
            if start <= time_sec < end:
                features.update(update)
                motion = 0.2
        frames.append(
            FeatureFrame(time_sec=time_sec, features=features, motion=motion)
        )
    return frames


def _config(**overrides) -> AgentConfig:
    values = {"fps": 10.0}
    values.update(overrides)
    return AgentConfig(**values)


# ---------------------------------------------------------------------------
# Feature geometry
# ---------------------------------------------------------------------------
class TestFeatures(unittest.TestCase):
    def test_neutral_face_has_all_normalised_features(self) -> None:
        features = features_module.compute_features(make_face_points())
        self.assertTrue(features)
        for name in features_module.FEATURE_NAMES:
            self.assertIn(name, features)
            self.assertTrue(math.isfinite(features[name]), name)
        self.assertAlmostEqual(features["ear_left"], 0.30, places=3)
        self.assertAlmostEqual(features["ear_right"], 0.30, places=3)
        self.assertAlmostEqual(features["mouth_width"], 80.0 / 140.0, places=3)
        self.assertAlmostEqual(features["face_width"], 280.0 / 140.0, places=3)

    def test_eye_closure_lowers_ear(self) -> None:
        neutral = features_module.compute_features(make_face_points())
        closed = features_module.compute_features(make_face_points(eye_closure=1.0))
        self.assertGreater(closed["ear_left"], 0.0)
        self.assertLess(closed["ear_left"], neutral["ear_left"] * 0.25)
        self.assertLess(closed["ear_right"], neutral["ear_right"] * 0.25)

    def test_smile_raises_corners_and_widens_mouth(self) -> None:
        baseline = features_module.compute_features(make_face_points())
        smile = features_module.compute_features(
            make_face_points(smile=1.0), baseline=baseline
        )
        self.assertGreater(smile["lip_corner_lift_left"], 0.05)
        self.assertGreater(smile["lip_corner_lift_right"], 0.05)
        self.assertGreater(smile["mouth_width"], baseline["mouth_width"])
        self.assertGreater(smile["mouth_area"], baseline["mouth_area"])
        self.assertGreater(smile["lip_gap"], baseline["lip_gap"])

    def test_brow_raise_increases_brow_height(self) -> None:
        neutral = features_module.compute_features(make_face_points())
        raised = features_module.compute_features(make_face_points(brow_raise=1.0))
        self.assertGreater(raised["brow_height_left"], neutral["brow_height_left"])
        self.assertGreater(raised["brow_height_right"], neutral["brow_height_right"])

    def test_pucker_narrows_mouth(self) -> None:
        neutral = features_module.compute_features(make_face_points())
        pucker = features_module.compute_features(make_face_points(pucker=1.0))
        self.assertLess(pucker["mouth_width"], neutral["mouth_width"])
        self.assertLess(pucker["mouth_area"], neutral["mouth_area"])

    def test_missing_or_partial_points_return_empty_features(self) -> None:
        self.assertEqual(features_module.compute_features(None), {})
        self.assertEqual(features_module.compute_features(make_face_points()[:100]), {})
        broken = make_face_points()
        broken[13, 1] = float("nan")
        self.assertEqual(features_module.compute_features(broken), {})
        self.assertIsNone(features_module.interocular_distance(make_face_points()[:100]))

    def test_motion_energy_is_positive_only_between_valid_frames(self) -> None:
        neutral = make_face_points()
        smile = make_face_points(smile=1.0)
        self.assertIsNotNone(features_module.motion_energy(neutral, smile))
        self.assertGreater(features_module.motion_energy(neutral, smile), 0.0)
        self.assertIsNone(features_module.motion_energy(neutral, None))

    def test_build_feature_frames_skips_missing_faces_and_breaks_motion(self) -> None:
        neutral = make_face_points()
        landmark_frames = [
            LandmarkFrame(time_sec=index / 10.0, points=neutral.tolist(), quality=1.0)
            for index in range(5)
        ]
        landmark_frames.insert(
            2, LandmarkFrame(time_sec=0.2, points=None, quality=0.0, note="no face")
        )
        frames = features_module.build_feature_frames(landmark_frames, fps=10.0)
        self.assertEqual(len(frames), 5)
        # The frame after the gap must not claim motion across the missing face.
        after_gap = [frame for frame in frames if frame.time_sec > 0.2][0]
        self.assertEqual(after_gap.motion, 0.0)

    def test_rest_baseline_makes_corner_lift_zero_at_rest(self) -> None:
        neutral = make_face_points()
        smile = make_face_points(smile=1.0)
        landmark_frames = [
            LandmarkFrame(time_sec=0.0, points=neutral.tolist(), quality=1.0),
            LandmarkFrame(time_sec=0.1, points=neutral.tolist(), quality=1.0),
            LandmarkFrame(time_sec=0.2, points=neutral.tolist(), quality=1.0),
            LandmarkFrame(time_sec=0.3, points=smile.tolist(), quality=1.0),
        ]
        frames = features_module.build_feature_frames(landmark_frames, fps=10.0)
        rest_lifts = [
            frame.features["lip_corner_lift_left"]
            for frame in frames[:3]
        ]
        self.assertAlmostEqual(sum(rest_lifts) / len(rest_lifts), 0.0, places=6)
        self.assertGreater(frames[3].features["lip_corner_lift_left"], 0.05)
        baseline = features_module.compute_baseline(frames)
        self.assertIn("ear_left", baseline)
        scales = features_module.compute_feature_scales(frames, baseline)
        self.assertGreaterEqual(scales["ear_left"], features_module.MIN_FEATURE_SCALE)


# ---------------------------------------------------------------------------
# Candidate windows and fusion
# ---------------------------------------------------------------------------
class TestCandidates(unittest.TestCase):
    def test_smile_produces_candidate_window(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.5, SMILE_FEATURES)]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(result), 1)
        candidate = result[0]
        self.assertIn(candidate.action, {"gentle_smile", "big_smile"})
        self.assertLessEqual(candidate.start_sec, 1.0 + 0.25)
        self.assertGreaterEqual(candidate.end_sec, 2.4)
        self.assertGreater(candidate.visual_confidence, 0.0)
        self.assertGreater(candidate.confidence, 0.0)
        self.assertEqual(candidate.source, "visual")
        self.assertEqual(candidate.audio_confidence, 0.0)
        self.assertRegex(candidate.candidate_id, r"^c\d{3}$")
        self.assertEqual(candidate.attempt_index, 0)
        self.assertIn("peak_time_sec", candidate.feature_summary)
        self.assertGreater(candidate.feature_summary["peak_score"], 0.5)

    def test_eye_closure_produces_candidate(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.5, EYE_CLOSURE_FEATURES)]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertTrue(result)
        candidate = result[0]
        self.assertIn(candidate.action, {"gentle_eye_closure", "forced_eye_closure"})
        self.assertNotIn("one-sided", candidate.notes)

    def test_pucker_produces_pucker_candidate(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.5, PUCKER_FEATURES)]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertTrue(result)
        self.assertEqual(result[0].action, "lip_pucker")

    def test_neutral_series_has_no_candidates(self) -> None:
        frames = make_feature_series()
        result = candidates_module.build_candidates(
            frames, None, duration_sec=6.0, config=_config()
        )
        self.assertEqual(result, [])

    def test_empty_feature_frames_without_audio_has_no_candidates(self) -> None:
        self.assertEqual(
            candidates_module.build_candidates([], [], 6.0, _config()), []
        )

    def test_one_sided_smile_still_counts_as_attempt(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.5, {"lip_corner_lift_left": 0.18})]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertTrue(result)
        candidate = result[0]
        self.assertIn(candidate.action, {"gentle_smile", "big_smile"})
        self.assertIn("one-sided", candidate.notes)

    def test_two_attempts_get_attempt_indexes(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.0, SMILE_FEATURES), (4.0, 5.0, SMILE_FEATURES)]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(result), 2)
        self.assertEqual([candidate.attempt_index for candidate in result], [0, 1])
        self.assertNotEqual(result[0].action, None)
        self.assertEqual(result[0].candidate_id, "c001")
        self.assertEqual(result[1].candidate_id, "c002")
        self.assertLessEqual(result[0].end_sec, result[1].start_sec)

    def test_repeated_blinking_detected_from_ear_dips(self) -> None:
        frames = make_feature_series(duration_sec=6.0)
        for dip_start in (1.0, 2.0, 3.0):
            for frame in frames:
                if dip_start <= frame.time_sec < dip_start + 0.2:
                    frame.features["ear_left"] = 0.05
                    frame.features["ear_right"] = 0.05
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertTrue(
            any(candidate.action == "repeated_blinking" for candidate in result),
            [candidate.action for candidate in result],
        )
        blinking = [
            candidate for candidate in result if candidate.action == "repeated_blinking"
        ][0]
        self.assertGreaterEqual(blinking.feature_summary.get("blink_cycles", 0), 3)

    def test_audio_agreement_becomes_fusion(self) -> None:
        frames = make_feature_series(overrides=[(1.0, 2.5, SMILE_FEATURES)])
        visual = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(visual), 1)
        command = AudioCommand(
            start_sec=1.0,
            end_sec=2.5,
            text="big smile please",
            action=visual[0].action,
            confidence=0.9,
        )
        fused = candidates_module.build_candidates(
            frames, [command], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(fused), 1)
        candidate = fused[0]
        self.assertEqual(candidate.source, "fusion")
        self.assertAlmostEqual(candidate.audio_confidence, 0.9, places=3)
        self.assertEqual(candidate.asr_text, "big smile please")
        self.assertGreater(candidate.confidence, visual[0].confidence)
        self.assertIn("agrees", candidate.notes)

    def test_audio_conflict_keeps_visual_label_and_lowers_confidence(self) -> None:
        frames = make_feature_series(overrides=[(1.0, 2.5, SMILE_FEATURES)])
        visual = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        command = AudioCommand(
            start_sec=1.0,
            end_sec=2.5,
            text="raise your eyebrows",
            action="raise_eyebrows",
            confidence=0.9,
        )
        fused = candidates_module.build_candidates(
            frames, [command], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(fused), 1)
        candidate = fused[0]
        self.assertEqual(candidate.action, visual[0].action)
        self.assertEqual(candidate.source, "visual")
        self.assertLess(candidate.confidence, visual[0].confidence)
        self.assertIn("conflict", candidate.notes.lower())

    def test_audio_only_command_creates_weak_candidate(self) -> None:
        frames = make_feature_series()
        command = AudioCommand(
            start_sec=1.0,
            end_sec=2.0,
            text="platysma, tighten your neck",
            action="platysma",
            confidence=0.7,
        )
        result = candidates_module.build_candidates(
            frames, [command], duration_sec=6.0, config=_config()
        )
        self.assertEqual(len(result), 1)
        candidate = result[0]
        self.assertEqual(candidate.action, "platysma")
        self.assertEqual(candidate.source, "audio")
        self.assertEqual(candidate.visual_confidence, 0.0)
        self.assertGreater(candidate.audio_confidence, 0.0)
        self.assertLessEqual(candidate.start_sec, 1.01)
        self.assertGreaterEqual(candidate.end_sec, 2.0)

    def test_candidates_fit_inside_video_and_serialise(self) -> None:
        frames = make_feature_series(
            overrides=[(1.0, 2.0, SMILE_FEATURES), (4.0, 5.0, EYE_CLOSURE_FEATURES)]
        )
        result = candidates_module.build_candidates(
            frames, [], duration_sec=6.0, config=_config()
        )
        self.assertTrue(result)
        for candidate in result:
            self.assertGreaterEqual(candidate.start_sec, 0.0)
            self.assertLessEqual(candidate.end_sec, 6.0)
            self.assertLess(candidate.start_sec, candidate.end_sec)
        json.dumps([candidate.to_dict() for candidate in result])


# ---------------------------------------------------------------------------
# Clip export
# ---------------------------------------------------------------------------
@unittest.skipUnless(_HAS_CV2, "opencv-python is required for clip tests")
class TestClips(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = _scratch_dir("clips")
        self.addCleanup(shutil.rmtree, self.scratch, True)

    def _write_video(self, path: Path, seconds: float = 3.0, fps: float = 10.0) -> Path:
        import cv2

        width, height = 160, 120
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
        self.assertTrue(writer.isOpened(), "could not create synthetic video")
        for index in range(int(round(seconds * fps))):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            x = (index * 5) % (width - 30)
            cv2.rectangle(frame, (x, 30), (x + 30, 90), (240, 240, 240), -1)
            writer.write(frame)
        writer.release()
        return path

    def _make_candidate(self, **overrides) -> ActionCandidate:
        values = {
            "candidate_id": "c001",
            "action": "big_smile",
            "start_sec": 0.6,
            "end_sec": 1.4,
            "confidence": 0.6,
            "visual_confidence": 0.6,
            "attempt_index": 0,
            "feature_summary": {"peak_time_sec": 1.0},
        }
        values.update(overrides)
        return ActionCandidate(**values)

    def test_export_clips_and_keyframes(self) -> None:
        video = self._write_video(self.scratch / "tiny_mock.avi")
        candidates = [
            self._make_candidate(candidate_id="c001"),
            self._make_candidate(
                candidate_id="c002",
                action="raise_eyebrows",
                start_sec=1.5,
                end_sec=2.2,
                attempt_index=0,
            ),
        ]
        out_dir = self.scratch / "run"
        exported = export_clips(video, candidates, out_dir)

        self.assertEqual(len(exported), 2)
        # The inputs are not mutated.
        self.assertIsNone(candidates[0].clip_path)

        for candidate in exported:
            self.assertIsNotNone(candidate.clip_path)
            clip = Path(candidate.clip_path)
            self.assertTrue(clip.is_file(), clip)
            self.assertGreater(clip.stat().st_size, 0)
            self.assertEqual(len(candidate.keyframes), 3, candidate.keyframes)
            for phase, keyframe in zip(("onset", "peak", "offset"), candidate.keyframes):
                path = Path(keyframe)
                self.assertTrue(path.is_file(), path)
                self.assertEqual(path.stem, phase)
        self.assertTrue((out_dir / "clips" / "big_smile_01.mp4").is_file())
        self.assertTrue((out_dir / "clips" / "raise_eyebrows_01.mp4").is_file())

        # Clips must decode and include the 0.4 s padding on both sides.
        import cv2

        capture = cv2.VideoCapture(exported[0].clip_path)
        self.assertTrue(capture.isOpened())
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        self.assertGreater(frame_count, 15)

        keyframe_image = cv2.imdecode(
            np.fromfile(exported[0].keyframes[0], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(keyframe_image)

    def test_export_clips_missing_video_is_graceful(self) -> None:
        candidates = [self._make_candidate()]
        out_dir = self.scratch / "run_missing"
        exported = export_clips(self.scratch / "does_not_exist.mp4", candidates, out_dir)
        self.assertEqual(len(exported), 1)
        self.assertIsNone(exported[0].clip_path)
        self.assertIn("export failed", exported[0].notes.lower())
        self.assertEqual(exported[0].keyframes, [])


# ---------------------------------------------------------------------------
# Real MediaPipe extraction (skipped when unavailable)
# ---------------------------------------------------------------------------
def _mediapipe_available() -> bool:
    return (
        _HAS_MEDIAPIPE
        and _HAS_CV2
        and MOCK_VIDEO.is_file()
        and LANDMARKER_MODEL.is_file()
    )


@unittest.skipUnless(
    _mediapipe_available(),
    "mediapipe/opencv mock_video.mp4 and face_landmarker.task are required",
)
class TestMediaPipeExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 1 fps keeps the real-model integration test fast while still sampling
        # ~50 frames across the 49 s mock examination.
        cls.frames = mediapipe_module.extract_landmarks(
            MOCK_VIDEO, LANDMARKER_MODEL, fps=1.0
        )

    def test_timestamps_are_increasing(self) -> None:
        self.assertGreater(len(self.frames), 10)
        times = [frame.time_sec for frame in self.frames]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        self.assertAlmostEqual(times[0], 0.0, places=3)

    def test_478_point_frames_are_returned(self) -> None:
        with_points = [frame for frame in self.frames if frame.points is not None]
        self.assertTrue(with_points, "mock video yielded no detected face")
        for frame in with_points:
            self.assertEqual(len(frame.points), mediapipe_module.LANDMARK_COUNT)
            self.assertEqual(len(frame.points[0]), 2)
            self.assertGreater(frame.quality, 0.0)
        self.assertTrue(any(frame.quality >= 0.9 for frame in with_points))

    def test_landmarks_flow_into_features(self) -> None:
        feature_frames = features_module.build_feature_frames(self.frames, fps=1.0)
        self.assertTrue(feature_frames)
        for frame in feature_frames:
            self.assertIn("ear_left", frame.features)
            self.assertTrue(math.isfinite(frame.features["ear_left"]))
            self.assertGreaterEqual(frame.motion, 0.0)

    def test_missing_video_raises_clear_error(self) -> None:
        with self.assertRaises(mediapipe_module.LandmarkExtractionError):
            mediapipe_module.extract_landmarks(
                MOCK_VIDEO.parent / "missing_mock.mp4", LANDMARKER_MODEL, fps=1.0
            )

    def test_invalid_fps_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            mediapipe_module.extract_landmarks(MOCK_VIDEO, LANDMARKER_MODEL, fps=0)

    def test_ascii_model_cache_is_used(self) -> None:
        cached = mediapipe_module.prepare_ascii_model(LANDMARKER_MODEL)
        self.assertTrue(cached.is_file())
        self.assertEqual(cached.name, mediapipe_module.TASK_CACHE_NAME)
        self.assertTrue(str(cached).isascii(), str(cached))
        with self.assertRaises(FileNotFoundError):
            mediapipe_module.prepare_ascii_model(self.scratch_model_path())

    def scratch_model_path(self) -> Path:
        return Path(__file__).resolve().parent / "_tmp_artifacts" / "missing.task"


if __name__ == "__main__":
    unittest.main()
