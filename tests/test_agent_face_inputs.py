"""Tests for face-crop model inputs (token optimization)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.face_inputs import compute_face_bboxes  # noqa: E402
from fp.agent.models import ActionCandidate, LandmarkFrame  # noqa: E402


class FaceInputsTest(unittest.TestCase):
    def setUp(self) -> None:
        points = [[100.0, 100.0], [300.0, 300.0], [200.0, 200.0]] * 10
        self.landmarks = [LandmarkFrame(time_sec=1.0, points=points, quality=0.9)]
        self.width, self.height = 640, 480

    def _candidate(self, action: str) -> ActionCandidate:
        return ActionCandidate(
            candidate_id="c1",
            action=action,
            start_sec=0.5,
            end_sec=1.5,
            clip_path="clips/test.mp4",
        )

    def test_crop_is_square_and_inside_frame(self) -> None:
        boxes = compute_face_bboxes(self.landmarks, [self._candidate("big_smile")], self.width, self.height)
        box = boxes["c1"]
        self.assertEqual(box["w"], box["h"])
        self.assertGreaterEqual(box["x"], 0)
        self.assertGreaterEqual(box["y"], 0)
        self.assertLessEqual(box["x"] + box["w"], self.width)
        self.assertLessEqual(box["y"] + box["h"], self.height)
        # The lower expansion must leave room for the neck (clinical synk target).
        self.assertGreater(box["w"], 200)

    def test_platysma_keeps_full_frame(self) -> None:
        boxes = compute_face_bboxes(self.landmarks, [self._candidate("platysma")], self.width, self.height)
        self.assertNotIn("c1", boxes)


if __name__ == "__main__":
    unittest.main()
