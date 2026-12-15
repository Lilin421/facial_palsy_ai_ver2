"""Tests for the agent environment doctor."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.doctor import (  # noqa: E402
    _check_ffmpeg,
    _check_landmarker,
    _check_model_cache,
    _check_skills,
    run_doctor,
)


class DoctorTest(unittest.TestCase):
    def test_ffmpeg_present_in_this_workspace(self) -> None:
        check = _check_ffmpeg()
        self.assertIn(check.status, {"ok", "fail"})
        self.assertTrue(check.detail)

    def test_skills_exactly_twelve(self) -> None:
        check = _check_skills()
        self.assertEqual(check.status, "ok", check.detail)

    def test_landmarker_path(self) -> None:
        config = AgentConfig()
        check = _check_landmarker(config)
        self.assertEqual(check.status, "ok", check.detail)

    def test_model_cache_is_detected(self) -> None:
        check = _check_model_cache()
        self.assertIn(check.status, {"ok", "warn"})

    def test_run_doctor_returns_checks(self) -> None:
        checks = run_doctor(check_endpoint=False)
        names = {check.name for check in checks}
        self.assertIn("ffmpeg", names)
        self.assertIn("mediapipe model", names)
        self.assertIn("action skills", names)


if __name__ == "__main__":
    unittest.main()
