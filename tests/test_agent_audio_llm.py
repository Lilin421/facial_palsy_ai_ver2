"""Tests for raw-ASR loading and LLM audio-map validation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.audio_llm import _validate_commands, load_asr_segments  # noqa: E402


class AudioLlmTest(unittest.TestCase):
    def test_load_raw_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "asr_segments.json"
            path.write_text(
                '{"segments":[{"start":3.82,"end":12.36,"text":"raise your eyebrow"},'
                '{"start":12.82,"end":13.0,"text":" "}]}',
                encoding="utf-8",
            )
            segments = load_asr_segments(path)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["start_sec"], 3.82)
        self.assertEqual(segments[0]["text"], "raise your eyebrow")

    def test_validate_keeps_canonical_and_flags_bad(self) -> None:
        payload = {
            "commands": [
                {"action": "nose_wrinkle", "start_sec": 24.0, "end_sec": 27.0, "text": "describe your nose", "confidence": 0.8},
                {"action": "not_an_action", "start_sec": 1.0, "end_sec": 2.0, "text": "??"},
                {"action": "lip_pucker", "start_sec": 30.0, "end_sec": 30.0, "text": "zero"},
                {"action": "raise_upper_lip", "start_sec": -1.0, "end_sec": 40.0, "text": "show top lip"},
            ],
            "unmapped": [{"text": "??", "reason": "noise"}],
        }
        commands, unmapped = _validate_commands(payload, [], duration_sec=49.3)
        actions = [command["action"] for command in commands]
        self.assertIn("nose_wrinkle", actions)
        self.assertIn("raise_upper_lip", actions)
        self.assertNotIn("not_an_action", actions)
        self.assertNotIn("lip_pucker", actions)
        self.assertEqual(commands[0]["start_sec"], 0.0)
        self.assertEqual(commands[0]["end_sec"], 40.0)
        self.assertTrue(any(item["reason"].startswith("non-canonical") for item in unmapped))


if __name__ == "__main__":
    unittest.main()
