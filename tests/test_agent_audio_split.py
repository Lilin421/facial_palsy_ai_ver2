"""Tests for splitting long ASR segments at action-keyword clauses."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.audio import _commands_from_result  # noqa: E402


class AudioSplitTest(unittest.TestCase):
    def test_long_segment_splits_into_two_actions(self) -> None:
        words = [
            ("raise", 1.0, 1.3),
            ("your", 1.3, 1.5),
            ("eyebrow", 1.5, 1.9),
            ("and", 2.0, 2.2),
            ("then", 2.2, 2.5),
            ("close", 3.0, 3.4),
            ("your", 3.4, 3.6),
            ("eyes", 3.6, 4.0),
            ("tight", 4.0, 4.4),
        ]
        segment = {
            "start": 1.0,
            "end": 4.4,
            "text": "raise your eyebrow and then close your eyes tight",
            "words": [{"word": w, "start": s, "end": e} for w, s, e in words],
        }
        commands = _commands_from_result({"segments": [segment]}, merge=False)
        actions = [command.action for command in commands]
        self.assertIn("raise_eyebrows", actions)
        self.assertIn("forced_eye_closure", actions)

    def test_segment_without_words_is_unchanged(self) -> None:
        segment = {"start": 1.0, "end": 2.0, "text": "give me a smile"}
        commands = _commands_from_result({"segments": [segment]}, merge=False)
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].start_sec, 1.0)
        self.assertEqual(commands[0].end_sec, 2.0)


if __name__ == "__main__":
    unittest.main()
