"""Tests for the agent orchestrator/review gate (T16 integration)."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.aggregate import aggregate_analyses  # noqa: E402
from fp.agent.cli import build_parser  # noqa: E402
from fp.agent.models import ActionCandidate, AggregatedReport, ExpressionAnalysis  # noqa: E402
from fp.agent.orchestrator import (  # noqa: E402
    _add_rest_candidate,
    _prune_candidates,
    render_report_markdown,
    run_dir_for,
)
from fp.agent.review import (  # noqa: E402
    ReviewError,
    approve_manifest,
    edit_candidate,
    ensure_approved,
    load_manifest,
    reject_candidate,
    save_manifest,
)


def _candidate(cid: str, action: str, start: float, end: float) -> ActionCandidate:
    return ActionCandidate(
        candidate_id=cid, action=action, start_sec=start, end_sec=end, confidence=0.6
    )


class RestCandidateTest(unittest.TestCase):
    def test_rest_is_inserted_in_longest_gap(self) -> None:
        candidates = [
            _candidate("c001", "big_smile", 10.0, 14.0),
            _candidate("c002", "lip_pucker", 25.0, 29.0),
        ]
        result = _add_rest_candidate(candidates, duration=40.0)
        rest = [c for c in result if c.action == "rest"]
        self.assertEqual(len(rest), 1)
        # It must sit in a real gap and never overlap an expression candidate.
        for candidate in candidates:
            self.assertTrue(
                rest[0].end_sec <= candidate.start_sec
                or rest[0].start_sec >= candidate.end_sec,
                f"rest overlaps {candidate.candidate_id}",
            )
        self.assertLessEqual(rest[0].end_sec, 40.0)

    def test_existing_rest_is_not_duplicated(self) -> None:
        candidates = [_candidate("rest-01", "rest", 0.0, 2.0)]
        result = _add_rest_candidate(candidates, duration=10.0)
        self.assertEqual(len([c for c in result if c.action == "rest"]), 1)


class PruneCandidatesTest(unittest.TestCase):
    def test_drops_short_low_confidence_fragment(self) -> None:
        candidates = [
            _candidate("c001", "puff_cheeks", 0.0, 0.3),
            _candidate("c002", "big_smile", 5.0, 8.0),
        ]
        candidates[0].confidence = 0.2
        result = _prune_candidates(candidates)
        self.assertEqual([c.candidate_id for c in result], ["c002"])

    def test_keeps_short_high_confidence_attempt(self) -> None:
        candidates = [_candidate("c001", "repeated_blinking", 11.0, 11.5)]
        candidates[0].confidence = 0.95
        self.assertEqual(len(_prune_candidates(candidates)), 1)

    def test_merges_adjacent_same_action(self) -> None:
        candidates = [
            _candidate("c001", "big_smile", 5.0, 6.0),
            _candidate("c002", "big_smile", 6.2, 7.5),
        ]
        result = _prune_candidates(candidates)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].start_sec, 5.0)
        self.assertEqual(result[0].end_sec, 7.5)


class ReviewGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = ROOT / "tests" / "_tmp_agent_review"
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        from fp.agent.models import ReviewManifest

        self.manifest = ReviewManifest(
            video="mock.mp4",
            duration_sec=30.0,
            candidates=[
                _candidate("c001", "big_smile", 5.0, 8.0),
                _candidate("c002", "lip_pucker", 12.0, 15.0),
            ],
            status="pending_review",
        )
        save_manifest(self.manifest, self.path)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_edit_clamps_and_marks_edited(self) -> None:
        manifest = load_manifest(self.path)
        edit_candidate(manifest, "c001", label="gentle_smile", start_sec=-2, end_sec=99)
        edited = [c for c in manifest.candidates if c.candidate_id == "c001"][0]
        self.assertEqual(edited.action, "gentle_smile")
        self.assertEqual(edited.review_status, "edited")
        self.assertEqual(edited.start_sec, 0.0)
        self.assertEqual(edited.end_sec, 30.0)

    def test_reject_and_approve(self) -> None:
        manifest = load_manifest(self.path)
        reject_candidate(manifest, "c002", notes="not an attempt")
        approve_manifest(manifest, "Dr Test")
        self.assertEqual(manifest.status, "approved")
        ensure_approved(manifest)
        saved = load_manifest(self.path)
        self.assertEqual(saved.status, "pending_review")  # not saved until explicit save

    def test_approve_requires_reviewer(self) -> None:
        with self.assertRaises(ReviewError):
            approve_manifest(self.manifest, " ")

    def test_approve_requires_usable_candidate(self) -> None:
        manifest = self.manifest
        for candidate in manifest.candidates:
            candidate.review_status = "rejected"
        with self.assertRaises(ReviewError):
            approve_manifest(manifest, "Dr Test")


class ReportRenderTest(unittest.TestCase):
    def test_render_markdown_contains_scores_and_disclaimer(self) -> None:
        analysis = ExpressionAnalysis(
            action="big_smile",
            clip_path="clips/big_smile_01.mp4",
            status="ok",
            affected_side="left",
            observations=["Reduced left mouth-corner excursion during Big Smile."],
            regional_scores={"movement_0_5": 3, "asymmetry_0_1": 0.4, "synkinesis_0_3": 0},
            confidence="moderate",
        )
        report = aggregate_analyses([analysis], video="mock.mp4")
        text = render_report_markdown(report)
        self.assertIn("Facial nerve function", text)
        self.assertIn("not a diagnosis", text)
        self.assertIn("big_smile", text)
        self.assertIn("Sunnybrook", text)

    def test_report_dataclass_serialises(self) -> None:
        report = AggregatedReport(video="mock.mp4")
        payload = report.to_dict()
        self.assertEqual(payload["video"], "mock.mp4")
        json.dumps(payload)


class CliParserTest(unittest.TestCase):
    def test_parser_has_expected_commands(self) -> None:
        parser = build_parser()
        for command in ("prepare", "review", "analyze", "report", "run"):
            args = parser.parse_args([command] + (["--manifest", "m.json"] if command in {"review", "analyze", "report"} else ["--video", "v.mp4"]))
            self.assertTrue(hasattr(args, "func"))


if __name__ == "__main__":
    unittest.main()
