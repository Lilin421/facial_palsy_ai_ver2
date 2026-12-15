"""Tests for the T14 per-expression analysis stage (``fp.agent.analyze``).

Standard library ``unittest`` only, no real network: the OpenAI-compatible
analyzer is exercised through ``httpx.MockTransport``.  Run from the repo root:

    python -m unittest discover -s tests -p "test_agent_analyze.py" -v

Scratch files are written below ``tests/_tmp_artifacts`` (workspace-local).
"""

from __future__ import annotations

import base64
import copy
import json
import shutil
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path

import httpx

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.agent.analyze import (  # noqa: E402
    ANALYZABLE_REVIEW_STATUSES,
    ANALYSIS_PROMPT_VERSION,
    REQUIRED_EXPRESSION_KEYS,
    REQUIRED_REST_KEYS,
    SUPPORTED_ACTIONS,
    AnalysisInputError,
    AnalysisParseError,
    AnalysisValidationError,
    ExpressionAnalyzer,
    MockAnalyzer,
    OpenAICompatAnalyzer,
    analyze_candidates,
    create_analyzer,
    failed_analysis,
    load_action_skill,
    load_examples,
    load_reference_excerpt,
    normalize_analysis,
    parse_analysis_json,
    validate_evidence_frames,
    validate_regional_scores,
)
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.models import ActionCandidate, ExpressionAnalysis  # noqa: E402

_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"

#: A tiny fake PNG payload (the analyzer never decodes images; it base64-encodes).
_FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-keyframe-bytes"


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def make_config(**overrides: object) -> AgentConfig:
    values: dict[str, object] = {
        "vlm_mode": "openai_compat",
        "vlm_base_url": "http://vllm.test:8000/v1",
        "vlm_model": "Qwen/Qwen4-35B-A3B-FP8",
        "vlm_api_key": "EMPTY",
        "max_workers": 4,
    }
    values.update(overrides)
    return AgentConfig(**values)  # type: ignore[arg-type]


def make_candidate(
    action: str = "big_smile",
    candidate_id: str = "c001",
    review_status: str = "approved",
    **overrides: object,
) -> ActionCandidate:
    values: dict[str, object] = {
        "candidate_id": candidate_id,
        "action": action,
        "start_sec": 10.0,
        "end_sec": 14.0,
        "confidence": 0.8,
        "review_status": review_status,
        "clip_path": f"clips/{action}_{candidate_id}.mp4",
        "keyframes": [],
        "feature_summary": {},
    }
    values.update(overrides)
    return ActionCandidate(**values)  # type: ignore[arg-type]


def expression_payload(**overrides: object) -> dict:
    payload: dict = {
        "action": "big_smile",
        "clip_path": "clips/big_smile_c001.mp4",
        "status": "ok",
        "affected_side": "left",
        "observations": [
            "Left oral commissure elevates less than the right during Big Smile.",
            "Left nasolabial fold is flatter than the right at peak.",
        ],
        "regional_scores": {
            "movement_0_5": 4,
            "asymmetry_0_1": 0.3,
            "synkinesis_0_3": 0,
            "corner_excursion_left_0_1": 0.5,
            "corner_excursion_right_0_1": 0.9,
        },
        "confidence": "high",
        "evidence_frames": [
            {"time_sec": 11.2, "path": "frames/c001/onset.jpg", "phase": "onset"},
            {"time_sec": 12.0, "path": "frames/c001/peak.jpg", "phase": "peak"},
        ],
        "uncertainties": [],
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "prompt_version": f"actions/big_smile@{ANALYSIS_PROMPT_VERSION}",
    }
    payload.update(overrides)
    return payload


def rest_payload(**overrides: object) -> dict:
    payload: dict = {
        "action": "rest",
        "clip_path": "clips/rest_c001.mp4",
        "status": "ok",
        "affected_side": "none",
        "observations": ["Palpebral fissures are symmetric at rest."],
        "regional_scores": {
            "rest_eye_0_2": 0,
            "rest_cheek_0_2": 0,
            "rest_mouth_0_2": 0,
            "asymmetry_0_1": 0.0,
        },
        "confidence": "high",
        "evidence_frames": [
            {"time_sec": 1.0, "path": "frames/c001/rest.jpg", "phase": "rest"}
        ],
        "uncertainties": [],
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "prompt_version": f"actions/rest@{ANALYSIS_PROMPT_VERSION}",
    }
    payload.update(overrides)
    return payload


def chat_response(content: str) -> httpx.Response:
    """Build an OpenAI-compatible chat-completion response carrying *content*."""
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def make_analyzer(handler, **overrides: object) -> OpenAICompatAnalyzer:
    """Build the analyzer with an in-memory transport (no network)."""
    options: dict[str, object] = {"transport": httpx.MockTransport(handler)}
    options.update(overrides)
    return OpenAICompatAnalyzer(make_config(), **options)  # type: ignore[arg-type]


def request_body(request: httpx.Request) -> dict:
    return json.loads(request.content)


def request_user_text(request: httpx.Request) -> str:
    """Return the concatenated text parts of the user message."""
    body = request_body(request)
    user = body["messages"][1]
    if isinstance(user["content"], str):
        return user["content"]
    return "\n".join(
        part["text"] for part in user["content"] if part.get("type") == "text"
    )


def request_system_text(request: httpx.Request) -> str:
    return request_body(request)["messages"][0]["content"]


def request_image_urls(request: httpx.Request) -> list[str]:
    user = request_body(request)["messages"][1]
    if isinstance(user["content"], str):
        return []
    return [
        part["image_url"]["url"]
        for part in user["content"]
        if part.get("type") == "image_url"
    ]


class WorkspaceScratchTest(unittest.TestCase):
    """Base test case providing a writable workspace-local scratch dir."""

    workdir: Path

    def setUp(self) -> None:
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = _TMP_ROOT / uuid.uuid4().hex
        self.workdir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


class RecordingAnalyzer:
    """Deterministic analyzer stub that records calls and can fail one clip."""

    model = "recording-analyzer"

    def __init__(
        self,
        failures: tuple[str, ...] = (),
        delays: dict[str, float] | None = None,
    ) -> None:
        self.failures = set(failures)
        self.delays = dict(delays or {})
        self.calls: list[tuple[str, str, str, list[dict]]] = []
        self.closed = False
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def analyze(self, candidate, skill_text, examples=()):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(
                (candidate.candidate_id, candidate.action, skill_text, list(examples))
            )
            delay = self.delays.get(candidate.candidate_id, 0.0)
        try:
            if delay:
                time.sleep(delay)
            if candidate.candidate_id in self.failures:
                raise RuntimeError(f"boom: {candidate.candidate_id}")
            return MockAnalyzer().analyze(candidate, skill_text, examples)
        finally:
            with self._lock:
                self.active -= 1

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
# protocol, knowledge-base loaders, factory
# --------------------------------------------------------------------------- #
class ProtocolAndKnowledgeBaseTests(WorkspaceScratchTest):
    def test_protocol_implementations(self) -> None:
        self.assertIsInstance(MockAnalyzer(), ExpressionAnalyzer)
        analyzer = make_analyzer(lambda request: chat_response("{}"))
        try:
            self.assertIsInstance(analyzer, ExpressionAnalyzer)
        finally:
            analyzer.close()

    def test_action_skills_are_loadable_for_all_states(self) -> None:
        self.assertEqual(len(SUPPORTED_ACTIONS), 13)
        for action in SUPPORTED_ACTIONS:
            with self.subTest(action=action):
                text = load_action_skill(action)
                self.assertTrue(text.strip(), f"empty skill for {action}")

    def test_expression_action_skill_content(self) -> None:
        text = load_action_skill("big_smile")
        self.assertIn("Action: Big Smile", text)
        self.assertIn("regional_scores", text)

    def test_rest_uses_general_skill_fallback(self) -> None:
        text = load_action_skill("rest")
        self.assertIn("Expression Analysis", text)
        self.assertIn("rest", text)

    def test_unknown_action_label_is_rejected(self) -> None:
        for bad in ("not_an_action", "", None, 7):
            with self.subTest(bad=bad):
                with self.assertRaises(AnalysisInputError):
                    load_action_skill(bad)  # type: ignore[arg-type]

    def test_missing_skill_dir_raises(self) -> None:
        skills_dir = self.workdir / "skills" / "actions"
        skills_dir.mkdir(parents=True)
        with self.assertRaises(AnalysisInputError):
            load_action_skill("big_smile", skills_dir)
        # rest has no per-action file either, and no general fallback here
        with self.assertRaises(AnalysisInputError):
            load_action_skill("rest", skills_dir)

    def test_examples_are_filtered_by_action(self) -> None:
        big_smile = load_examples("big_smile")
        self.assertGreaterEqual(len(big_smile), 1)
        for example in big_smile:
            self.assertEqual(example["analysis"]["action"], "big_smile")
            self.assertIn("disclaimer", example)
        rest = load_examples("rest")
        self.assertEqual([example["analysis"]["action"] for example in rest], ["rest"])
        # There is no platysma example in the knowledge base.
        self.assertEqual(load_examples("platysma"), [])

    def test_examples_missing_directory_is_best_effort(self) -> None:
        self.assertEqual(load_examples("big_smile", self.workdir / "missing"), [])

    def test_reference_excerpt(self) -> None:
        excerpt = load_reference_excerpt()
        for token in ("House-Brackmann", "Sunnybrook", "Sydney", "synkinesis"):
            self.assertIn(token, excerpt)

    def test_reference_excerpt_override_and_truncation(self) -> None:
        reference_dir = self.workdir / "reference"
        reference_dir.mkdir()
        (reference_dir / "action_definitions.md").write_text(
            "A" * 200 + "\n", encoding="utf-8"
        )
        excerpt = load_reference_excerpt(reference_dir, max_chars=50)
        self.assertIn("A", excerpt)
        self.assertIn("truncated", excerpt)
        with self.assertRaises(ValueError):
            load_reference_excerpt(reference_dir, max_chars=0)
        self.assertIn("unavailable", load_reference_excerpt(self.workdir / "missing"))

    def test_create_analyzer_mock_and_openai_modes(self) -> None:
        mock = create_analyzer(AgentConfig())
        self.assertIsInstance(mock, MockAnalyzer)

        analyzer = create_analyzer(
            make_config(), transport=httpx.MockTransport(lambda request: chat_response("{}"))
        )
        try:
            self.assertIsInstance(analyzer, OpenAICompatAnalyzer)
            self.assertEqual(analyzer.model, make_config().vlm_model)
            self.assertEqual(
                analyzer.chat_completions_url,
                "http://vllm.test:8000/v1/chat/completions",
            )
        finally:
            analyzer.close()
        with self.assertRaises(ValueError):
            create_analyzer(AgentConfig(), transport=httpx.MockTransport(lambda r: None))
        with self.assertRaises(TypeError):
            create_analyzer("not-a-config")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# JSON parsing + validation / normalization
# --------------------------------------------------------------------------- #
class ParseJsonTests(unittest.TestCase):
    def test_plain_json(self) -> None:
        payload = expression_payload()
        self.assertEqual(parse_analysis_json(json.dumps(payload)), payload)

    def test_markdown_fenced_json(self) -> None:
        payload = expression_payload()
        text = "```json\n" + json.dumps(payload) + "\n```"
        self.assertEqual(parse_analysis_json(text), payload)

    def test_invalid_content_is_rejected(self) -> None:
        for bad in ("", "   ", "totally not json", "{oops}", '["a"]', None, 42):
            with self.subTest(bad=bad):
                with self.assertRaises(AnalysisParseError):
                    parse_analysis_json(bad)


class NormalizationTests(unittest.TestCase):
    def test_valid_expression_analysis(self) -> None:
        candidate = make_candidate()
        analysis = normalize_analysis(
            expression_payload(),
            candidate,
            model="Qwen/Qwen4-35B-A3B-FP8",
            prompt_version=f"actions/big_smile@{ANALYSIS_PROMPT_VERSION}",
        )
        self.assertIsInstance(analysis, ExpressionAnalysis)
        self.assertEqual(analysis.action, "big_smile")
        self.assertEqual(analysis.clip_path, "clips/big_smile_c001.mp4")
        self.assertEqual(analysis.status, "ok")
        self.assertEqual(analysis.affected_side, "left")
        self.assertEqual(analysis.confidence, "high")
        self.assertEqual(type(analysis.regional_scores["movement_0_5"]), int)
        self.assertEqual(type(analysis.regional_scores["synkinesis_0_3"]), int)
        self.assertAlmostEqual(analysis.regional_scores["asymmetry_0_1"], 0.3)
        self.assertEqual(len(analysis.evidence_frames), 2)
        self.assertEqual(analysis.model, "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(analysis.raw, expression_payload())

    def test_valid_rest_analysis(self) -> None:
        candidate = make_candidate("rest", clip_path="clips/rest_c001.mp4")
        analysis = normalize_analysis(rest_payload(), candidate)
        self.assertEqual(sorted(analysis.regional_scores), sorted(REQUIRED_REST_KEYS))
        self.assertEqual(analysis.regional_scores["rest_cheek_0_2"], 0)

    def test_integral_floats_are_accepted_and_converted(self) -> None:
        payload = expression_payload(regional_scores={
            "movement_0_5": 4.0,
            "asymmetry_0_1": 0.25,
            "synkinesis_0_3": 1.0,
        })
        analysis = normalize_analysis(payload, make_candidate())
        self.assertEqual(analysis.regional_scores["movement_0_5"], 4)
        self.assertEqual(analysis.regional_scores["synkinesis_0_3"], 1)

    def test_reviewed_label_wins_over_model_action(self) -> None:
        payload = expression_payload(action="gentle_smile")
        analysis = normalize_analysis(payload, make_candidate("big_smile"))
        self.assertEqual(analysis.action, "big_smile")
        self.assertTrue(
            any("reviewed candidate label" in note for note in analysis.uncertainties)
        )

    def test_configured_model_wins_and_is_noted(self) -> None:
        payload = expression_payload(model="some-other-model")
        analysis = normalize_analysis(
            payload, make_candidate(), model="Qwen/Qwen4-35B-A3B-FP8"
        )
        self.assertEqual(analysis.model, "Qwen/Qwen4-35B-A3B-FP8")
        self.assertTrue(any("configured model" in note for note in analysis.uncertainties))

    def test_failed_status_requires_empty_scores(self) -> None:
        analysis = normalize_analysis(
            expression_payload(
                status="failed",
                regional_scores={},
                confidence="high",
                observations=[],
                evidence_frames=[],
            ),
            make_candidate(),
        )
        self.assertEqual(analysis.status, "failed")
        self.assertEqual(analysis.regional_scores, {})
        self.assertEqual(analysis.confidence, "low")
        self.assertTrue(any("treated as 'low'" in note for note in analysis.uncertainties))

    def test_invalid_expression_payloads_are_rejected(self) -> None:
        base = expression_payload()
        cases: dict[str, dict] = {}

        def mutate(name: str, **changes: object) -> None:
            payload = copy.deepcopy(base)
            payload.update(changes)
            cases[name] = payload

        missing_key = copy.deepcopy(base)
        del missing_key["regional_scores"]["movement_0_5"]
        cases["missing movement key"] = missing_key

        mutate("movement out of range", regional_scores={
            "movement_0_5": 6, "asymmetry_0_1": 0.1, "synkinesis_0_3": 0})
        mutate("decimal movement", regional_scores={
            "movement_0_5": 3.5, "asymmetry_0_1": 0.1, "synkinesis_0_3": 0})
        mutate("asymmetry out of range", regional_scores={
            "movement_0_5": 3, "asymmetry_0_1": 1.5, "synkinesis_0_3": 0})
        mutate("synkinesis out of range", regional_scores={
            "movement_0_5": 3, "asymmetry_0_1": 0.1, "synkinesis_0_3": 4})
        mutate("model supplied total", regional_scores={
            "movement_0_5": 3, "asymmetry_0_1": 0.1, "synkinesis_0_3": 0,
            "movement_total": 7})
        mutate("model supplied composite", regional_scores={
            "movement_0_5": 3, "asymmetry_0_1": 0.1, "synkinesis_0_3": 0,
            "sb.composite": 72})
        mutate("no observations", observations=[])
        mutate("no evidence frames", evidence_frames=[])
        mutate("bad evidence phase", evidence_frames=[
            {"time_sec": 1.0, "path": "a.jpg", "phase": "middle"}])
        mutate("negative evidence time", evidence_frames=[
            {"time_sec": -1.0, "path": "a.jpg", "phase": "peak"}])
        mutate("bad status", status="maybe")
        mutate("bad confidence", confidence="certain")
        mutate("bad affected side", affected_side="both")
        mutate("unknown top-level field", scale_totals={"HB": 2})
        mutate("non-object scores", regional_scores="nope")
        mutate("observations not strings", observations=[1, 2])
        mutate("failed with scores", status="failed")

        for name, payload in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(AnalysisValidationError):
                    normalize_analysis(payload, make_candidate())

    def test_rest_requires_rest_keys(self) -> None:
        candidate = make_candidate("rest", clip_path="clips/rest_c001.mp4")
        with self.assertRaises(AnalysisValidationError):
            normalize_analysis(
                rest_payload(
                    regional_scores={
                        "movement_0_5": 3,
                        "asymmetry_0_1": 0.1,
                        "synkinesis_0_3": 0,
                    }
                ),
                candidate,
            )

    def test_validate_regional_scores_directly(self) -> None:
        with self.assertRaises(AnalysisValidationError):
            validate_regional_scores({"movement_0_5": 2}, "big_smile")
        normalized = validate_regional_scores(
            {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 0,
             "blink_count": 4},
            "repeated_blinking",
        )
        self.assertEqual(normalized["blink_count"], 4)
        with self.assertRaises(AnalysisValidationError):
            validate_regional_scores(
                {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 0,
                 "blink_count": 12},
                "repeated_blinking",
            )

    def test_validate_evidence_frames_directly(self) -> None:
        frames = validate_evidence_frames(
            [{"time_sec": 1, "path": "a.jpg", "phase": "rest"}]
        )
        self.assertEqual(frames, [{"time_sec": 1.0, "path": "a.jpg", "phase": "rest"}])
        self.assertEqual(validate_evidence_frames(None), [])
        with self.assertRaises(AnalysisValidationError):
            validate_evidence_frames([{"time_sec": 1, "path": "", "phase": "rest"}])

    def test_failed_analysis_helper(self) -> None:
        candidate = make_candidate(clip_path=None)
        analysis = failed_analysis(candidate, "clip unreadable", model="m")
        self.assertEqual(analysis.status, "failed")
        self.assertEqual(analysis.regional_scores, {})
        self.assertEqual(analysis.clip_path, "")
        self.assertEqual(analysis.model, "m")
        self.assertIn("clip unreadable", analysis.uncertainties[0])
        self.assertEqual(analysis.raw, {"error": "clip unreadable"})


# --------------------------------------------------------------------------- #
# deterministic mock analyzer
# --------------------------------------------------------------------------- #
class MockAnalyzerTests(unittest.TestCase):
    def test_deterministic_and_input_safe(self) -> None:
        candidate = make_candidate(feature_summary={"motion_energy": 0.8})
        snapshot = candidate.to_dict()
        analyzer = MockAnalyzer()
        first = analyzer.analyze(candidate, "skill", [{"analysis": {"action": "x"}}])
        second = analyzer.analyze(candidate, "skill", [{"analysis": {"action": "x"}}])
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(candidate.to_dict(), snapshot)

    def test_every_action_produces_valid_analysis(self) -> None:
        analyzer = MockAnalyzer()
        for action in SUPPORTED_ACTIONS:
            with self.subTest(action=action):
                candidate = make_candidate(
                    action,
                    keyframes=["frames/onset.jpg", "frames/peak.jpg"],
                    feature_summary={"motion_energy": 0.6},
                )
                analysis = analyzer.analyze(candidate, "skill")
                self.assertEqual(analysis.action, action)
                self.assertEqual(analysis.status, "ok")
                self.assertIn(analysis.confidence, ("high", "moderate", "low"))
                self.assertIn(
                    analysis.affected_side,
                    ("left", "right", "bilateral", "none", "unknown"),
                )
                self.assertTrue(analysis.observations)
                # strict re-validation of the generated numbers / evidence
                validate_regional_scores(
                    analysis.regional_scores, action, status=analysis.status
                )
                validate_evidence_frames(analysis.evidence_frames)
                self.assertTrue(analysis.evidence_frames)
                self.assertEqual(analysis.model, "mock-analyzer")
                self.assertTrue(
                    analysis.prompt_version.startswith(f"actions/{action}@")
                )
                if action == "rest":
                    self.assertNotIn("movement_0_5", analysis.regional_scores)
                    self.assertNotIn("synkinesis_0_3", analysis.regional_scores)
                else:
                    for key in REQUIRED_EXPRESSION_KEYS:
                        self.assertIn(key, analysis.regional_scores)

    def test_feature_summary_drives_side_and_movement(self) -> None:
        candidate = make_candidate(
            feature_summary={
                "corner_excursion_left": 0.2,
                "corner_excursion_right": 0.9,
            }
        )
        analysis = MockAnalyzer().analyze(candidate, "skill")
        self.assertEqual(analysis.affected_side, "left")
        self.assertGreater(analysis.regional_scores["asymmetry_0_1"], 0.5)
        self.assertLessEqual(analysis.regional_scores["movement_0_5"], 4)

    def test_synkinesis_feature_is_scored(self) -> None:
        candidate = make_candidate(feature_summary={"synkinesis_eye_0_1": 1.0})
        analysis = MockAnalyzer().analyze(candidate, "skill")
        self.assertEqual(analysis.regional_scores["synkinesis_0_3"], 3)

    def test_rest_uses_rest_score_keys(self) -> None:
        candidate = make_candidate("rest", clip_path="clips/rest_c001.mp4")
        analysis = MockAnalyzer().analyze(candidate, "skill")
        self.assertEqual(sorted(analysis.regional_scores), sorted(REQUIRED_REST_KEYS))
        self.assertEqual(analysis.evidence_frames[0]["phase"], "rest")

    def test_evidence_frames_follow_keyframes(self) -> None:
        candidate = make_candidate(
            keyframes=["frames/c001/onset.jpg", "frames/c001/peak.jpg",
                       "frames/c001/offset.jpg"]
        )
        analysis = MockAnalyzer().analyze(candidate, "skill")
        self.assertEqual(
            [frame["phase"] for frame in analysis.evidence_frames],
            ["onset", "peak", "offset"],
        )

    def test_observations_make_no_clinical_claims(self) -> None:
        joined = " ".join(
            MockAnalyzer().analyze(make_candidate(), "skill").observations
        ).lower()
        self.assertIn("synthetic", joined)
        self.assertIn("not a clinical assessment", joined)
        self.assertNotIn("diagnos", joined)
        self.assertNotIn("treatment", joined)

    def test_invalid_action_raises_input_error(self) -> None:
        candidate = make_candidate()
        candidate.action = "unknown_action"  # type: ignore[misc]
        with self.assertRaises(AnalysisInputError):
            MockAnalyzer().analyze(candidate, "skill")


# --------------------------------------------------------------------------- #
# OpenAI-compatible analyzer (httpx.MockTransport, no real network)
# --------------------------------------------------------------------------- #
class OpenAICompatAnalyzerTests(WorkspaceScratchTest):
    def test_successful_analysis_request_contract(self) -> None:
        image = self.workdir / "peak.png"
        image.write_bytes(_FAKE_PNG)
        candidate = make_candidate(keyframes=[str(image)])
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(expression_payload()))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(
                candidate,
                load_action_skill("big_smile"),
                load_examples("big_smile"),
            )
        finally:
            analyzer.close()

        self.assertEqual(len(captured), 1)
        request = captured[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = request_body(request)
        self.assertEqual(body["model"], make_config().vlm_model)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["messages"][0]["role"], "system")
        system = request_system_text(request)
        self.assertIn("Action: Big Smile", system)
        self.assertIn("# Reference", system)
        user_text = request_user_text(request)
        self.assertIn("c001", user_text)
        self.assertIn("Reviewed candidate", user_text)
        self.assertIn("Synthetic calibration examples", user_text)
        self.assertIn("movement_0_5", user_text)
        expected_uri = "data:image/png;base64," + base64.b64encode(_FAKE_PNG).decode(
            "ascii"
        )
        self.assertEqual(request_image_urls(request), [expected_uri])

        self.assertIsInstance(analysis, ExpressionAnalysis)
        self.assertEqual(analysis.action, "big_smile")
        self.assertEqual(analysis.status, "ok")
        self.assertEqual(analysis.affected_side, "left")
        self.assertEqual(analysis.clip_path, "clips/big_smile_c001.mp4")
        self.assertEqual(analysis.model, make_config().vlm_model)
        self.assertEqual(
            analysis.prompt_version, f"actions/big_smile@{ANALYSIS_PROMPT_VERSION}"
        )
        self.assertEqual(type(analysis.regional_scores["movement_0_5"]), int)
        self.assertFalse(
            any("No keyframe images" in note for note in analysis.uncertainties)
        )

    def test_authorization_header(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(expression_payload()))

        analyzer = make_analyzer(handler, api_key="secret-token")
        try:
            analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()
        self.assertEqual(
            captured[0].headers.get("authorization"), "Bearer secret-token"
        )

    def test_parse_failure_is_retried_with_reference_and_examples(self) -> None:
        calls = {"n": 0}
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            captured.append(request)
            if calls["n"] == 1:
                return chat_response("I am sorry, I cannot produce JSON.")
            return chat_response(json.dumps(expression_payload()))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(
                make_candidate(), load_action_skill("big_smile"), load_examples("big_smile")
            )
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "ok")
        retry_text = request_user_text(captured[1]).lower()
        self.assertIn("retry instruction", retry_text)
        self.assertIn("reference (retry)", retry_text)
        self.assertIn("examples", retry_text)
        self.assertNotIn("retry instruction", request_user_text(captured[0]).lower())

    def test_validation_failure_is_retried_then_succeeds(self) -> None:
        calls = {"n": 0}
        bad = expression_payload(regional_scores={
            "movement_0_5": 3.5,
            "asymmetry_0_1": 0.2,
            "synkinesis_0_3": 0,
        })

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            content = bad if calls["n"] == 1 else expression_payload()
            return chat_response(json.dumps(content))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "ok")
        self.assertEqual(analysis.regional_scores["movement_0_5"], 4)

    def test_confidence_low_is_retried_then_succeeds(self) -> None:
        calls = {"n": 0}
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            captured.append(request)
            confidence = "low" if calls["n"] == 1 else "high"
            return chat_response(json.dumps(expression_payload(confidence=confidence)))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.confidence, "high")
        self.assertEqual(analysis.status, "ok")
        self.assertIn("retry instruction", request_user_text(captured[1]).lower())

    def test_persistent_low_confidence_becomes_low_confidence_status(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response(json.dumps(expression_payload(confidence="low")))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "low_confidence")
        self.assertEqual(analysis.confidence, "low")
        self.assertTrue(
            any("remained low" in note for note in analysis.uncertainties)
        )

    def test_low_confidence_then_failed_retry_keeps_first_provisional(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return chat_response(json.dumps(expression_payload(confidence="low")))
            return chat_response("not json")

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "low_confidence")
        self.assertTrue(
            any("Retry with examples/reference failed" in note
                for note in analysis.uncertainties)
        )

    def test_failed_model_status_stays_failed_when_retry_fails(self) -> None:
        calls = {"n": 0}
        model_failed = expression_payload(
            status="failed",
            regional_scores={},
            confidence="low",
            observations=[],
            evidence_frames=[],
        )

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return chat_response(json.dumps(model_failed))
            return chat_response("still not json")

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "failed")
        self.assertEqual(analysis.regional_scores, {})
        self.assertTrue(
            any("Retry with examples/reference failed" in note
                for note in analysis.uncertainties)
        )

    def test_persistent_parse_failure_returns_failed_analysis(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response("{not json")

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "failed")
        self.assertEqual(analysis.regional_scores, {})
        self.assertEqual(analysis.model, make_config().vlm_model)
        self.assertIn("Analysis failed", analysis.uncertainties[0])
        self.assertIn("JSON", analysis.uncertainties[0])

    def test_http_error_returns_failed_analysis_without_raising(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(500, text="GPU overloaded")

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(make_candidate(), load_action_skill("big_smile"), [])
        finally:
            analyzer.close()

        self.assertEqual(calls["n"], 2)
        self.assertEqual(analysis.status, "failed")
        self.assertIn("HTTP 500", analysis.uncertainties[0])
        self.assertEqual(analysis.regional_scores, {})

    def test_missing_keyframe_is_skipped_with_a_note(self) -> None:
        candidate = make_candidate(keyframes=["definitely/missing-keyframe.jpg"])
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(expression_payload()))

        analyzer = make_analyzer(handler)
        try:
            analysis = analyzer.analyze(
                candidate, load_action_skill("big_smile"), load_examples("big_smile")
            )
        finally:
            analyzer.close()

        self.assertEqual(request_image_urls(captured[0]), [])
        self.assertTrue(any("not found" in note for note in analysis.uncertainties))
        self.assertEqual(analysis.status, "ok")

    def test_http_url_keyframes_are_passed_through(self) -> None:
        candidate = make_candidate(
            keyframes=["https://example.test/peak.jpg",
                       "data:image/jpeg;base64,ZmFrZQ=="]
        )
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(expression_payload()))

        analyzer = make_analyzer(handler)
        try:
            analyzer.analyze(candidate, load_action_skill("big_smile"), [])
        finally:
            analyzer.close()
        self.assertEqual(
            request_image_urls(captured[0]),
            ["https://example.test/peak.jpg", "data:image/jpeg;base64,ZmFrZQ=="],
        )

    def test_invalid_construction_and_lifecycle(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatAnalyzer(make_config(), base_url="vllm:8000/v1")
        with self.assertRaises(ValueError):
            OpenAICompatAnalyzer(make_config(), model="   ")
        with self.assertRaises(ValueError):
            OpenAICompatAnalyzer(make_config(), max_images=-1)
        analyzer = make_analyzer(lambda request: chat_response("{}"))
        analyzer.close()
        analyzer.close()  # idempotent
        with make_analyzer(lambda request: chat_response("{}")) as context:
            self.assertIsInstance(context, OpenAICompatAnalyzer)


# --------------------------------------------------------------------------- #
# batch orchestration
# --------------------------------------------------------------------------- #
class AnalyzeCandidatesTests(WorkspaceScratchTest):
    def test_only_approved_and_edited_candidates_are_analyzed(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001", "approved"),
            make_candidate("gentle_smile", "c002", "pending"),
            make_candidate("lip_pucker", "c003", "rejected"),
            make_candidate("raise_eyebrows", "c004", "edited"),
        ]
        analyzer = RecordingAnalyzer()
        results = analyze_candidates(candidates, make_config(vlm_mode="mock"), analyzer)

        self.assertEqual(ANALYZABLE_REVIEW_STATUSES, ("approved", "edited"))
        self.assertEqual(len(results), 2)
        self.assertEqual(
            [analysis.clip_path for analysis in results],
            [candidates[0].clip_path, candidates[3].clip_path],
        )
        self.assertEqual({call[0] for call in analyzer.calls}, {"c001", "c004"})
        self.assertEqual([analysis.status for analysis in results], ["ok", "ok"])

    def test_pending_candidate_refusal_returns_empty(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001", "pending"),
            make_candidate("gentle_smile", "c002", "rejected"),
        ]
        analyzer = RecordingAnalyzer()
        self.assertEqual(analyze_candidates(candidates, make_config(), analyzer), [])
        self.assertEqual(analyzer.calls, [])

    def test_empty_candidate_list(self) -> None:
        self.assertEqual(analyze_candidates([], make_config(), RecordingAnalyzer()), [])

    def test_parallel_results_are_order_stable(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001", clip_path="clips/c001.mp4"),
            make_candidate("gentle_smile", "c002", clip_path="clips/c002.mp4"),
            make_candidate("lip_pucker", "c003", clip_path="clips/c003.mp4"),
            make_candidate("raise_eyebrows", "c004", clip_path="clips/c004.mp4"),
        ]
        # Reverse-ish delays: completion order is the opposite of input order.
        analyzer = RecordingAnalyzer(
            delays={"c001": 0.08, "c002": 0.05, "c003": 0.03, "c004": 0.01}
        )
        results = analyze_candidates(candidates, make_config(max_workers=4), analyzer)

        expected = [candidate.clip_path for candidate in candidates]
        self.assertEqual([analysis.clip_path for analysis in results], expected)
        self.assertGreaterEqual(analyzer.max_active, 2, "analyses did not run in parallel")

    def test_max_workers_bounds_concurrency(self) -> None:
        candidates = [
            make_candidate("big_smile", f"c00{index}", clip_path=f"clips/c00{index}.mp4")
            for index in range(1, 5)
        ]
        analyzer = RecordingAnalyzer(
            delays={candidate.candidate_id: 0.03 for candidate in candidates}
        )
        results = analyze_candidates(candidates, make_config(max_workers=2), analyzer)
        self.assertEqual(len(results), 4)
        self.assertLessEqual(analyzer.max_active, 2)

    def test_failed_clip_is_isolated_with_failed_status(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001", clip_path="clips/c001.mp4"),
            make_candidate("gentle_smile", "c002", clip_path="clips/c002.mp4"),
            make_candidate("lip_pucker", "c003", clip_path="clips/c003.mp4"),
        ]
        analyzer = RecordingAnalyzer(failures=("c002",))
        results = analyze_candidates(candidates, make_config(), analyzer)

        self.assertEqual(len(results), 3)
        self.assertEqual(
            [analysis.status for analysis in results], ["ok", "failed", "ok"]
        )
        failed = results[1]
        self.assertEqual(failed.action, "gentle_smile")
        self.assertEqual(failed.regional_scores, {})
        self.assertEqual(failed.confidence, "low")
        self.assertTrue(
            any("Unhandled analyzer error" in note and "boom: c002" in note
                for note in failed.uncertainties)
        )

    def test_invalid_action_candidate_is_isolated(self) -> None:
        candidates = [
            make_candidate("not_an_action", "c001"),
            make_candidate("big_smile", "c002"),
        ]
        analyzer = RecordingAnalyzer()
        results = analyze_candidates(candidates, make_config(), analyzer)
        self.assertEqual(results[0].status, "failed")
        self.assertIn("Cannot load the action skill", results[0].uncertainties[0])
        self.assertEqual(results[1].status, "ok")
        self.assertEqual([call[0] for call in analyzer.calls], ["c002"])

    def test_default_analyzer_is_created_from_config(self) -> None:
        candidates = [make_candidate("big_smile", "c001")]
        results = analyze_candidates(candidates, AgentConfig(vlm_mode="mock"))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "ok")
        self.assertEqual(results[0].model, "mock-analyzer")

    def test_provided_analyzer_is_not_closed(self) -> None:
        analyzer = RecordingAnalyzer()
        analyze_candidates([make_candidate("big_smile", "c001")], make_config(), analyzer)
        self.assertFalse(analyzer.closed)

    def test_skill_text_and_examples_are_passed_to_the_analyzer(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001"),
            make_candidate("platysma", "c002"),
        ]
        analyzer = RecordingAnalyzer()
        analyze_candidates(candidates, make_config(), analyzer)
        calls = {call[0]: call for call in analyzer.calls}
        self.assertIn("Action: Big Smile", calls["c001"][2])
        self.assertGreaterEqual(len(calls["c001"][3]), 1)
        self.assertEqual(calls["c001"][3][0]["analysis"]["action"], "big_smile")
        self.assertIn("Action: Platysma", calls["c002"][2])
        self.assertEqual(calls["c002"][3], [])

    def test_candidates_are_not_mutated(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001"),
            make_candidate("gentle_smile", "c002", "edited"),
        ]
        snapshot = [candidate.to_dict() for candidate in candidates]
        analyze_candidates(candidates, make_config(), RecordingAnalyzer())
        self.assertEqual([candidate.to_dict() for candidate in candidates], snapshot)

    def test_openai_transport_failed_clip_is_isolated(self) -> None:
        candidates = [
            make_candidate("big_smile", "c001", clip_path="clips/c001.mp4"),
            make_candidate("forced_eye_closure", "c002", clip_path="clips/c002.mp4"),
        ]
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            user_text = request_user_text(request)
            if "c002" in user_text:
                return chat_response("this is not JSON")
            return chat_response(json.dumps(expression_payload(clip_path="clips/c001.mp4")))

        analyzer = make_analyzer(handler)
        try:
            results = analyze_candidates(candidates, make_config(), analyzer)
        finally:
            analyzer.close()

        self.assertEqual([analysis.status for analysis in results], ["ok", "failed"])
        self.assertEqual(results[0].clip_path, "clips/c001.mp4")
        self.assertEqual(results[1].clip_path, "clips/c002.mp4")
        self.assertEqual(results[1].regional_scores, {})
        self.assertIn("Analysis failed", results[1].uncertainties[0])
        # c001: one call; c002: first pass + one retry.
        self.assertEqual(calls["n"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
