"""Tests for the T5 VLM adapter (schema / mock client / vLLM client / prompts).

Standard library ``unittest`` only (pytest is not installed). No real network
request is ever made: the OpenAI-compatible client is exercised through
``httpx.MockTransport``. Run from the repo root:

    python -m unittest discover -s tests -p "test_vlm.py" -v

Scratch files are written below ``tests/_tmp_artifacts`` (workspace-local)
because the restricted Windows sandbox does not allow writes to the system TEMP
directory.
"""

from __future__ import annotations

import base64
import copy
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

import httpx

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.core import AppConfig  # noqa: E402
from fp.vlm import (  # noqa: E402
    DEFAULT_MODEL,
    DERIVED_ITEM_IDS,
    ITEM_IDS,
    PROMPT_SCALES,
    VLM_ITEM_IDS,
    MockVLMClient,
    OpenAICompatVLMClient,
    VLMClient,
    VLMInputError,
    VLMResponseError,
    VLMSchemaError,
    VLMTimeoutError,
    canonical_scale,
    create_vlm_client,
    get_item_spec,
    is_known_item_id,
    is_vlm_item_id,
    load_prompt,
    normalize_vlm_output,
    parse_vlm_json,
    prompt_hash,
    prompt_path,
    prompt_version,
    prompts_dir,
    to_scale_score,
    validate_vlm_output,
    vlm_item_ids,
)

_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"

#: Minimal segment fixture used to drive deterministic mock evidence times.
SEGMENTS = [
    {"segment_id": "seg-rest", "label": "rest", "start_sec": 0.0, "end_sec": 3.0},
    {
        "segment_id": "seg-smile",
        "label": "big_smile",
        "start_sec": 12.0,
        "end_sec": 15.0,
    },
]
CONTEXT = {"segments": SEGMENTS, "video_id": "vid-test-001"}

#: The exact unified item ids required by docs/04_task_breakdown.md section 3.1.
EXPECTED_ITEM_IDS = {
    "HB": ["hb.grade", "hb.rest_symmetry", "hb.voluntary_motion", "hb.synkinesis"],
    "Sunnybrook": [
        "sb.rest_eye",
        "sb.rest_cheek",
        "sb.rest_mouth",
        "sb.vol_forehead",
        "sb.vol_eye_closure",
        "sb.vol_smile",
        "sb.vol_snarl",
        "sb.vol_lip_pucker",
        "sb.synk_forehead",
        "sb.synk_eye_closure",
        "sb.synk_smile",
        "sb.synk_snarl",
        "sb.synk_lip_pucker",
        "sb.composite",
    ],
    "Sydney": [
        "syd.temporal",
        "syd.zygomatic",
        "syd.buccal",
        "syd.marginal_mandibular",
        "syd.cervical",
        "syd.synkinesis",
        "syd.movement_total",
    ],
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def mock_payload(scale: str, scenario: str = "normal") -> dict:
    """Return a deep copy of the mock payload for *scale* / *scenario*."""
    return copy.deepcopy(MockVLMClient(scenario).score(scale, CONTEXT))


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


def make_client(handler, **overrides: object) -> OpenAICompatVLMClient:
    """Build the vLLM client with an in-memory transport (no network)."""
    options: dict[str, object] = {
        "base_url": "http://vllm.test:8000/v1",
        "transport": httpx.MockTransport(handler),
        "retry_backoff_sec": 0.0,
    }
    options.update(overrides)
    return OpenAICompatVLMClient(**options)  # type: ignore[arg-type]


def first_user_text(request_payload: dict) -> str:
    """Return the concatenated text parts of the user message."""
    parts = []
    for part in request_payload["messages"][1]["content"]:
        if part.get("type") == "text":
            parts.append(part["text"])
    return "\n".join(parts)


def image_urls(request_payload: dict) -> list[str]:
    return [
        part["image_url"]["url"]
        for part in request_payload["messages"][1]["content"]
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


# --------------------------------------------------------------------------- #
# item registry
# --------------------------------------------------------------------------- #
class ItemRegistryTests(unittest.TestCase):
    def test_item_ids_match_docs_04_section_3_1(self) -> None:
        self.assertEqual(ITEM_IDS, EXPECTED_ITEM_IDS)
        self.assertEqual(list(ITEM_IDS), ["HB", "Sunnybrook", "Sydney"])

    def test_derived_totals_are_excluded_from_vlm_items(self) -> None:
        self.assertEqual(DERIVED_ITEM_IDS, frozenset({"sb.composite", "syd.movement_total"}))
        for scale, ids in ITEM_IDS.items():
            derived_in_scale = [item for item in DERIVED_ITEM_IDS if item in ids]
            for derived in derived_in_scale:
                self.assertNotIn(derived, VLM_ITEM_IDS[scale])
            self.assertEqual(
                len(VLM_ITEM_IDS[scale]), len(ids) - len(derived_in_scale)
            )
        self.assertEqual(len(VLM_ITEM_IDS["Sunnybrook"]), 13)
        self.assertEqual(len(VLM_ITEM_IDS["Sydney"]), 6)

    def test_item_helpers(self) -> None:
        self.assertEqual(vlm_item_ids("HB"), EXPECTED_ITEM_IDS["HB"])
        self.assertNotIn("sb.composite", vlm_item_ids("Sunnybrook"))
        self.assertTrue(is_known_item_id("sb.composite"))
        self.assertFalse(is_vlm_item_id("Sunnybrook", "sb.composite"))
        self.assertTrue(is_vlm_item_id("Sunnybrook", "sb.vol_smile"))
        self.assertFalse(is_known_item_id("hb.motion"))
        spec = get_item_spec("hb.grade")
        self.assertEqual((spec.min_value, spec.max_value, spec.step), (1, 6, 1))
        self.assertTrue(get_item_spec("syd.movement_total").derived)
        with self.assertRaises(VLMSchemaError):
            get_item_spec("not.an.item")

    def test_canonical_scale_aliases(self) -> None:
        self.assertEqual(canonical_scale("HB"), "HB")
        self.assertEqual(canonical_scale("hb"), "HB")
        self.assertEqual(canonical_scale("sunnybrook"), "Sunnybrook")
        self.assertEqual(canonical_scale(" Sydney "), "Sydney")
        for bad in ("eFACE", "", None, 3):
            with self.assertRaises(VLMSchemaError):
                canonical_scale(bad)


# --------------------------------------------------------------------------- #
# prompt files
# --------------------------------------------------------------------------- #
class PromptFileTests(unittest.TestCase):
    def test_prompt_files_exist_for_all_scales(self) -> None:
        self.assertEqual(PROMPT_SCALES, ("HB", "Sunnybrook", "Sydney"))
        for scale in PROMPT_SCALES:
            path = prompt_path(scale)
            self.assertTrue(path.is_file(), f"missing prompt file: {path}")
            self.assertEqual(path.parent, prompts_dir())

    def test_prompt_text_contains_items_and_contract(self) -> None:
        for scale in PROMPT_SCALES:
            text = load_prompt(scale)
            self.assertTrue(text.strip(), f"empty prompt for {scale}")
            for item_id in vlm_item_ids(scale):
                self.assertIn(item_id, text, f"{scale} prompt misses {item_id}")
            for required in ("evidence_times", "missing", "confidence", "attempted"):
                self.assertIn(required, text.lower() if required != "evidence_times" else text)

    def test_prompt_scale_specific_rules(self) -> None:
        hb = load_prompt("HB")
        self.assertIn("House–Brackmann", hb)
        self.assertIn("1, 2, 3, 4, 5, 6", hb)

        sb = load_prompt("Sunnybrook")
        self.assertIn("sb.composite", sb)
        self.assertIn("do **not** compute", sb.lower())

        syd = load_prompt("Sydney")
        self.assertIn("synkinesis", syd.lower())
        self.assertIn("0–3", syd)
        self.assertIn("0–15", syd)
        self.assertIn("never", syd.lower())
        self.assertIn("syd.movement_total", syd)

    def test_prompt_versions_are_traceable(self) -> None:
        for scale in PROMPT_SCALES:
            digest = prompt_hash(scale)
            self.assertEqual(len(digest), 16)
            version = prompt_version(scale)
            self.assertTrue(version.startswith("v0.1+"))
            self.assertIn(digest[:8], version)
        with self.assertRaises(VLMSchemaError):
            load_prompt("eFACE")

    def test_prompt_dir_override(self) -> None:
        directory = _TMP_ROOT / uuid.uuid4().hex
        directory.mkdir(parents=True, exist_ok=True)
        try:
            (directory / "hb.md").write_text("custom hb prompt", encoding="utf-8")
            self.assertEqual(load_prompt("HB", directory), "custom hb prompt")
        finally:
            shutil.rmtree(directory, ignore_errors=True)


# --------------------------------------------------------------------------- #
# mock client
# --------------------------------------------------------------------------- #
class MockClientTests(unittest.TestCase):
    def test_implements_protocol(self) -> None:
        client = MockVLMClient()
        self.assertIsInstance(client, VLMClient)
        self.assertEqual(client.model_id, "mock-qwen4-35b-a3b")
        self.assertTrue(client.prompt_version)

    def test_all_scales_and_scenarios_are_schema_valid(self) -> None:
        for scale in EXPECTED_ITEM_IDS:
            for scenario in ("normal", "abnormal", "severe", "missing"):
                with self.subTest(scale=scale, scenario=scenario):
                    payload = MockVLMClient(scenario).score(scale, CONTEXT)
                    self.assertEqual(payload["scale"], scale)
                    validate_vlm_output(payload, scale)
                    self.assertEqual(
                        [item["item_id"] for item in payload["items"]],
                        VLM_ITEM_IDS[scale],
                    )
                    self.assertIsInstance(payload["notes"], str)
                    for item in payload["items"]:
                        self.assertIn(item["confidence"], ("high", "moderate", "low"))
                        self.assertIsInstance(item["rationale"], str)
                        self.assertIsInstance(item["missing"], bool)
                        if item["missing"]:
                            self.assertIsNone(item["value"])
                            self.assertEqual(item["evidence_times"], [])
                        else:
                            self.assertIsNotNone(item["value"])
                            self.assertTrue(item["evidence_times"])
                            self.assertTrue(item["rationale"].strip())

    def test_scenario_override_and_default(self) -> None:
        client = MockVLMClient(default_scenario="normal")
        default_payload = client.score("HB", CONTEXT)
        self.assertEqual(
            self._value(default_payload, "hb.grade"), 1
        )
        abnormal = client.score("HB", {**CONTEXT, "scenario": "abnormal"})
        self.assertEqual(self._value(abnormal, "hb.grade"), 3)
        with self.assertRaises(VLMInputError):
            client.score("HB", {**CONTEXT, "scenario": "impossible"})
        with self.assertRaises(ValueError):
            MockVLMClient(default_scenario="impossible")

    def test_deterministic_and_mutation_safe(self) -> None:
        client = MockVLMClient("abnormal")
        first = client.score("Sunnybrook", CONTEXT)
        second = client.score("Sunnybrook", CONTEXT)
        self.assertEqual(first, second)
        first["items"][0]["value"] = 99
        self.assertNotEqual(client.score("Sunnybrook", CONTEXT)["items"][0]["value"], 99)

    def test_severe_cases_are_attempted_not_excluded(self) -> None:
        hb = MockVLMClient("severe").score("HB", CONTEXT)
        self.assertEqual(self._value(hb, "hb.grade"), 6)
        # maximal voluntary-movement impairment (3), flagged as observed not missing
        self.assertEqual(self._value(hb, "hb.voluntary_motion"), 3)
        self.assertFalse(self._item(hb, "hb.voluntary_motion")["missing"])
        syd = MockVLMClient("severe").score("Sydney", CONTEXT)
        # attempted-but-no-movement is scored 0, never marked missing (B5)
        for item_id in (
            "syd.temporal",
            "syd.zygomatic",
            "syd.buccal",
            "syd.marginal_mandibular",
            "syd.cervical",
        ):
            self.assertEqual(self._value(syd, item_id), 0, item_id)
            self.assertFalse(self._item(syd, item_id)["missing"])
        self.assertEqual(syd["synkinesis"], 0)

    def test_missing_scenario_flags_items(self) -> None:
        for scale in EXPECTED_ITEM_IDS:
            payload = MockVLMClient("missing").score(scale, CONTEXT)
            missing = [item for item in payload["items"] if item["missing"]]
            self.assertTrue(missing, f"{scale} missing scenario has no missing item")
            validate_vlm_output(payload, scale)

    def test_evidence_times_come_from_segments(self) -> None:
        payload = MockVLMClient("normal").score("Sunnybrook", CONTEXT)
        smile = self._item(payload, "sb.vol_smile")
        self.assertEqual(smile["evidence_times"], [[12.0, 15.0]])
        rest = self._item(payload, "sb.rest_eye")
        self.assertEqual(rest["evidence_times"], [[0.0, 3.0]])

    def test_sydney_payload_has_separate_synkinesis(self) -> None:
        payload = MockVLMClient("abnormal").score("Sydney", CONTEXT)
        self.assertEqual(payload["synkinesis"], 1)
        regions = ["syd.temporal", "syd.zygomatic", "syd.buccal",
                   "syd.marginal_mandibular", "syd.cervical"]
        region_sum = sum(self._value(payload, item_id) for item_id in regions)
        self.assertEqual(region_sum, 11)
        self.assertEqual(payload["synkinesis"], 1)
        self.assertNotIn("syd.movement_total", [item["item_id"] for item in payload["items"]])

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _item(payload: dict, item_id: str) -> dict:
        return next(item for item in payload["items"] if item["item_id"] == item_id)

    @classmethod
    def _value(cls, payload: dict, item_id: str):
        return cls._item(payload, item_id)["value"]


# --------------------------------------------------------------------------- #
# schema validation
# --------------------------------------------------------------------------- #
class SchemaValidationTests(unittest.TestCase):
    def test_all_mock_payloads_pass_validation(self) -> None:
        for scale, scenarios in {
            "HB": ("normal", "abnormal", "severe", "missing"),
            "Sunnybrook": ("normal", "abnormal", "severe", "missing"),
            "Sydney": ("normal", "abnormal", "severe", "missing"),
        }.items():
            for scenario in scenarios:
                payload = mock_payload(scale, scenario)
                self.assertIs(validate_vlm_output(payload, scale), payload)

    def test_scale_mismatch_and_unsupported_scale(self) -> None:
        payload = mock_payload("HB")
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload, "Sunnybrook")
        payload["scale"] = "eFACE"
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_unknown_item_id_is_rejected(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["item_id"] = "hb.motion"
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("hb.motion", str(ctx.exception))

    def test_cross_scale_item_is_rejected(self) -> None:
        payload = mock_payload("Sunnybrook")
        payload["items"].append(copy.deepcopy(mock_payload("HB")["items"][0]))
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("hb.grade", str(ctx.exception))

    def test_derived_total_is_rejected(self) -> None:
        payload = mock_payload("Sydney")
        payload["items"].append(
            {
                "item_id": "syd.movement_total",
                "value": 15,
                "confidence": "high",
                "rationale": "sum",
                "evidence_times": [[0.0, 1.0]],
                "missing": False,
            }
        )
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("derived", str(ctx.exception))

    def test_duplicate_item_is_rejected(self) -> None:
        payload = mock_payload("HB")
        payload["items"].append(copy.deepcopy(payload["items"][0]))
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("duplicate", str(ctx.exception))

    def test_out_of_range_value_is_rejected(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["value"] = 9
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("hb.grade", str(ctx.exception))
        self.assertIn("range", str(ctx.exception))

    def test_invalid_step_is_rejected(self) -> None:
        sunnybrook = mock_payload("Sunnybrook")
        next(i for i in sunnybrook["items"] if i["item_id"] == "sb.vol_smile")["value"] = 2.5
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(sunnybrook)

        sydney = mock_payload("Sydney")
        next(i for i in sydney["items"] if i["item_id"] == "syd.buccal")["value"] = 1.5
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(sydney)

    def test_scored_item_needs_evidence(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["evidence_times"] = []
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("evidence_times", str(ctx.exception))

    def test_scored_item_needs_rationale(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["rationale"] = "   "
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_missing_item_rules(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["missing"] = True
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

        payload = mock_payload("HB")
        payload["items"][0].update({"missing": True, "value": None})
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_bad_confidence_is_rejected(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0]["confidence"] = "certain"
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_bad_evidence_shapes_are_rejected(self) -> None:
        for evidence in (["not-a-time"], [[1.0, 0.5]], [[-2.0, 3.0]], [[1.0, 2.0, 3.0]]):
            payload = mock_payload("HB")
            payload["items"][0]["evidence_times"] = evidence
            with self.subTest(evidence=evidence):
                with self.assertRaises(VLMSchemaError):
                    validate_vlm_output(payload)

    def test_structural_errors(self) -> None:
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(["not", "an", "object"])
        payload = mock_payload("HB")
        payload["items"] = "nope"
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)
        payload = mock_payload("HB")
        payload["items"] = []
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)
        payload = mock_payload("HB")
        payload["notes"] = 42
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_require_all_items_false_allows_subsets(self) -> None:
        payload = mock_payload("HB")
        payload["items"] = payload["items"][:1]
        validate_vlm_output(payload, require_all_items=False)
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("incomplete", str(ctx.exception))


# --------------------------------------------------------------------------- #
# Sydney: movement and synkinesis must stay separate (B1)
# --------------------------------------------------------------------------- #
class SydneySeparationTests(unittest.TestCase):
    REGIONS = (
        "syd.temporal",
        "syd.zygomatic",
        "syd.buccal",
        "syd.marginal_mandibular",
        "syd.cervical",
    )

    def _region_sum(self, payload: dict) -> float:
        return sum(
            item["value"]
            for item in payload["items"]
            if item["item_id"] in self.REGIONS
        )

    def test_movement_and_synkinesis_are_reported_separately(self) -> None:
        payload = mock_payload("Sydney", "abnormal")
        validate_vlm_output(payload)
        movement = self._region_sum(payload)
        self.assertEqual(movement, 11)
        self.assertEqual(payload["synkinesis"], 1)
        # The synkinesis score must not be folded into movement: 11, not 12.
        self.assertNotEqual(movement, 11 + payload["synkinesis"])
        score = to_scale_score(payload)
        self.assertIsNone(score.total)
        self.assertEqual(score.synkinesis_total, 1)
        self.assertEqual(len(score.items), 6)

    def test_synkinesis_field_required(self) -> None:
        payload = mock_payload("Sydney")
        del payload["synkinesis"]
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("synkinesis", str(ctx.exception))

    def test_synkinesis_must_match_item(self) -> None:
        payload = mock_payload("Sydney")
        payload["synkinesis"] = 3
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        self.assertIn("disagrees", str(ctx.exception))

    def test_synkinesis_out_of_range(self) -> None:
        payload = mock_payload("Sydney")
        payload["items"][-1]["value"] = 4
        payload["synkinesis"] = 4
        with self.assertRaises(VLMSchemaError):
            validate_vlm_output(payload)

    def test_combined_0_18_total_is_rejected(self) -> None:
        payload = mock_payload("Sydney")
        payload["items"].append(
            {
                "item_id": "syd.movement_total",
                "value": 18,
                "confidence": "high",
                "rationale": "movement + synkinesis",
                "evidence_times": [[0.0, 1.0]],
                "missing": False,
            }
        )
        with self.assertRaises(VLMSchemaError) as ctx:
            validate_vlm_output(payload)
        message = str(ctx.exception)
        self.assertIn("syd.movement_total", message)

    def test_missing_synkinesis_item_is_allowed_when_flagged(self) -> None:
        payload = mock_payload("Sydney", "missing")
        self.assertIsNone(payload["synkinesis"])
        validate_vlm_output(payload)

    def test_normal_sydney_is_15_plus_0(self) -> None:
        payload = mock_payload("Sydney", "normal")
        self.assertEqual(self._region_sum(payload), 15)
        self.assertEqual(payload["synkinesis"], 0)


# --------------------------------------------------------------------------- #
# normalization (partial / sloppy model output)
# --------------------------------------------------------------------------- #
class NormalizeTests(unittest.TestCase):
    def test_absent_items_are_filled_as_missing(self) -> None:
        payload = mock_payload("HB")
        payload["items"] = [
            item for item in payload["items"] if item["item_id"] != "hb.synkinesis"
        ]
        normalized = normalize_vlm_output(payload, "HB")
        validate_vlm_output(normalized, "HB")
        item = next(i for i in normalized["items"] if i["item_id"] == "hb.synkinesis")
        self.assertTrue(item["missing"])
        self.assertIsNone(item["value"])
        self.assertEqual(item["evidence_times"], [])
        self.assertIn("hb.synkinesis", normalized["notes"])

    def test_derived_item_is_dropped_not_fatal(self) -> None:
        payload = mock_payload("Sunnybrook")
        payload["items"].append(
            {
                "item_id": "sb.composite",
                "value": 78,
                "confidence": "high",
                "rationale": "computed",
                "evidence_times": [[0.0, 1.0]],
                "missing": False,
            }
        )
        normalized = normalize_vlm_output(payload, "Sunnybrook")
        validate_vlm_output(normalized, "Sunnybrook")
        self.assertNotIn(
            "sb.composite", [item["item_id"] for item in normalized["items"]]
        )
        self.assertIn("dropped", normalized["notes"])

    def test_value_null_forces_missing(self) -> None:
        payload = mock_payload("HB")
        payload["items"][0].update({"value": None, "missing": False})
        normalized = normalize_vlm_output(payload, "HB")
        validate_vlm_output(normalized, "HB")
        self.assertTrue(normalized["items"][0]["missing"])

    def test_normalizer_does_not_mutate_input(self) -> None:
        payload = mock_payload("HB")
        snapshot = copy.deepcopy(payload)
        normalize_vlm_output(payload, "HB")
        self.assertEqual(payload, snapshot)


# --------------------------------------------------------------------------- #
# JSON parsing
# --------------------------------------------------------------------------- #
class ParseJsonTests(unittest.TestCase):
    def test_plain_json(self) -> None:
        payload = mock_payload("HB")
        self.assertEqual(parse_vlm_json(json.dumps(payload)), payload)

    def test_markdown_fenced_json(self) -> None:
        payload = mock_payload("HB")
        text = "Here is the result:\n```json\n" + json.dumps(payload) + "\n```\nDone."
        self.assertEqual(parse_vlm_json(text), payload)

    def test_surrounding_prose_and_braces_in_strings(self) -> None:
        payload = mock_payload("HB")
        payload["notes"] = "brace } inside a string {"
        text = "Prefix prose {not json} then " + json.dumps(payload) + " trailing"
        self.assertEqual(parse_vlm_json(text), payload)

    def test_bad_json_raises_response_error(self) -> None:
        for bad in ("totally not json", "{oops}", '["a", "b"]'):
            with self.subTest(bad=bad):
                with self.assertRaises(VLMResponseError):
                    parse_vlm_json(bad)

    def test_unbalanced_json_raises(self) -> None:
        with self.assertRaises(VLMResponseError):
            parse_vlm_json('{"scale": "HB", "items": [')

    def test_non_string_content_raises(self) -> None:
        with self.assertRaises(VLMResponseError):
            parse_vlm_json(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# OpenAI-compatible client (httpx.MockTransport, no real network)
# --------------------------------------------------------------------------- #
class OpenAIClientTests(unittest.TestCase):
    def test_implements_protocol_and_defaults(self) -> None:
        client = make_client(lambda request: chat_response("{}"))
        try:
            self.assertIsInstance(client, VLMClient)
            self.assertEqual(client.model, DEFAULT_MODEL)
            self.assertEqual(client.model_id, "Qwen/Qwen4-35B-A3B")
            self.assertEqual(
                client.chat_completions_url,
                "http://vllm.test:8000/v1/chat/completions",
            )
        finally:
            client.close()

    def test_successful_scoring_and_request_contract(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(mock_payload("HB", "abnormal")))

        client = make_client(handler)
        try:
            payload = client.score(
                "HB",
                {
                    "video_id": "vid-1",
                    "clinical_context": {"affected_side": "right"},
                    "measurements": [{"name": "brow_height_delta", "value": 1.2}],
                    "segments": SEGMENTS,
                    "keyframes": [
                        "https://example.com/peak.jpg",
                        {"base64": "ZmFrZQ==", "mime_type": "image/png"},
                    ],
                },
            )
        finally:
            client.close()

        self.assertEqual(payload["scale"], "HB")
        validate_vlm_output(payload, "HB")
        self.assertEqual(len(captured), 1)
        request = captured[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["model"], DEFAULT_MODEL)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["seed"], 0)
        self.assertNotIn("response_format", body)

        messages = body["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], load_prompt("HB"))
        self.assertEqual(messages[1]["role"], "user")
        text = first_user_text(body)
        self.assertIn("brow_height_delta", text)
        self.assertIn("big_smile", text)
        self.assertEqual(
            image_urls(body),
            ["https://example.com/peak.jpg", "data:image/png;base64,ZmFrZQ=="],
        )

    def test_bad_json_is_retried_then_succeeds(self) -> None:
        calls = {"n": 0}
        valid = json.dumps(mock_payload("HB"))

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return chat_response("I am sorry, I cannot produce JSON.")
            return chat_response(valid)

        client = make_client(handler, max_retries=1)
        try:
            payload = client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(payload["scale"], "HB")

    def test_persistently_bad_json_raises_clear_error(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response("{not json")

        client = make_client(handler, max_retries=1)
        try:
            with self.assertRaises(VLMResponseError) as ctx:
                client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 2)
        self.assertIn("2 attempt", str(ctx.exception))
        self.assertIn("JSON", str(ctx.exception))

    def test_schema_invalid_output_is_retried_then_errors(self) -> None:
        bad = mock_payload("HB")
        bad["items"][0]["value"] = 9
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response(json.dumps(bad))

        client = make_client(handler, max_retries=1)
        try:
            with self.assertRaises(VLMResponseError) as ctx:
                client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 2)
        message = str(ctx.exception)
        self.assertIn("schema validation", message)
        self.assertIn("hb.grade", message)

    def test_timeout_is_retried_then_raises_timeout(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ReadTimeout("simulated read timeout", request=request)

        client = make_client(handler, max_retries=1, timeout_sec=5.0)
        try:
            with self.assertRaises(VLMTimeoutError) as ctx:
                client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 2)
        self.assertIn("timed out", str(ctx.exception))

    def test_transient_http_errors_are_retried(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, text="GPU overloaded")
            return chat_response(json.dumps(mock_payload("HB")))

        client = make_client(handler, max_retries=2)
        try:
            payload = client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 2)
        self.assertEqual(payload["scale"], "HB")

    def test_client_errors_are_not_retried(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(400, text="bad request body")

        client = make_client(handler, max_retries=3)
        try:
            with self.assertRaises(VLMResponseError) as ctx:
                client.score("HB")
        finally:
            client.close()
        self.assertEqual(calls["n"], 1)
        self.assertIn("HTTP 400", str(ctx.exception))

    def test_authorization_header_and_response_format_option(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return chat_response(json.dumps(mock_payload("Sunnybrook")))

        client = make_client(
            handler, api_key="secret-token", response_format_json=True
        )
        try:
            client.score("Sunnybrook")
        finally:
            client.close()
        self.assertEqual(
            captured[0].headers.get("authorization"), "Bearer secret-token"
        )
        body = json.loads(captured[0].content)
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_partial_model_output_is_completed(self) -> None:
        partial = mock_payload("HB")
        partial["items"] = [
            item for item in partial["items"] if item["item_id"] != "hb.synkinesis"
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return chat_response(json.dumps(partial))

        client = make_client(handler)
        try:
            payload = client.score("HB")
        finally:
            client.close()
        validate_vlm_output(payload, "HB")
        synk = next(i for i in payload["items"] if i["item_id"] == "hb.synkinesis")
        self.assertTrue(synk["missing"])

    def test_base64_file_keyframe(self) -> None:
        workdir = _TMP_ROOT / uuid.uuid4().hex
        workdir.mkdir(parents=True, exist_ok=True)
        try:
            image = workdir / "peak.jpg"
            image.write_bytes(b"fake-jpeg-bytes")
            captured: dict = {}

            def handler(request: httpx.Request) -> httpx.Response:
                captured.update(json.loads(request.content))
                return chat_response(json.dumps(mock_payload("HB")))

            client = make_client(handler)
            try:
                client.score("HB", {"keyframes": [str(image)]})
            finally:
                client.close()
            expected = "data:image/jpeg;base64," + base64.b64encode(
                b"fake-jpeg-bytes"
            ).decode("ascii")
            self.assertEqual(image_urls(captured), [expected])
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def test_missing_keyframe_file_raises_input_error(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response(json.dumps(mock_payload("HB")))

        client = make_client(handler)
        try:
            with self.assertRaises(VLMInputError) as ctx:
                client.score("HB", {"keyframes": ["definitely/missing.jpg"]})
        finally:
            client.close()
        self.assertEqual(calls["n"], 0)
        self.assertIn("not found", str(ctx.exception))

    def test_keyframes_are_limited(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return chat_response(json.dumps(mock_payload("HB")))

        client = make_client(handler, max_images=1)
        try:
            client.score(
                "HB",
                {
                    "keyframes": [
                        "https://example.com/a.jpg",
                        "https://example.com/b.jpg",
                    ]
                },
            )
        finally:
            client.close()
        self.assertEqual(image_urls(captured), ["https://example.com/a.jpg"])

    def test_unexpected_response_shapes(self) -> None:
        def no_choices(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"object": "chat.completion"})

        client = make_client(no_choices)
        try:
            with self.assertRaises(VLMResponseError):
                client.score("HB")
        finally:
            client.close()

        def empty_content(request: httpx.Request) -> httpx.Response:
            return chat_response("   ")

        client = make_client(empty_content, max_retries=0)
        try:
            with self.assertRaises(VLMResponseError):
                client.score("HB")
        finally:
            client.close()

    def test_non_json_http_body(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>proxy error</html>")

        client = make_client(handler, max_retries=0)
        try:
            with self.assertRaises(VLMResponseError) as ctx:
                client.score("HB")
        finally:
            client.close()
        self.assertIn("non-JSON", str(ctx.exception))

    def test_invalid_base_url_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatVLMClient(base_url="vllm:8000/v1")
        with self.assertRaises(ValueError):
            OpenAICompatVLMClient(max_retries=-1)

    def test_unsupported_scale_raises_before_request(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return chat_response("{}")

        client = make_client(handler)
        try:
            with self.assertRaises(VLMSchemaError):
                client.score("eFACE")
        finally:
            client.close()
        self.assertEqual(calls["n"], 0)


# --------------------------------------------------------------------------- #
# factory + ScaleScore adapter
# --------------------------------------------------------------------------- #
class FactoryTests(unittest.TestCase):
    def test_mock_mode(self) -> None:
        client = create_vlm_client(AppConfig())
        self.assertIsInstance(client, MockVLMClient)

    def test_openai_compat_mode(self) -> None:
        config = AppConfig(
            vlm_mode="openai_compat",
            vlm_base_url="http://localhost:9000/v1",
            vlm_model="Qwen/Qwen4-35B-A3B",
        )
        client = create_vlm_client(config)
        try:
            self.assertIsInstance(client, OpenAICompatVLMClient)
            self.assertEqual(client.base_url, "http://localhost:9000/v1")
            self.assertEqual(client.model, config.vlm_model)
        finally:
            client.close()

    def test_unknown_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            create_vlm_client(AppConfig(vlm_mode="cloud_api"))
        with self.assertRaises(ValueError):
            create_vlm_client(AppConfig(), max_retries=3)


class ToScaleScoreTests(unittest.TestCase):
    def test_hb_total_comes_from_grade_item(self) -> None:
        score = to_scale_score(mock_payload("HB", "abnormal"))
        self.assertEqual(score.scale, "HB")
        self.assertEqual(score.total, 3)
        self.assertEqual(len(score.items), 4)
        self.assertTrue(all(item.item_id.startswith("hb.") for item in score.items))

    def test_sunnybrook_total_is_left_to_rule_engine(self) -> None:
        score = to_scale_score(mock_payload("Sunnybrook"))
        self.assertIsNone(score.total)
        self.assertEqual(len(score.items), 13)
        self.assertNotIn("sb.composite", [item.item_id for item in score.items])

    def test_sydney_total_is_separate_from_synkinesis(self) -> None:
        score = to_scale_score(mock_payload("Sydney", "abnormal"))
        self.assertIsNone(score.total)
        self.assertEqual(score.synkinesis_total, 1)
        self.assertEqual(len(score.items), 6)

    def test_missing_items_are_preserved(self) -> None:
        score = to_scale_score(mock_payload("Sunnybrook", "missing"))
        missing = [item for item in score.items if item.missing]
        self.assertTrue(missing)
        for item in missing:
            self.assertIsNone(item.value)
        self.assertEqual(score.confidence, "low")


if __name__ == "__main__":
    unittest.main(verbosity=2)
