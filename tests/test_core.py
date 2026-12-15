"""Tests for the T1 shared contract (labels / models / config / jsonio).

Standard library only (``unittest``) — pytest is not installed in this
environment. Run from the repo root:

    py -m unittest discover -s tests -p "test_core.py" -v

Scratch files are written below ``tests/_tmp_artifacts`` (workspace-local)
rather than the system TEMP dir, because the restricted Windows sandbox used
for this project does not allow writes to ``tempfile``-created dirs.
"""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from enum import Enum
from pathlib import Path

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp import __version__  # noqa: E402
from fp.core import (  # noqa: E402
    AppConfig,
    CaseResult,
    Evidence,
    GTComparison,
    ItemScore,
    Measurement,
    QcReport,
    ScaleScore,
    Segment,
    VideoMeta,
    dump_json,
    load_json,
    to_jsonable,
)
from fp.core.labels import (  # noqa: E402
    CONFIDENCE_LEVELS,
    EXPRESSION_LABELS,
    LABEL_SET,
    LABELS,
    NUM_LABELS,
    SCALES,
    is_valid_label,
)

_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"

EXPECTED_LABELS = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
]


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def make_meta(**overrides: object) -> VideoMeta:
    values: dict[str, object] = {
        "video_id": "vid-0001",
        "path": "data/videos/vid-0001.mp4",
        "duration_sec": 47.5,
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "has_audio": True,
    }
    values.update(overrides)
    return VideoMeta(**values)  # type: ignore[arg-type]


def make_case() -> CaseResult:
    meta = make_meta(study_id="STUDY-01", affected_side="right", severity="HB IV")
    seg_rest = Segment(
        segment_id="seg-rest-0",
        label="rest",
        start_sec=0.0,
        end_sec=3.0,
        confidence=0.95,
        source="visual",
    )
    seg_smile = Segment(
        segment_id="seg-smile-2",
        label="big_smile",
        start_sec=12.0,
        end_sec=15.0,
        confidence=0.88,
        source="fusion",
        attempt_index=2,
        quality=0.75,
    )
    evidence = Evidence(
        evidence_id="ev-smile-2-peak",
        segment_id="seg-smile-2",
        time_sec=13.4,
        keyframe_path="outputs/vid-0001/frames/smile_peak.jpg",
        overlay_path=None,
        measurements=[
            Measurement(
                name="mouth_corner_excursion_left",
                value=3.21,
                unit="mm",
                side="left",
                quality=0.92,
            ),
            Measurement(name="mouth_corner_excursion_right", value=None, side="right"),
        ],
        note="peak of the final attempt",
    )
    hb_items = [
        ItemScore(
            item_id="hb.rest_symmetry",
            value=1.0,
            confidence="high",
            rationale="mild asymmetry at rest",
            evidence_ids=["ev-smile-2-peak"],
        ),
        ItemScore(item_id="hb.motion", value=None, missing=True),
    ]
    return CaseResult(
        meta=meta,
        qc=QcReport(
            status="warn",
            issues=["slight head yaw"],
            metrics={"blur_score": 88.5, "face_ratio": 0.42},
        ),
        segments=[seg_rest, seg_smile],
        evidence=[evidence],
        scores=[
            ScaleScore(scale="HB", total=3.0, items=hb_items, confidence="moderate"),
            ScaleScore(
                scale="Sydney",
                total=12.0,
                items=[ItemScore(item_id="sydney.temporal", value=2.0)],
                synkinesis_total=1.0,
                notes="region score 12/15; synkinesis reported separately 1/3",
            ),
        ],
        gt_comparisons=[
            GTComparison(
                item_id="hb.rest_symmetry",
                scale="HB",
                gt_value=1.0,
                ai_value=1.0,
                delta=0.0,
                agree=True,
            )
        ],
        model_version="qwen4-35b-a3b-mock",
        prompt_version="v0.1",
        created_at="2026-12-07T09:00:00+08:00",
    )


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
# labels
# --------------------------------------------------------------------------- #
class LabelTests(unittest.TestCase):
    def test_labels_are_the_13_canonical_states(self) -> None:
        self.assertEqual(len(LABELS), 13)
        self.assertEqual(NUM_LABELS, 13)
        self.assertEqual(len(set(LABELS)), 13)
        self.assertEqual(LABELS[0], "rest")
        self.assertEqual(LABELS, EXPECTED_LABELS)
        # gentle/big smile must stay separate (requirements 4.4.3 item 4).
        self.assertIn("gentle_smile", LABEL_SET)
        self.assertIn("big_smile", LABEL_SET)

    def test_label_helpers(self) -> None:
        self.assertEqual(len(EXPRESSION_LABELS), 12)
        self.assertNotIn("rest", EXPRESSION_LABELS)
        self.assertEqual(LABEL_SET, frozenset(LABELS))
        self.assertTrue(is_valid_label("rest"))
        self.assertTrue(is_valid_label("big_smile"))
        self.assertFalse(is_valid_label("smile"))
        self.assertEqual(SCALES, ["HB", "Sunnybrook", "Sydney"])
        self.assertEqual(CONFIDENCE_LEVELS, ["high", "moderate", "low"])


# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #
class DefaultValueTests(unittest.TestCase):
    def test_segment_defaults(self) -> None:
        seg = Segment(
            segment_id="seg-1",
            label="big_smile",
            start_sec=1.0,
            end_sec=2.5,
            confidence=0.9,
            source="fusion",
        )
        self.assertEqual(seg.attempt_index, 0)
        self.assertEqual(seg.quality, 1.0)

    def test_measurement_defaults(self) -> None:
        m = Measurement(name="mouth_corner_excursion", value=None)
        self.assertEqual(m.unit, "")
        self.assertEqual(m.side, "bilateral")
        self.assertEqual(m.quality, 1.0)

    def test_evidence_defaults(self) -> None:
        ev = Evidence(evidence_id="ev-1", segment_id="seg-1", time_sec=2.0)
        self.assertIsNone(ev.keyframe_path)
        self.assertIsNone(ev.overlay_path)
        self.assertEqual(ev.measurements, [])
        self.assertEqual(ev.note, "")
        # mutable defaults must not be shared between instances
        ev.measurements.append(Measurement(name="x", value=1.0))
        other = Evidence(evidence_id="ev-2", segment_id="s", time_sec=0.0)
        self.assertEqual(other.measurements, [])

    def test_item_score_defaults(self) -> None:
        item = ItemScore(item_id="hb.motion", value=5.0)
        self.assertEqual(item.confidence, "moderate")
        self.assertEqual(item.rationale, "")
        self.assertEqual(item.evidence_ids, [])
        self.assertFalse(item.missing)

    def test_scale_score_defaults(self) -> None:
        scale = ScaleScore(scale="Sydney", total=12.0, items=[])
        self.assertEqual(scale.confidence, "moderate")
        self.assertEqual(scale.notes, "")
        self.assertIsNone(scale.synkinesis_total)
        scale.items.append(ItemScore(item_id="sydney.temporal", value=2.0))
        self.assertEqual(ScaleScore(scale="HB", total=2.0, items=[]).items, [])

    def test_case_result_defaults(self) -> None:
        case = CaseResult(
            meta=make_meta(),
            qc=QcReport(status="pass", issues=[], metrics={"sharpness": 120.0}),
            segments=[],
            evidence=[],
            scores=[],
        )
        self.assertEqual(case.gt_comparisons, [])
        self.assertEqual(case.model_version, "mock")
        self.assertEqual(case.prompt_version, "v0.1")
        self.assertEqual(case.created_at, "")

    def test_app_config_defaults(self) -> None:
        cfg = AppConfig()
        self.assertEqual(cfg.data_dir, "data")
        self.assertEqual(cfg.out_dir, "outputs")
        self.assertEqual(cfg.vlm_mode, "mock")
        self.assertEqual(cfg.vlm_base_url, "http://localhost:8000/v1")
        self.assertEqual(cfg.vlm_model, "Qwen/Qwen4-35B-A3B")
        self.assertEqual(cfg.vlm_api_key, "EMPTY")
        self.assertEqual(cfg.max_frames_per_clip, 16)
        self.assertEqual(cfg.to_dict()["vlm_mode"], "mock")


# --------------------------------------------------------------------------- #
# to_dict
# --------------------------------------------------------------------------- #
class ToDictTests(unittest.TestCase):
    def test_to_dict_is_plain_nested_data(self) -> None:
        payload = make_case().to_dict()
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload["meta"]["video_id"], "vid-0001")
        self.assertEqual(payload["meta"]["affected_side"], "right")
        self.assertEqual(payload["qc"]["metrics"]["face_ratio"], 0.42)
        self.assertEqual(payload["segments"][1]["attempt_index"], 2)
        self.assertEqual(payload["evidence"][0]["measurements"][0]["unit"], "mm")
        self.assertEqual(
            payload["scores"][0]["items"][0]["evidence_ids"], ["ev-smile-2-peak"]
        )
        self.assertEqual(payload["scores"][1]["synkinesis_total"], 1.0)
        self.assertIs(payload["gt_comparisons"][0]["agree"], True)
        # nothing dataclass-ish / Path-ish may survive to_dict()
        json.dumps(payload)  # must not raise

    def test_video_meta_defaults_in_dict(self) -> None:
        payload = make_meta().to_dict()
        self.assertIsNone(payload["study_id"])
        self.assertEqual(payload["affected_side"], "unknown")
        self.assertIsNone(payload["severity"])
        self.assertIsNone(payload["etiology"])

    def test_to_jsonable_handles_path_enum_and_containers(self) -> None:
        class Source(Enum):
            FUSION = "fusion"

        payload = {
            "keyframe": Path("outputs") / "a.jpg",
            "enum_value": Source.FUSION,
            "tuple": (1, 2),
            "nested": {"cases": [make_meta()]},
        }
        converted = to_jsonable(payload)
        self.assertEqual(converted["keyframe"], str(Path("outputs") / "a.jpg"))
        self.assertEqual(converted["enum_value"], "fusion")
        self.assertEqual(converted["tuple"], [1, 2])
        self.assertEqual(converted["nested"]["cases"][0]["fps"], 30.0)
        json.dumps(converted)

    def test_to_jsonable_rejects_unknown_objects(self) -> None:
        with self.assertRaises(TypeError):
            to_jsonable(object())


# --------------------------------------------------------------------------- #
# JSON round-trip
# --------------------------------------------------------------------------- #
class JsonIOTests(WorkspaceScratchTest):
    def test_json_round_trip(self) -> None:
        case = make_case()
        target = self.workdir / "vid-0001" / "case.json"

        written = dump_json(case, target)
        self.assertEqual(written, target)
        self.assertTrue(target.is_file())

        loaded = load_json(target)
        self.assertIsInstance(loaded, dict)
        self.assertEqual(loaded, case.to_dict())
        # file content is valid JSON and matches to_dict()
        self.assertEqual(
            json.loads(target.read_text(encoding="utf-8")), case.to_dict()
        )

    def test_json_round_trip_accepts_str_path(self) -> None:
        payload = {"a": 1, "b": [True, None, "文本"]}
        target = dump_json(payload, str(self.workdir / "plain.json"))
        self.assertEqual(load_json(str(target)), payload)

    def test_dump_json_converts_path_values_inside_models(self) -> None:
        ev = Evidence(
            evidence_id="ev-1",
            segment_id="seg-1",
            time_sec=1.5,
            keyframe_path=self.workdir / "fake" / "frame.jpg",
            overlay_path=self.workdir / "fake" / "overlay.png",
        )
        target = dump_json(ev, self.workdir / "out" / "ev.json")
        loaded = load_json(target)
        self.assertEqual(loaded["keyframe_path"], str(self.workdir / "fake" / "frame.jpg"))
        self.assertIsInstance(loaded["keyframe_path"], str)
        self.assertEqual(loaded["overlay_path"], str(self.workdir / "fake" / "overlay.png"))

    def test_dump_json_creates_parent_directories(self) -> None:
        target = self.workdir / "deeply" / "nested" / "dir" / "data.json"
        dump_json({"ok": True}, target)
        self.assertTrue(target.is_file())
        self.assertEqual(load_json(target), {"ok": True})

    def test_load_json_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_json(self.workdir / "does_not_exist.json")


class PackageTests(unittest.TestCase):
    def test_package_version_is_set(self) -> None:
        self.assertTrue(__version__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
