"""Tests for T15 -- final aggregation and the isolated-abnormality cross-check.

Standard library only (``unittest``); pytest is not installed in this
environment. Run from the repo root:

    python -m unittest discover -s tests -p "test_agent_aggregate.py" -v

Covered here:

* normal examination -> HB I, Sunnybrook 100, Sydney 15 + separate synkinesis 0;
* multi-region unilateral weakness -> consistent finding (no isolated flag);
* isolated single-expression artefact -> ``isolated_abnormality=True``,
  confidence capped at ``moderate``, review note emitted;
* missing action -> affected totals ``None``/provisional, completeness reduced;
* Sydney movement (0-15) vs separate synkinesis (0-3) -- never a 0-18 total;
* the documented 1-5 -> 0-3 crosswalk (5->3, 4->2, 3->2, 2->1, 1->0);
* the P1 HB rule table (I, II, V, VI, IV via synkinesis, insufficient data);
* input validation, value coercion bookkeeping, and report serialisation.

Every complete case is checked with ``fp.scales.validate_scores``; nothing here
asserts a *validated* clinical conversion -- the HB rule table and the Sydney
crosswalk are project-operational by design.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.agent.aggregate import (  # noqa: E402
    ABNORMAL_ASYMMETRY_MIN,
    ABNORMAL_MOVEMENT_MAX,
    ISOLATED_NOTE,
    RULE_VERSION,
    SYDNEY_CROSSWALK,
    aggregate_analyses,
    sydney_crosswalk,
)
from fp.agent.models import AggregatedReport, ExpressionAnalysis  # noqa: E402
from fp.core.labels import EXPRESSION_LABELS  # noqa: E402
from fp.scales import (  # noqa: E402
    SB_COMPOSITE_ITEM,
    SB_REST_ITEMS,
    SB_SYNK_ITEMS,
    SB_VOL_ITEMS,
    SYD_BRANCH_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    validate_scores,
)


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def make_analysis(
    action: str,
    *,
    movement: int | float | None = None,
    asymmetry: float = 0.0,
    synkinesis: int | float | None = 0,
    rest: dict[str, int] | None = None,
    status: str = "ok",
    confidence: str = "high",
    affected_side: str = "none",
    attempt: int = 1,
) -> ExpressionAnalysis:
    """Build one synthetic, schema-shaped :class:`ExpressionAnalysis`."""
    regional: dict[str, float] = {}
    if action == "rest":
        rest = rest or {}
        regional.update(
            {
                "rest_eye_0_2": rest.get("eye", 0),
                "rest_cheek_0_2": rest.get("cheek", 0),
                "rest_mouth_0_2": rest.get("mouth", 0),
                "asymmetry_0_1": asymmetry,
            }
        )
    else:
        if movement is not None:
            regional["movement_0_5"] = movement
        regional["asymmetry_0_1"] = asymmetry
        if synkinesis is not None:
            regional["synkinesis_0_3"] = synkinesis
    return ExpressionAnalysis(
        action=action,
        clip_path=f"clips/{action}_{attempt:02d}.mp4",
        status=status,
        affected_side=affected_side,
        regional_scores=regional,
        confidence=confidence,
    )


def full_analyses(
    overrides: dict[str, dict[str, float]] | None = None,
    rest: dict[str, int] | None = None,
) -> list[ExpressionAnalysis]:
    """Rest + all 12 expression analyses, normal unless *overrides* says so."""
    overrides = overrides or {}
    analyses = [make_analysis("rest", rest=rest or {})]
    for action in EXPRESSION_LABELS:
        config = overrides.get(action, {})
        analyses.append(
            make_analysis(
                action,
                movement=config.get("movement", 5),
                asymmetry=config.get("asymmetry", 0.0),
                synkinesis=config.get("synkinesis", 0),
            )
        )
    return analyses


def item_value(score, item_id: str) -> float | None:
    for item in score.items:
        if item.item_id == item_id:
            return item.value
    return None


class AggregationTest(unittest.TestCase):
    """End-to-end behaviour of :func:`aggregate_analyses`."""

    def assert_scores_validate(self, report: AggregatedReport) -> None:
        self.assertEqual(
            validate_scores(list(report.scores.values())),
            [],
            "builder output must pass fp.scales.validate_scores",
        )

    def assert_complete(self, report: AggregatedReport) -> None:
        completeness = report.consistency["data_completeness"]
        self.assertEqual(completeness["available_actions"], 12)
        self.assertEqual(completeness["required_actions"], 12)
        self.assertEqual(completeness["fraction"], 1.0)
        self.assertEqual(report.consistency["isolated_abnormality"], False)
        self.assertEqual(report.consistency["needs_review"], False)

    # ------------------------------------------------------------------ #
    # 1. normal
    # ------------------------------------------------------------------ #
    def test_normal_examination(self) -> None:
        analyses = full_analyses()
        report = aggregate_analyses(analyses, "data/video/normal.mp4")

        self.assertIsInstance(report, AggregatedReport)
        self.assertEqual(report.video, "data/video/normal.mp4")
        self.assertEqual(set(report.scores), {"HB", "Sunnybrook", "Sydney"})
        self.assertEqual(len(report.analyses), len(analyses))
        self.assertTrue(report.created_at)

        self.assertEqual(report.scores["HB"].total, 1)
        self.assertEqual(report.scores["Sunnybrook"].total, 100)
        self.assertEqual(report.scores["Sydney"].total, 15)
        self.assertEqual(report.scores["Sydney"].synkinesis_total, 0)
        self.assertEqual(
            report.scores["HB"].total,
            item_value(report.scores["HB"], "hb.grade"),
            "HB total must be the grade item (no extra arithmetic)",
        )

        self.assert_scores_validate(report)
        self.assert_complete(report)
        self.assertEqual(report.confidence, "moderate")
        self.assertNotIn(ISOLATED_NOTE, report.notes)
        self.assertFalse(report.consistency["isolated_abnormality"])
        self.assertEqual(report.consistency["issues"], [])

        completeness = report.consistency["data_completeness"]
        self.assertEqual(completeness["evaluable_items"]["Sunnybrook"], "13/13")
        self.assertEqual(completeness["evaluable_items"]["Sydney"], "6/6")
        self.assertEqual(completeness["evaluable_items"]["HB"], "1/1")

        # The report must be JSON-serialisable via the dataclass to_dict().
        payload = report.to_dict()
        self.assertEqual(set(payload["scores"]), {"HB", "Sunnybrook", "Sydney"})
        json.dumps(payload)
        self.assertIn(
            f"rule_version={RULE_VERSION}", " ".join(report.notes)
        )

    # ------------------------------------------------------------------ #
    # 2. multi-region unilateral weakness -> consistent, no cap-in-isolation
    # ------------------------------------------------------------------ #
    def test_multi_region_unilateral_is_consistent(self) -> None:
        overrides = {
            "raise_eyebrows": {"movement": 4, "asymmetry": 0.4},
            "gentle_eye_closure": {"movement": 2, "asymmetry": 0.6, "synkinesis": 1},
            "forced_eye_closure": {"movement": 2, "asymmetry": 0.6, "synkinesis": 1},
            "repeated_blinking": {"movement": 4, "asymmetry": 0.4},
            "gentle_smile": {"movement": 3, "asymmetry": 0.6, "synkinesis": 1},
            "big_smile": {"movement": 2, "asymmetry": 0.7, "synkinesis": 1},
            "puff_cheeks": {"movement": 4, "asymmetry": 0.5},
            "nose_wrinkle": {"movement": 3, "asymmetry": 0.5},
            "raise_upper_lip": {"movement": 3, "asymmetry": 0.5},
            "depress_lower_lip": {"movement": 3, "asymmetry": 0.5},
            "platysma": {"movement": 5, "asymmetry": 0.0},
            "lip_pucker": {"movement": 4, "asymmetry": 0.3},
        }
        report = aggregate_analyses(
            full_analyses(overrides, rest={"eye": 0, "cheek": 1, "mouth": 1}),
            "data/video/unilateral.mp4",
        )

        # Resting raw 2 -> RS 10; VM 4*(4+2+2+3+4)=60; synk 2 -> composite 48.
        self.assertEqual(report.scores["Sunnybrook"].total, 48)
        # Crosswalked branches: 2,2,2,2,3 -> 11; synkinesis separate 1.
        self.assertEqual(report.scores["Sydney"].total, 11)
        self.assertEqual(report.scores["Sydney"].synkinesis_total, 1)
        # Rule 3 (V): mv_min/mv_eye/mv_smile all <= 2.
        self.assertEqual(report.scores["HB"].total, 5)

        self.assert_scores_validate(report)
        self.assertFalse(report.consistency["isolated_abnormality"])
        self.assertFalse(report.consistency["needs_review"])
        self.assertEqual(report.consistency["issues"], [])
        self.assertNotIn(ISOLATED_NOTE, report.notes)
        self.assertEqual(
            report.consistency["data_completeness"]["available_actions"], 12
        )
        joined = " ".join(report.notes)
        self.assertIn("consistent finding", joined)
        self.assertIn("Cross-check: HB V", joined)

    # ------------------------------------------------------------------ #
    # 3. isolated single-expression artefact
    # ------------------------------------------------------------------ #
    def test_isolated_single_expression_artifact(self) -> None:
        # Only big_smile is reduced (movement 3, below/at the threshold; the
        # asymmetry is below 0.5 so the movement rule alone flags it).
        report = aggregate_analyses(
            full_analyses({"big_smile": {"movement": 3, "asymmetry": 0.4}}),
            "data/video/isolated.mp4",
        )

        self.assertTrue(report.consistency["isolated_abnormality"])
        self.assertEqual(report.consistency["issues"], [])
        self.assertFalse(report.consistency["needs_review"])
        # Isolated rule caps report confidence at moderate (never high).
        self.assertEqual(report.confidence, "moderate")
        self.assertIn(ISOLATED_NOTE, report.notes)
        self.assertIn("isolated abnormality", " ".join(report.notes))

        # Sunnybrook: 4*(5+5+3+5+5) = 92, resting 0, synkinesis 0.
        self.assertEqual(report.scores["Sunnybrook"].total, 92)
        # HB rule 5 (III): mv_eye 5 >= 3 with the mapped smile item 3 <= 3.
        self.assertEqual(report.scores["HB"].total, 3)
        self.assert_scores_validate(report)

    def test_isolated_rule_counts_distinct_actions_once(self) -> None:
        # Two abnormal attempts of the SAME action (big_smile) still count as
        # one abnormal action: the rule counts distinct action labels.
        analyses = full_analyses({"big_smile": {"movement": 3, "asymmetry": 0.4}})
        analyses.append(
            make_analysis(
                "big_smile",
                movement=3,
                asymmetry=0.3,
                attempt=2,
            )
        )
        report = aggregate_analyses(analyses, "data/video/isolated_retry.mp4")
        self.assertTrue(report.consistency["isolated_abnormality"])
        self.assertEqual(report.scores["Sunnybrook"].total, 92)
        self.assertNotEqual(report.confidence, "high")
        # Both attempts are kept for audit.
        big_smiles = [a for a in report.analyses if a.action == "big_smile"]
        self.assertEqual(len(big_smiles), 2)

    # ------------------------------------------------------------------ #
    # 4. missing action
    # ------------------------------------------------------------------ #
    def test_missing_action_is_missing_not_normal(self) -> None:
        analyses = [a for a in full_analyses() if a.action != "lip_pucker"]
        report = aggregate_analyses(analyses, "data/video/missing.mp4")

        # Missing voluntary + synkinesis item -> Sunnybrook composite None.
        self.assertIsNone(report.scores["Sunnybrook"].total)
        self.assertIsNone(item_value(report.scores["Sunnybrook"], "sb.vol_lip_pucker"))
        self.assertTrue(
            any(
                item.item_id == "sb.vol_lip_pucker" and item.missing
                for item in report.scores["Sunnybrook"].items
            )
        )
        # Sydney buccal still available from the smiles; cervical from platysma.
        self.assertEqual(report.scores["Sydney"].total, 15)
        self.assertEqual(report.scores["Sydney"].synkinesis_total, 0)
        self.assertEqual(report.scores["HB"].total, 1)

        completeness = report.consistency["data_completeness"]
        self.assertEqual(completeness["available_actions"], 11)
        self.assertEqual(completeness["fraction"], round(11 / 12, 4))
        self.assertEqual(completeness["evaluable_items"]["Sunnybrook"], "11/13")

        # Missing input -> provisional + needs_review; validate_scores reports it.
        self.assertTrue(report.consistency["needs_review"])
        self.assertTrue(report.consistency["issues"])
        self.assertTrue(
            any("sb.vol_lip_pucker" in issue for issue in report.consistency["issues"])
        )
        self.assertNotEqual(validate_scores(list(report.scores.values())), [])
        joined = " ".join(report.notes)
        self.assertIn("provisional", joined)
        self.assertIn("sb.vol_lip_pucker", joined)

    # ------------------------------------------------------------------ #
    # 5. Sydney separation (movement 0-15 + synkinesis 0-3, never 0-18)
    # ------------------------------------------------------------------ #
    def test_sydney_movement_and_synkinesis_are_separate(self) -> None:
        report = aggregate_analyses(
            full_analyses({"raise_eyebrows": {"movement": 5, "synkinesis": 1}}),
            "data/video/sydney.mp4",
        )
        sydney = report.scores["Sydney"]
        branches = [item_value(sydney, item_id) for item_id in SYD_BRANCH_ITEMS]

        self.assertEqual(
            [value for value in branches if value is not None],
            [3, 3, 3, 3, 3],
        )
        self.assertEqual(sydney.total, sum(branches))
        self.assertEqual(sydney.total, 15)
        self.assertEqual(sydney.synkinesis_total, 1)
        # Explicitly not the revised 0-18 composite.
        self.assertNotEqual(sydney.total, 15 + 1)
        self.assertLessEqual(sydney.total, 15)
        # No derived "composite" item is ever emitted for Sydney.
        self.assertNotIn(
            "syd.composite",
            {item.item_id for item in sydney.items},
        )
        self.assertEqual(item_value(sydney, SYD_MOVEMENT_TOTAL_ITEM), 15)
        self.assertEqual(item_value(sydney, SYD_SYNKINESIS_ITEM), 1)
        self.assert_scores_validate(report)

        # Synkinesis alone (no abnormal movement) is not an isolated case.
        self.assertFalse(report.consistency["isolated_abnormality"])

    def test_sydney_crosswalk_is_project_operational(self) -> None:
        self.assertEqual(SYDNEY_CROSSWALK, {5: 3, 4: 2, 3: 2, 2: 1, 1: 0})
        self.assertEqual(
            {movement: sydney_crosswalk(movement) for movement in range(1, 6)},
            {1: 0, 2: 1, 3: 2, 4: 2, 5: 3},
        )
        for invalid in (0, 6, -1, 2.5):
            with self.assertRaises(ValueError):
                sydney_crosswalk(invalid)  # type: ignore[arg-type]

        # All movement 4 -> every branch 2 (the conservative 4 -> 2 step).
        report = aggregate_analyses(
            full_analyses({action: {"movement": 4} for action in EXPRESSION_LABELS}),
            "data/video/crosswalk.mp4",
        )
        sydney = report.scores["Sydney"]
        self.assertEqual(
            [item_value(sydney, item_id) for item_id in SYD_BRANCH_ITEMS],
            [2, 2, 2, 2, 2],
        )
        self.assertEqual(sydney.total, 10)
        # Sunnybrook is 4 * 20 = 80; HB rule 7 (II): all movement >= 4, no synk.
        self.assertEqual(report.scores["Sunnybrook"].total, 80)
        self.assertEqual(report.scores["HB"].total, 2)
        self.assert_scores_validate(report)
        self.assertIn("not a validated conversion", " ".join(
            item.rationale for item in sydney.items
        ))

    # ------------------------------------------------------------------ #
    # 6. HB rule table spot checks
    # ------------------------------------------------------------------ #
    def test_hb_rule_table(self) -> None:
        cases = [
            ("normal", {}, {}, 1),
            ("all m4", {action: {"movement": 4} for action in EXPRESSION_LABELS}, {}, 2),
            ("all m2", {action: {"movement": 2} for action in EXPRESSION_LABELS}, {}, 5),
            (
                "all m1 rest3",
                {action: {"movement": 1} for action in EXPRESSION_LABELS},
                {"eye": 1, "cheek": 1, "mouth": 1},
                6,
            ),
            (
                "severe synkinesis",
                {"big_smile": {"movement": 5, "synkinesis": 3}},
                {},
                4,
            ),
        ]
        for name, overrides, rest, expected in cases:
            with self.subTest(case=name):
                report = aggregate_analyses(
                    full_analyses(overrides, rest=rest),
                    f"data/video/{name}.mp4",
                )
                self.assertEqual(report.scores["HB"].total, expected)
                self.assertEqual(report.scores["HB"].total, item_value(
                    report.scores["HB"], "hb.grade"
                ))
                joined_rationale = " ".join(
                    item.rationale for item in report.scores["HB"].items
                )
                self.assertIn(
                    "P1 project-operational HB rule table", joined_rationale
                )
                # The descriptive support items are evidence, not arithmetic.
                support_ids = {"hb.rest_symmetry", "hb.voluntary_motion", "hb.synkinesis"}
                self.assertTrue(
                    support_ids.issubset({i.item_id for i in report.scores["HB"].items}),
                    "HB support items must be reported",
                )
                if expected == 4:
                    self.assertEqual(report.scores["Sunnybrook"].total, 97)
                if expected == 6:
                    self.assertEqual(report.scores["Sunnybrook"].total, 5)
                self.assert_scores_validate(report)

        # Insufficient evidence: fewer than 6 expression analyses -> no grade.
        few = [make_analysis("rest")] + [
            make_analysis(action) for action in EXPRESSION_LABELS[:5]
        ]
        report = aggregate_analyses(few, "data/video/few.mp4")
        self.assertIsNone(report.scores["HB"].total)
        self.assertTrue(report.consistency["needs_review"])
        self.assertTrue(
            any("hb.grade" in issue for issue in report.consistency["issues"])
        )
        self.assertIn("insufficient evidence", " ".join(report.notes))

    # ------------------------------------------------------------------ #
    # 7. empty input / input validation / coercion bookkeeping
    # ------------------------------------------------------------------ #
    def test_empty_analyses(self) -> None:
        report = aggregate_analyses([], "data/video/empty.mp4")
        self.assertIsNone(report.scores["HB"].total)
        self.assertIsNone(report.scores["Sunnybrook"].total)
        self.assertIsNone(report.scores["Sydney"].total)
        self.assertIsNone(report.scores["Sydney"].synkinesis_total)
        self.assertFalse(report.consistency["isolated_abnormality"])
        self.assertTrue(report.consistency["needs_review"])
        self.assertEqual(report.confidence, "low")
        self.assertEqual(report.analyses, [])
        self.assertEqual(
            report.consistency["data_completeness"]["available_actions"], 0
        )
        self.assertEqual(
            report.consistency["data_completeness"]["fraction"], 0.0
        )

    def test_invalid_inputs_fail_loudly(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_analyses([42], "x.mp4")  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_analyses("not-a-list", "x.mp4")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            aggregate_analyses(
                [ExpressionAnalysis(action="no_such_action", clip_path="c.mp4")],
                "x.mp4",
            )
        with self.assertRaises(ValueError):
            aggregate_analyses(
                [
                    ExpressionAnalysis(
                        action="rest",
                        clip_path="c.mp4",
                        status="not_a_status",
                    )
                ],
                "x.mp4",
            )

    def test_accepts_to_dict_mapping(self) -> None:
        analysis = make_analysis("raise_eyebrows", movement=5)
        report = aggregate_analyses([analysis.to_dict()], "data/video/dict.mp4")
        self.assertIsInstance(report.analyses[0], ExpressionAnalysis)
        self.assertEqual(
            item_value(report.scores["Sunnybrook"], "sb.vol_forehead"), 5
        )

    def test_value_coercion_is_recorded(self) -> None:
        # movement 3.5 -> integer 4 (rounded); movement 9 -> clamped to 5.
        # Both must be flagged (needs_review) rather than silently changed.
        analyses = [make_analysis("rest")] + [
            make_analysis(
                action,
                movement=3.5 if action == "raise_eyebrows" else (
                    9 if action == "lip_pucker" else 5
                ),
            )
            for action in EXPRESSION_LABELS
        ]
        report = aggregate_analyses(analyses, "data/video/coerce.mp4")
        issues = " ".join(report.consistency["issues"])
        self.assertIn("rounded", issues)
        self.assertIn("clamped", issues)
        self.assertTrue(report.consistency["needs_review"])
        self.assertEqual(
            item_value(report.scores["Sunnybrook"], "sb.vol_forehead"), 4
        )
        self.assertEqual(
            item_value(report.scores["Sunnybrook"], "sb.vol_lip_pucker"), 5
        )
        # Coerced values still validate against the frozen item ranges.
        self.assert_scores_validate(report)

    def test_abnormal_thresholds_are_documented_constants(self) -> None:
        # Clinician-confirmed: only movement 5 is normal; 4 is mild but abnormal.
        self.assertEqual(ABNORMAL_MOVEMENT_MAX, 4)
        self.assertEqual(ABNORMAL_ASYMMETRY_MIN, 0.3)
        # An asymmetry >= 0.3 alone flags an action even at full movement.
        report = aggregate_analyses(
            full_analyses({"platysma": {"movement": 5, "asymmetry": 0.3}}),
            "data/video/asym.mp4",
        )
        self.assertTrue(report.consistency["isolated_abnormality"])
        self.assertIn(ISOLATED_NOTE, report.notes)

    def test_movement_four_is_abnormal(self) -> None:
        report = aggregate_analyses(
            full_analyses({"platysma": {"movement": 4, "asymmetry": 0.2}}),
            "data/video/mild.mp4",
        )
        self.assertTrue(report.consistency["isolated_abnormality"])


if __name__ == "__main__":
    unittest.main()
