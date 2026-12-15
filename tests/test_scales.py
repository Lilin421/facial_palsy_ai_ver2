"""Tests for T6 — deterministic HB / Sunnybrook / Sydney rules, validation
and GT comparison.

Standard library only (``unittest``); pytest is not installed in this
environment. Run from the repo root:

    python -m unittest discover -s tests -p "test_scales.py" -v

Covered here: normal cases, total paralysis, partial missing data, the
Sydney 0–15 + separate 0–3 split (never 0–18), illegal values / clamping,
``validate_scores`` and ``compare_gt``.
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp import scales  # noqa: E402
from fp.core.jsonio import to_jsonable  # noqa: E402
from fp.core.models import GTComparison, ItemScore, ScaleScore  # noqa: E402
from fp.scales import (  # noqa: E402
    HB_GRADE_ITEM,
    SB_COMPOSITE_ITEM,
    SB_REST_ITEMS,
    SB_SYNK_ITEMS,
    SB_VOL_ITEMS,
    SYD_BRANCH_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    build_hb_score,
    build_scale_scores,
    build_sunnybrook_score,
    build_sydney_score,
    compare_gt,
    composite_score,
    compute_sunnybrook,
    compute_sydney,
    hb_grade,
    hb_total,
    movement_total,
    resting_symmetry_score,
    synkinesis_score,
    validate_scores,
    voluntary_movement_score,
)


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def sb_values(
    rest: tuple[float, float, float] = (0, 0, 0),
    vol: tuple[float, float, float, float, float] = (5, 5, 5, 5, 5),
    synk: tuple[float, float, float, float, float] = (0, 0, 0, 0, 0),
) -> dict[str, float]:
    values: dict[str, float] = {}
    values.update(dict(zip(SB_REST_ITEMS, rest)))
    values.update(dict(zip(SB_VOL_ITEMS, vol)))
    values.update(dict(zip(SB_SYNK_ITEMS, synk)))
    return values


def syd_values(
    branches: tuple[float, float, float, float, float] = (3, 3, 3, 3, 3),
    synk: float = 0,
) -> dict[str, float]:
    values = dict(zip(SYD_BRANCH_ITEMS, branches))
    values[SYD_SYNKINESIS_ITEM] = synk
    return values


def item_by_id(scale_score: ScaleScore, item_id: str) -> ItemScore:
    for item in scale_score.items:
        if item.item_id == item_id:
            return item
    raise AssertionError(f"item {item_id!r} not found in {scale_score.scale}")


def issues_containing(issues: list[str], needle: str) -> bool:
    return any(needle in issue for issue in issues)


# --------------------------------------------------------------------------- #
# HB
# --------------------------------------------------------------------------- #
class HBTests(unittest.TestCase):
    def test_normal_grade_i(self) -> None:
        score = build_hb_score({"hb.grade": 1})
        self.assertEqual(score.scale, "HB")
        self.assertEqual(score.total, 1.0)
        self.assertEqual(score.items[0].item_id, HB_GRADE_ITEM)
        self.assertEqual(score.items[0].value, 1.0)
        self.assertFalse(score.items[0].missing)
        self.assertEqual(validate_scores([score]), [])

    def test_total_paralysis_grade_vi(self) -> None:
        score = build_hb_score({"hb.grade": 6})
        self.assertEqual(score.total, 6.0)
        self.assertEqual(validate_scores([score]), [])

    def test_accepts_list_of_item_scores_and_keeps_evidence(self) -> None:
        item = ItemScore(
            item_id="hb.grade",
            value=4,
            confidence="high",
            rationale="severe weakness, incomplete eye closure",
            evidence_ids=["ev-1"],
        )
        score = build_hb_score([item])
        self.assertEqual(score.total, 4.0)
        self.assertEqual(score.items[0].evidence_ids, ["ev-1"])
        self.assertEqual(score.items[0].rationale, item.rationale)
        self.assertEqual(validate_scores([score]), [])

    def test_missing_grade_is_provisional_not_interpolated(self) -> None:
        score = build_hb_score({})
        self.assertIsNone(score.total)
        grade_item = item_by_id(score, HB_GRADE_ITEM)
        self.assertTrue(grade_item.missing)
        self.assertIsNone(grade_item.value)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "hb.grade"))

    def test_out_of_range_grade_flagged(self) -> None:
        score = build_hb_score({"hb.grade": 7})
        self.assertEqual(score.total, 7.0)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "out of range 1-6"))
        # the deterministic helper clamps instead of leaking 7
        self.assertEqual(hb_total({"hb.grade": 7}), 6.0)
        self.assertEqual(hb_total({"hb.grade": 0}), 1.0)
        self.assertIsNone(hb_total({}))

    def test_non_integer_grade_flagged(self) -> None:
        score = build_hb_score({"hb.grade": 2.5})
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "not an integer"))
        self.assertEqual(hb_grade({"hb.grade": 2.5}), 2.5)

    def test_support_items_are_optional_passthrough_evidence(self) -> None:
        score = build_hb_score(
            {
                "hb.grade": 3,
                "hb.rest_symmetry": 1,
                "hb.voluntary_motion": 1,
                "hb.synkinesis": 0,
            }
        )
        self.assertEqual(score.total, 3.0)
        self.assertEqual(len(score.items), 4)
        self.assertEqual(validate_scores([score]), [])


# --------------------------------------------------------------------------- #
# Sunnybrook
# --------------------------------------------------------------------------- #
class SunnybrookTests(unittest.TestCase):
    def test_normal_composite_100(self) -> None:
        score = build_sunnybrook_score(sb_values())
        self.assertEqual(score.scale, "Sunnybrook")
        self.assertEqual(score.total, 100.0)
        self.assertEqual(
            [item.item_id for item in score.items], list(scales.SB_ITEMS)
        )
        composite_item = item_by_id(score, SB_COMPOSITE_ITEM)
        self.assertEqual(composite_item.value, 100.0)
        self.assertFalse(composite_item.missing)
        self.assertEqual(validate_scores([score]), [])

    def test_mid_severity_formula(self) -> None:
        # RS = 5 * (1 + 2 + 1) = 20; VM = 4 * 19 = 76; synk = 2
        # composite = 76 - 20 - 2 = 54
        score = build_sunnybrook_score(
            sb_values(rest=(1, 2, 1), vol=(3, 4, 5, 4, 3), synk=(0, 1, 0, 1, 0))
        )
        self.assertEqual(score.total, 54.0)
        self.assertEqual(validate_scores([score]), [])

    def test_total_paralysis_composite_clipped_to_zero(self) -> None:
        # RS = 5 * 6 = 30 -> clamped to 20; VM = 4 * 5 = 20; synk = 15
        # composite = 20 - 20 - 15 = -15 -> clipped to 0 and recorded.
        score = build_sunnybrook_score(
            sb_values(rest=(2, 2, 2), vol=(1, 1, 1, 1, 1), synk=(3, 3, 3, 3, 3))
        )
        self.assertEqual(score.total, 0.0)
        self.assertTrue(issues_containing(score.notes.split("; "), "clamped"))
        self.assertIn("clamped", score.notes)
        self.assertIn("negative values reported as 0", score.notes)
        self.assertEqual(validate_scores([score]), [])

    def test_partial_missing_items_make_total_provisional(self) -> None:
        values = sb_values()
        del values["sb.vol_snarl"]
        score = build_sunnybrook_score(values)
        self.assertIsNone(score.total)
        self.assertTrue(item_by_id(score, "sb.vol_snarl").missing)
        self.assertTrue(item_by_id(score, SB_COMPOSITE_ITEM).missing)
        self.assertIn("missing required item(s)", score.notes)
        self.assertIn("sb.vol_snarl", score.notes)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "sb.vol_snarl"))
        self.assertFalse(issues_containing(issues, "out of range"))

    def test_missing_component_only_affects_its_subscore(self) -> None:
        values = sb_values()
        del values["sb.synk_smile"]
        breakdown = compute_sunnybrook(
            {item_id: values.get(item_id) for item_id in scales.SB_REQUIRED_ITEMS}
        )
        self.assertEqual(breakdown.voluntary_movement, 100.0)
        self.assertEqual(breakdown.resting_symmetry, 0.0)
        self.assertIsNone(breakdown.synkinesis)
        self.assertIsNone(breakdown.composite)
        self.assertEqual(breakdown.missing_items, ("sb.synk_smile",))

    def test_provided_composite_is_overridden_by_rule_engine(self) -> None:
        values = sb_values()
        values[SB_COMPOSITE_ITEM] = 50
        score = build_sunnybrook_score(values)
        self.assertEqual(score.total, 100.0)
        self.assertEqual(item_by_id(score, SB_COMPOSITE_ITEM).value, 100.0)
        self.assertIn("overridden", score.notes)
        self.assertEqual(validate_scores([score]), [])

    def test_illegal_values_are_flagged(self) -> None:
        values = sb_values(vol=(6, 5, 5, 5, 5))
        score = build_sunnybrook_score(values)
        issues = validate_scores([score])
        self.assertTrue(
            issues_containing(issues, "sb.vol_forehead: value 6 out of range 1-5")
        )

        values = sb_values(rest=(1.5, 0, 0))
        score = build_sunnybrook_score(values)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "sb.rest_eye"))
        self.assertTrue(issues_containing(issues, "not an integer"))

    def test_pure_score_helpers(self) -> None:
        self.assertEqual(resting_symmetry_score(0, 0, 0), 0.0)
        self.assertEqual(resting_symmetry_score(1, 2, 1), 20.0)
        self.assertEqual(resting_symmetry_score(2, 2, 2), 20.0)  # clamped
        self.assertEqual(voluntary_movement_score(1, 1, 1, 1, 1), 20.0)
        self.assertEqual(voluntary_movement_score(5, 5, 5, 5, 5), 100.0)
        self.assertEqual(synkinesis_score(0, 0, 0, 0, 0), 0.0)
        self.assertEqual(synkinesis_score(3, 3, 3, 3, 3), 15.0)
        self.assertEqual(composite_score(100, 0, 0), 100.0)
        self.assertEqual(composite_score(20, 20, 15), 0.0)
        self.assertEqual(composite_score(80, 0, 15), 65.0)


# --------------------------------------------------------------------------- #
# Sydney
# --------------------------------------------------------------------------- #
class SydneyTests(unittest.TestCase):
    def test_normal_movement_15_and_synkinesis_0(self) -> None:
        score = build_sydney_score(syd_values())
        self.assertEqual(score.scale, "Sydney")
        self.assertEqual(score.total, 15.0)
        self.assertEqual(score.synkinesis_total, 0.0)
        self.assertEqual(
            [item.item_id for item in score.items], list(scales.SYD_ITEMS)
        )
        self.assertEqual(item_by_id(score, SYD_MOVEMENT_TOTAL_ITEM).value, 15.0)
        self.assertEqual(item_by_id(score, SYD_SYNKINESIS_ITEM).value, 0.0)
        self.assertEqual(validate_scores([score]), [])

    def test_total_paralysis_movement_0_synkinesis_3_separate(self) -> None:
        score = build_sydney_score(syd_values(branches=(0, 0, 0, 0, 0), synk=3))
        self.assertEqual(score.total, 0.0)
        self.assertEqual(score.synkinesis_total, 3.0)
        # synkinesis must not leak into the movement total
        self.assertNotEqual(score.total, 3.0)
        self.assertEqual(validate_scores([score]), [])

    def test_scale_total_is_movement_total_not_18(self) -> None:
        score = build_sydney_score(syd_values(synk=3))
        self.assertEqual(score.total, 15.0)
        self.assertEqual(score.synkinesis_total, 3.0)
        self.assertNotEqual(score.total, 18.0)
        self.assertIn("not added", score.notes)

    def test_summing_synkinesis_into_total_is_rejected(self) -> None:
        score = build_sydney_score(syd_values(synk=3))
        tampered = replace(score, total=18.0)  # the Prompt 3.0 0-18 revised form
        issues = validate_scores([tampered])
        self.assertTrue(issues_containing(issues, "!= movement_total 15"))
        self.assertTrue(
            issues_containing(issues, "synkinesis was added"),
            issues,
        )
        self.assertTrue(issues_containing(issues, "0-18"))

    def test_provided_total_is_overridden_by_rule_engine(self) -> None:
        values = syd_values()
        values[SYD_MOVEMENT_TOTAL_ITEM] = 18
        score = build_sydney_score(values)
        self.assertEqual(score.total, 15.0)
        self.assertIn("overridden", score.notes)
        self.assertEqual(validate_scores([score]), [])

    def test_missing_branch_makes_movement_total_provisional(self) -> None:
        values = syd_values()
        del values["syd.buccal"]
        score = build_sydney_score(values)
        self.assertIsNone(score.total)
        self.assertEqual(score.synkinesis_total, 0.0)  # still separately available
        self.assertTrue(item_by_id(score, "syd.buccal").missing)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "syd.buccal"))

    def test_missing_synkinesis_only_keeps_movement_total(self) -> None:
        values = syd_values()
        del values[SYD_SYNKINESIS_ITEM]
        score = build_sydney_score(values)
        self.assertEqual(score.total, 15.0)
        self.assertIsNone(score.synkinesis_total)
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, SYD_SYNKINESIS_ITEM))
        self.assertFalse(issues_containing(issues, "movement total must be None"))

    def test_half_step_is_rejected_as_revised_scale(self) -> None:
        score = build_sydney_score(syd_values(branches=(2.5, 3, 3, 3, 3)))
        issues = validate_scores([score])
        self.assertTrue(issues_containing(issues, "0.5"))
        self.assertTrue(issues_containing(issues, "revised"))

    def test_pure_helpers(self) -> None:
        self.assertEqual(movement_total(dict(zip(SYD_BRANCH_ITEMS, (3,) * 5))), 15.0)
        self.assertEqual(movement_total(dict(zip(SYD_BRANCH_ITEMS, (0,) * 5))), 0.0)
        breakdown = compute_sydney(syd_values(synk=2))
        self.assertEqual(breakdown.movement_total, 15.0)
        self.assertEqual(breakdown.synkinesis, 2.0)
        self.assertEqual(breakdown.missing_items, ())
        self.assertEqual(breakdown.to_dict()["synkinesis"], 2.0)


# --------------------------------------------------------------------------- #
# validate_scores
# --------------------------------------------------------------------------- #
class ValidateScoresTests(unittest.TestCase):
    def test_valid_set_returns_empty_list(self) -> None:
        scores = build_scale_scores(
            {
                "HB": {"hb.grade": 2},
                "Sunnybrook": sb_values(),
                "Sydney": syd_values(),
            }
        )
        self.assertEqual(validate_scores(scores), [])

    def test_totals_and_derived_items_must_match(self) -> None:
        hb = build_hb_score({"hb.grade": 2})
        hb_bad = replace(hb, total=3.0)
        issues = validate_scores([hb_bad])
        self.assertTrue(issues_containing(issues, "HB: total 3"))
        self.assertTrue(issues_containing(issues, "!= hb.grade 2"))

        syd = build_sydney_score(syd_values(synk=1))
        tampered_items = [
            replace(item, value=14.0)
            if item.item_id == SYD_MOVEMENT_TOTAL_ITEM
            else item
            for item in syd.items
        ]
        issues = validate_scores([replace(syd, items=tampered_items)])
        self.assertTrue(issues_containing(issues, SYD_MOVEMENT_TOTAL_ITEM))

    def test_unknown_item_id_and_unknown_scale(self) -> None:
        hb = build_hb_score({"hb.grade": 2})
        hb.items.append(ItemScore(item_id="hb.motion", value=1))
        issues = validate_scores([hb])
        self.assertTrue(issues_containing(issues, "unknown item id 'hb.motion'"))

        issues = validate_scores([ScaleScore(scale="eFACE", total=80, items=[])])
        self.assertTrue(issues_containing(issues, "unknown scale"))

    def test_synkinesis_total_only_for_sydney(self) -> None:
        hb = build_hb_score({"hb.grade": 2})
        issues = validate_scores([replace(hb, synkinesis_total=1.0)])
        self.assertTrue(issues_containing(issues, "only valid for Sydney"))

    def test_duplicate_scale_and_duplicate_item_flagged(self) -> None:
        hb = build_hb_score({"hb.grade": 2})
        issues = validate_scores([hb, build_hb_score({"hb.grade": 2})])
        self.assertTrue(issues_containing(issues, "duplicate ScaleScore entry"))

        hb.items.append(ItemScore(item_id="hb.grade", value=2))
        issues = validate_scores([hb])
        self.assertTrue(issues_containing(issues, "duplicate item id"))

    def test_non_numeric_item_value_flagged(self) -> None:
        sb = build_sunnybrook_score(sb_values())
        for item in sb.items:
            if item.item_id == "sb.vol_smile":
                item.value = "five"  # type: ignore[assignment]
        issues = validate_scores([sb])
        self.assertTrue(issues_containing(issues, "non-numeric value"))

    def test_missing_flag_contradiction_flagged(self) -> None:
        hb = build_hb_score({"hb.grade": 2})
        hb.items[0] = replace(hb.items[0], missing=True)
        issues = validate_scores([hb])
        self.assertTrue(issues_containing(issues, "flagged missing=True"))

    def test_type_errors_are_loud(self) -> None:
        with self.assertRaises(TypeError):
            validate_scores("not-a-list")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_scores([{"scale": "HB"}])  # type: ignore[list-item]

    def test_empty_list_is_valid(self) -> None:
        self.assertEqual(validate_scores([]), [])


# --------------------------------------------------------------------------- #
# compare_gt
# --------------------------------------------------------------------------- #
class CompareGTTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scores = build_scale_scores(
            {
                "HB": {"hb.grade": 2},
                "Sunnybrook": sb_values(
                    rest=(0, 1, 0), vol=(4, 5, 4, 4, 5), synk=(0, 1, 0, 0, 0)
                ),
                "Sydney": syd_values(branches=(3, 2, 3, 3, 2), synk=1),
            }
        )

    def _row(self, comparisons: list[GTComparison], item_id: str) -> GTComparison:
        for comparison in comparisons:
            if comparison.item_id == item_id:
                return comparison
        raise AssertionError(f"{item_id!r} missing from comparisons")

    def test_exact_match_has_zero_delta_and_agree_true(self) -> None:
        # SB: RS = 5 * (0 + 1 + 0) = 5; VM = 4 * 22 = 88; synk = 1
        # -> composite 82. Sydney movement = 3+2+3+3+2 = 13, synk = 1.
        gt = {
            "HB": {"hb.grade": 2},
            "Sunnybrook": {
                **sb_values(
                    rest=(0, 1, 0), vol=(4, 5, 4, 4, 5), synk=(0, 1, 0, 0, 0)
                ),
                SB_COMPOSITE_ITEM: 82,
            },
            "Sydney": {
                **syd_values(branches=(3, 2, 3, 3, 2), synk=1),
                SYD_MOVEMENT_TOTAL_ITEM: 13,
            },
        }
        comparisons = compare_gt(self.scores, gt)
        self.assertTrue(comparisons)
        self.assertTrue(all(row.agree is True for row in comparisons), comparisons)
        self.assertTrue(all(row.delta == 0 for row in comparisons))
        hb_row = self._row(comparisons, "hb.grade")
        self.assertEqual(hb_row.scale, "HB")
        self.assertEqual(hb_row.ai_value, 2.0)
        self.assertEqual(hb_row.gt_value, 2.0)

    def test_mismatch_delta_and_agree_false(self) -> None:
        gt = {"HB": {"hb.grade": 3}}
        comparisons = compare_gt(self.scores, gt)
        hb_row = self._row(comparisons, "hb.grade")
        self.assertEqual(hb_row.delta, -1.0)  # ai 2 - gt 3
        self.assertFalse(hb_row.agree)

    def test_missing_gt_item_is_none_not_zero(self) -> None:
        gt = {"HB": {"hb.grade": 2}}
        comparisons = compare_gt(self.scores, gt)
        sb_row = self._row(comparisons, SB_COMPOSITE_ITEM)
        self.assertIsNotNone(sb_row.ai_value)
        self.assertIsNone(sb_row.gt_value)
        self.assertIsNone(sb_row.delta)
        self.assertIsNone(sb_row.agree)

    def test_flat_gt_and_short_nested_keys(self) -> None:
        flat = compare_gt(self.scores, {"hb.grade": 2})
        self.assertEqual(self._row(flat, "hb.grade").gt_value, 2.0)
        self.assertTrue(self._row(flat, "hb.grade").agree)

        nested_short = compare_gt(self.scores, {"HB": {"grade": 2}})
        self.assertEqual(self._row(nested_short, "hb.grade").gt_value, 2.0)

    def test_scale_scalar_gt_maps_to_total_item(self) -> None:
        hb_only = [build_hb_score({"hb.grade": 4})]
        comparisons = compare_gt(hb_only, {"HB": 4})
        row = self._row(comparisons, "hb.grade")
        self.assertEqual(row.gt_value, 4.0)
        self.assertTrue(row.agree)

    def test_totals_from_scale_score_are_compared(self) -> None:
        bare = ScaleScore(scale="HB", total=5, items=[])
        comparisons = compare_gt([bare], {"HB": 5})
        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0].item_id, "hb.grade")
        self.assertTrue(comparisons[0].agree)

    def test_sydney_synkinesis_compared_separately(self) -> None:
        comparisons = compare_gt(self.scores, {"Sydney": {"synkinesis": 2}})
        row = self._row(comparisons, SYD_SYNKINESIS_ITEM)
        self.assertEqual(row.ai_value, 1.0)
        self.assertEqual(row.gt_value, 2.0)
        self.assertEqual(row.delta, -1.0)
        self.assertFalse(row.agree)
        # and the movement total remains its own row, not 0-18
        movement_row = self._row(comparisons, SYD_MOVEMENT_TOTAL_ITEM)
        self.assertEqual(movement_row.ai_value, 13.0)

    def test_explicit_none_gt_marks_missing(self) -> None:
        comparisons = compare_gt(self.scores, {"Sunnybrook": {"sb.composite": None}})
        row = self._row(comparisons, SB_COMPOSITE_ITEM)
        self.assertIsNone(row.gt_value)
        self.assertIsNone(row.agree)

    def test_metadata_keys_are_ignored(self) -> None:
        comparisons = compare_gt(
            self.scores, {"rater_id": "doctor-1", "HB": {"hb.grade": 2}}
        )
        self.assertFalse(
            any(row.item_id == "rater_id" for row in comparisons)
        )

    def test_canonical_order(self) -> None:
        comparisons = compare_gt(self.scores, {"HB": {"hb.grade": 2}})
        self.assertEqual(comparisons[0].item_id, "hb.grade")

    def test_bad_gt_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            compare_gt(self.scores, ["hb.grade"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_gt(self.scores, {"hb.grade": "two"})

    def test_no_gt_returns_all_ai_items_with_none(self) -> None:
        comparisons = compare_gt(self.scores, {})
        expected = sum(len(score.items) for score in self.scores)
        self.assertEqual(len(comparisons), expected)
        self.assertTrue(all(row.gt_value is None for row in comparisons))


# --------------------------------------------------------------------------- #
# builders / serialisation
# --------------------------------------------------------------------------- #
class BuildScaleScoresTests(unittest.TestCase):
    def test_returns_all_three_scales_in_order(self) -> None:
        scores = build_scale_scores(
            {
                "HB": {"hb.grade": 3},
                "Sunnybrook": sb_values(),
                "Sydney": syd_values(),
            }
        )
        self.assertEqual([score.scale for score in scores], ["HB", "Sunnybrook", "Sydney"])
        self.assertEqual([score.total for score in scores], [3.0, 100.0, 15.0])

    def test_omitted_scales_are_still_emitted_as_missing(self) -> None:
        scores = build_scale_scores(None)
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(score.total is None for score in scores))
        self.assertTrue(all(any(item.missing for item in score.items) for score in scores))

    def test_unknown_scale_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_scale_scores({"eFACE": {}})

    def test_missing_items_are_materialised_for_every_item(self) -> None:
        hb = build_hb_score({})
        sb = build_sunnybrook_score({})
        syd = build_sydney_score({})
        self.assertEqual([item.item_id for item in hb.items], [HB_GRADE_ITEM])
        self.assertEqual([item.item_id for item in sb.items], list(scales.SB_ITEMS))
        self.assertEqual([item.item_id for item in syd.items], list(scales.SYD_ITEMS))
        for item in sb.items:
            self.assertTrue(item.missing)
            self.assertIsNone(item.value)
        for item in syd.items:
            self.assertTrue(item.missing)

    def test_scores_are_json_serialisable(self) -> None:
        scores = build_scale_scores(
            {
                "HB": {"hb.grade": 2},
                "Sunnybrook": sb_values(),
                "Sydney": syd_values(synk=1),
            }
        )
        payload = to_jsonable(scores)
        text = json.dumps(payload)
        self.assertIn("Sunnybrook", text)
        self.assertEqual(payload[2]["synkinesis_total"], 1.0)
        self.assertEqual(payload[2]["total"], 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
