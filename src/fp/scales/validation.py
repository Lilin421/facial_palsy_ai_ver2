"""Cross-scale consistency validation (FR-11).

``validate_scores`` is the deterministic gate between the VLM item scores /
rule-engine totals and publishing. It checks, per scale:

* value ranges and integer steps for every scored item;
* that derived totals match the scale formula exactly;
* that missing required items are marked provisional (``total is None``)
  instead of silently interpolated;
* that Sydney movement (0–15) and synkinesis (0–3) are **separate** and were
  not added into the 0–18 revised composite;
* that ``synkinesis_total`` is only used by Sydney;
* that no unknown or duplicate item ids / scale entries sneak in.

It returns a list of human-readable issue strings (empty list == valid). The
caller decides how to surface them (e.g. ``needs_review`` + block publish,
FR-11).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ..core.labels import SCALE_SET
from ..core.models import ItemScore, ScaleScore
from .common import format_value, numeric_value, to_number
from .items import (
    HB_GRADE_ITEM,
    HB_TOTAL_RANGE,
    ITEM_RANGES,
    SB_COMPOSITE_ITEM,
    SYD_BRANCH_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    SYD_TOTAL_RANGE,
    canonical_items,
)
from .sunnybrook import SB_REQUIRED_ITEMS, compute_sunnybrook
from .sydney import SYD_REQUIRED_ITEMS, compute_sydney

__all__ = ["validate_scores"]


def _close(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return False
    return math.isclose(left, right, abs_tol=1e-9)


def _fmt_range(low: float, high: float) -> str:
    return f"{format_value(low)}-{format_value(high)}"


def validate_scores(scores: Sequence[ScaleScore]) -> list[str]:
    """Validate a list of scale scores; return ``[]`` when everything is valid.

    Parameters
    ----------
    scores:
        The ``CaseResult.scores`` list produced by the rule-engine builders
        (or entered manually by a clinician).

    Raises
    ------
    TypeError
        If *scores* or one of its entries is not the expected type.
    """
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise TypeError(
            "validate_scores expects a sequence of ScaleScore, got "
            f"{type(scores).__name__!r}"
        )
    issues: list[str] = []
    seen_scales: dict[str, int] = {}
    for score in scores:
        if not isinstance(score, ScaleScore):
            raise TypeError(
                "validate_scores expects ScaleScore entries, got "
                f"{type(score).__name__!r}"
            )
        scale = score.scale
        if scale not in SCALE_SET:
            issues.append(
                f"unknown scale {scale!r}: expected one of "
                + ", ".join(sorted(SCALE_SET))
            )
            continue
        seen_scales[scale] = seen_scales.get(scale, 0) + 1
        if seen_scales[scale] > 1:
            issues.append(f"{scale}: duplicate ScaleScore entry")
        issues.extend(_validate_scale(score))
    return issues


# --------------------------------------------------------------------------- #
# per-scale validation
# --------------------------------------------------------------------------- #
def _validate_scale(score: ScaleScore) -> list[str]:
    scale = score.scale
    issues: list[str] = []
    items = list(score.items)
    by_id: dict[str, ItemScore] = {}
    canonical = canonical_items(scale)

    for item in items:
        if not isinstance(item, ItemScore):
            issues.append(
                f"{scale}: non-ItemScore entry {type(item).__name__!r} in items"
            )
            continue
        item_id = item.item_id
        if item_id in by_id:
            issues.append(f"{scale}: duplicate item id {item_id!r}")
        by_id[item_id] = item
        if item_id not in canonical:
            issues.append(
                f"{scale}: unknown item id {item_id!r} (see docs/04_task_breakdown.md 3.1)"
            )
        if item.missing and item.value is not None:
            issues.append(
                f"{scale}.{item_id}: flagged missing=True but value="
                f"{format_value(to_number(item.value))}"
            )
        if item.value is None or item.missing:
            continue
        value = to_number(item.value)
        if value is None:
            issues.append(
                f"{scale}.{item_id}: non-numeric value {item.value!r} "
                "(use None/missing=True for unavailable items)"
            )
            continue
        bounds = ITEM_RANGES.get(item_id)
        if bounds is not None:
            low, high = bounds
            if not (low <= value <= high):
                issues.append(
                    f"{scale}.{item_id}: value {format_value(value)} out of "
                    f"range {_fmt_range(low, high)}"
                )
            elif not value.is_integer():
                step_hint = (
                    "; original Sydney uses integers 0/1/2/3, the 0.5 step is a "
                    "revised scale"
                    if scale == "Sydney"
                    else ""
                )
                issues.append(
                    f"{scale}.{item_id}: value {format_value(value)} is not an "
                    f"integer (step 1 required){step_hint}"
                )

    if scale != "Sydney" and score.synkinesis_total is not None:
        issues.append(
            f"{scale}: synkinesis_total is only valid for Sydney "
            f"(got {format_value(to_number(score.synkinesis_total))})"
        )

    if scale == "HB":
        issues.extend(_validate_hb(by_id, score))
    elif scale == "Sunnybrook":
        issues.extend(_validate_sunnybrook(by_id, score))
    elif scale == "Sydney":
        issues.extend(_validate_sydney(by_id, score))
    return issues


def _validate_hb(by_id: dict[str, ItemScore], score: ScaleScore) -> list[str]:
    issues: list[str] = []
    grade_item = by_id.get(HB_GRADE_ITEM)
    if grade_item is None:
        issues.append(f"HB: missing required item {HB_GRADE_ITEM!r}")
        return issues
    grade = numeric_value(grade_item)
    if grade is None:
        issues.append(f"HB: {HB_GRADE_ITEM} has no score (manual entry needed)")
        return issues
    total = to_number(score.total)
    low, high = HB_TOTAL_RANGE
    if score.total is None:
        issues.append(
            f"HB: total is None although {HB_GRADE_ITEM}={format_value(grade)} "
            "is present"
        )
    elif total is None:
        issues.append(f"HB: non-numeric total {score.total!r}")
    else:
        if not _close(total, grade):
            issues.append(
                f"HB: total {format_value(total)} != {HB_GRADE_ITEM} "
                f"{format_value(grade)}"
            )
        if not (low <= total <= high):
            issues.append(
                f"HB: total {format_value(total)} out of range "
                f"{_fmt_range(low, high)}"
            )
    return issues


def _validate_sunnybrook(
    by_id: dict[str, ItemScore], score: ScaleScore
) -> list[str]:
    issues: list[str] = []
    values = {
        item_id: numeric_value(by_id.get(item_id)) for item_id in SB_REQUIRED_ITEMS
    }
    missing = [item_id for item_id, value in values.items() if value is None]
    breakdown = compute_sunnybrook(values)

    if missing:
        issues.append(
            "Sunnybrook: missing required item(s) " + ", ".join(missing)
        )
        if score.total is not None:
            issues.append(
                "Sunnybrook: total must be None (provisional) when required "
                "items are missing (no silent interpolation)"
            )
    else:
        total = to_number(score.total)
        if score.total is None:
            issues.append(
                "Sunnybrook: total is None although all required items are present"
            )
        elif total is None:
            issues.append(f"Sunnybrook: non-numeric total {score.total!r}")
        else:
            if not _close(total, breakdown.composite):
                issues.append(
                    f"Sunnybrook: total {format_value(total)} != computed "
                    f"composite {format_value(breakdown.composite)} "
                    "(VM - resting symmetry - synkinesis)"
                )
            if not (0 <= total <= 100):
                issues.append(
                    f"Sunnybrook: total {format_value(total)} out of range 0-100"
                )

    composite_item = by_id.get(SB_COMPOSITE_ITEM)
    if composite_item is None:
        issues.append(
            f"Sunnybrook: missing derived item {SB_COMPOSITE_ITEM!r} "
            "(rule engine must emit it)"
        )
    else:
        composite_value = numeric_value(composite_item)
        if breakdown.composite is not None:
            if composite_value is None:
                issues.append(
                    f"Sunnybrook.{SB_COMPOSITE_ITEM}: missing value although the "
                    f"composite is computable ({format_value(breakdown.composite)})"
                )
            elif not _close(composite_value, breakdown.composite):
                issues.append(
                    f"Sunnybrook.{SB_COMPOSITE_ITEM}: value "
                    f"{format_value(composite_value)} != computed "
                    f"{format_value(breakdown.composite)}"
                )
    return issues


def _validate_sydney(by_id: dict[str, ItemScore], score: ScaleScore) -> list[str]:
    issues: list[str] = []
    values = {
        item_id: numeric_value(by_id.get(item_id)) for item_id in SYD_REQUIRED_ITEMS
    }
    missing_branches = [
        item_id for item_id in SYD_BRANCH_ITEMS if values.get(item_id) is None
    ]
    synk_missing = values.get(SYD_SYNKINESIS_ITEM) is None
    breakdown = compute_sydney(values)
    computed_movement = breakdown.movement_total
    computed_synk = breakdown.synkinesis

    if missing_branches:
        issues.append(
            "Sydney: missing branch item(s) " + ", ".join(missing_branches)
        )
        if score.total is not None:
            issues.append(
                "Sydney: movement total must be None (provisional) when branch "
                "items are missing (no silent interpolation)"
            )
    else:
        total = to_number(score.total)
        if score.total is None:
            issues.append(
                "Sydney: movement total is None although all five branches are "
                "present"
            )
        elif total is None:
            issues.append(f"Sydney: non-numeric total {score.total!r}")
        else:
            if not _close(total, computed_movement):
                hint = ""
                if computed_synk is not None and _close(
                    total, (computed_movement or 0.0) + computed_synk
                ):
                    hint = (
                        " — looks like synkinesis was added; the original Sydney "
                        "movement total is 0-15, 0-18 is a revised composite"
                    )
                issues.append(
                    f"Sydney: total {format_value(total)} != movement_total "
                    f"{format_value(computed_movement)}{hint}"
                )
            low, high = SYD_TOTAL_RANGE
            if not (low <= total <= high):
                issues.append(
                    f"Sydney: movement total {format_value(total)} out of range "
                    f"{_fmt_range(low, high)} (synkinesis is separate, not added)"
                )

    movement_item = by_id.get(SYD_MOVEMENT_TOTAL_ITEM)
    if movement_item is None:
        issues.append(
            f"Sydney: missing derived item {SYD_MOVEMENT_TOTAL_ITEM!r} "
            "(rule engine must emit it)"
        )
    else:
        movement_value = numeric_value(movement_item)
        if computed_movement is not None:
            if movement_value is None:
                issues.append(
                    f"Sydney.{SYD_MOVEMENT_TOTAL_ITEM}: missing value although "
                    f"the movement total is computable "
                    f"({format_value(computed_movement)})"
                )
            elif not _close(movement_value, computed_movement):
                issues.append(
                    f"Sydney.{SYD_MOVEMENT_TOTAL_ITEM}: value "
                    f"{format_value(movement_value)} != computed "
                    f"{format_value(computed_movement)}"
                )

    if synk_missing:
        issues.append(f"Sydney: missing separate synkinesis item {SYD_SYNKINESIS_ITEM!r}")
        if score.synkinesis_total is not None:
            issues.append(
                "Sydney: synkinesis_total is set although "
                f"{SYD_SYNKINESIS_ITEM!r} is missing"
            )
    else:
        synk_total = to_number(score.synkinesis_total)
        if score.synkinesis_total is None:
            issues.append(
                f"Sydney: synkinesis_total is None although "
                f"{SYD_SYNKINESIS_ITEM}={format_value(computed_synk)} is present"
            )
        elif synk_total is None:
            issues.append(
                f"Sydney: non-numeric synkinesis_total {score.synkinesis_total!r}"
            )
        else:
            if not _close(synk_total, computed_synk):
                issues.append(
                    f"Sydney: synkinesis_total {format_value(synk_total)} != "
                    f"{SYD_SYNKINESIS_ITEM} {format_value(computed_synk)}"
                )
            if not (0 <= synk_total <= 3):
                issues.append(
                    f"Sydney: synkinesis_total {format_value(synk_total)} out of "
                    "range 0-3"
                )
    return issues
