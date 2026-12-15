"""Sydney Facial Nerve Grading System rules.

Original Sydney scale (docs/03_requirements_v0.3.md 4.4.1, D10):

* five nerve branches (temporal, zygomatic, buccal, marginal mandibular,
  cervical), each 0–3 -> movement total **0–15** (higher is better). The
  original scale uses integers 0/1/2/3; the 0.5 step from Prompt 3.0 is a
  revised scale and is rejected by the validator.
* synkinesis is a **separate** 0–3 score (higher is worse).

``ScaleScore.total`` is the movement total (0–15) and
``ScaleScore.synkinesis_total`` carries the separate 0–3 synkinesis score.
The two are never added together: the Prompt 3.0 "0–18" value is a revised
composite and is not produced here (confirmation B1 / D10).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..core.models import ItemScore, ScaleScore
from .common import (
    ItemSource,
    as_item_list,
    combine_confidence,
    format_value,
    item_map,
    missing_item,
    note_join,
    numeric_value,
)
from .items import (
    SYD_BRANCH_ITEMS,
    SYD_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    SYD_SYNKINESIS_RANGE,
    SYD_TOTAL_RANGE,
)

__all__ = [
    "SYD_REQUIRED_ITEMS",
    "SydneyBreakdown",
    "movement_total",
    "compute_sydney",
    "build_sydney_score",
]

#: Branch items plus the separate synkinesis item (the movement total is derived).
SYD_REQUIRED_ITEMS: tuple[str, ...] = SYD_BRANCH_ITEMS + (SYD_SYNKINESIS_ITEM,)

_MOVEMENT_MIN, _MOVEMENT_MAX = SYD_TOTAL_RANGE
_SYNK_MIN, _SYNK_MAX = SYD_SYNKINESIS_RANGE


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


@dataclass(frozen=True)
class SydneyBreakdown:
    """Deterministic intermediate values of one Sydney score set."""

    movement_total: float | None
    synkinesis: float | None
    missing_items: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "movement_total": self.movement_total,
            "synkinesis": self.synkinesis,
            "missing_items": list(self.missing_items),
            "notes": list(self.notes),
        }


def movement_total(branches: Mapping[str, float | None]) -> float | None:
    """Sum the five Sydney branch scores (0–15); ``None`` if any is missing."""
    values = []
    for item_id in SYD_BRANCH_ITEMS:
        value = branches.get(item_id)
        if value is None:
            return None
        values.append(float(value))
    return _clamp(sum(values), _MOVEMENT_MIN, _MOVEMENT_MAX)


def compute_sydney(values: Mapping[str, float | None]) -> SydneyBreakdown:
    """Compute the Sydney movement total and the separate synkinesis score.

    ``values`` maps canonical item ids to numbers / ``None`` (missing). A
    missing branch makes ``movement_total`` ``None``; a missing synkinesis item
    makes ``synkinesis`` ``None``. Neither is ever folded into the other.
    """
    missing_items = tuple(
        item_id for item_id in SYD_REQUIRED_ITEMS if values.get(item_id) is None
    )
    notes: list[str] = []

    branch_values = [values.get(item_id) for item_id in SYD_BRANCH_ITEMS]
    if any(value is None for value in branch_values):
        total: float | None = None
    else:
        raw_total = sum(float(value) for value in branch_values)  # type: ignore[arg-type]
        total = _clamp(raw_total, _MOVEMENT_MIN, _MOVEMENT_MAX)
        if not math.isclose(total, raw_total, abs_tol=1e-9):
            notes.append(
                "movement total "
                f"{format_value(raw_total)} clamped to {format_value(total)} (0-15)"
            )

    synk_value = values.get(SYD_SYNKINESIS_ITEM)
    if synk_value is None:
        synk: float | None = None
    else:
        raw_synk = float(synk_value)
        synk = _clamp(raw_synk, _SYNK_MIN, _SYNK_MAX)
        if not math.isclose(synk, raw_synk, abs_tol=1e-9):
            notes.append(
                "synkinesis score "
                f"{format_value(raw_synk)} clamped to {format_value(synk)} (0-3)"
            )

    return SydneyBreakdown(
        movement_total=total,
        synkinesis=synk,
        missing_items=missing_items,
        notes=tuple(notes),
    )


def build_sydney_score(
    items: ItemSource = None, *, notes: str = ""
) -> ScaleScore:
    """Build the Sydney :class:`ScaleScore` from item scores.

    ``total`` is the 0–15 movement total and ``synkinesis_total`` is the
    separate 0–3 synkinesis score. Missing required items become
    ``missing=True`` placeholders; the corresponding total is ``None``
    (provisional) rather than interpolated.
    """
    item_list = as_item_list(items)
    by_id = item_map(item_list)
    values = {
        item_id: numeric_value(by_id.get(item_id)) for item_id in SYD_REQUIRED_ITEMS
    }
    breakdown = compute_sydney(values)

    out_items: list[ItemScore] = []
    for item_id in SYD_ITEMS:
        if item_id == SYD_MOVEMENT_TOTAL_ITEM:
            provided = by_id.get(SYD_MOVEMENT_TOTAL_ITEM)
            out_items.append(
                ItemScore(
                    item_id=item_id,
                    value=breakdown.movement_total,
                    confidence=(
                        provided.confidence
                        if provided is not None
                        else ("low" if breakdown.movement_total is None else "moderate")
                    ),
                    rationale=(
                        provided.rationale
                        if provided is not None and provided.rationale
                        else "computed by rule engine: sum of five branches"
                    ),
                    evidence_ids=list(provided.evidence_ids) if provided else [],
                    missing=breakdown.movement_total is None,
                )
            )
        elif item_id in by_id:
            out_items.append(by_id[item_id])
        else:
            out_items.append(missing_item(item_id))

    for item in item_list:
        if item.item_id not in SYD_ITEMS:
            out_items.append(item)

    note_parts = [
        notes,
        "movement total 0-15 (five branches); synkinesis reported separately "
        "0-3 and not added to the movement total",
        *breakdown.notes,
    ]
    provided_total = numeric_value(by_id.get(SYD_MOVEMENT_TOTAL_ITEM))
    if (
        provided_total is not None
        and breakdown.movement_total is not None
        and not math.isclose(provided_total, breakdown.movement_total, abs_tol=1e-9)
    ):
        note_parts.append(
            f"provided {SYD_MOVEMENT_TOTAL_ITEM}={format_value(provided_total)} "
            f"overridden by computed {format_value(breakdown.movement_total)}"
        )
    if breakdown.missing_items:
        note_parts.append(
            "missing required item(s) "
            + ", ".join(breakdown.missing_items)
            + "; affected totals not computable (provisional)"
        )

    return ScaleScore(
        scale="Sydney",
        total=breakdown.movement_total,
        items=out_items,
        confidence=combine_confidence(out_items),
        notes=note_join(note_parts),
        synkinesis_total=breakdown.synkinesis,
    )
