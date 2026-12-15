"""Sunnybrook Facial Grading System rules.

Formula (Prompt 3.0 / docs/03_requirements_v0.3.md FR-10):

* resting symmetry: eye + cheek + mouth raw 0–6 (standard rubric: eye 0/1,
  cheek 0/1/2, mouth 0/1) -> weighted ``RS = 5 * raw`` clamped to 0–20.
* voluntary movement: five expressions scored 1–5 -> ``VM = 4 * sum``
  (20–100).
* synkinesis: five expressions scored 0–3 -> ``SYNK = sum`` (0–15).
* composite: ``VM - RS - SYNK`` clamped to 0–100; negative values are
  reported as 0 and the clamp is recorded in ``ScaleScore.notes``
  (deterministic rule, FR-11).

The composite is always recomputed here; a VLM-provided ``sb.composite`` is
overridden (the override is recorded) because the rule engine — not the model
— does the arithmetic (design judgement D4).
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
    SB_COMPOSITE_ITEM,
    SB_ITEMS,
    SB_REST_ITEMS,
    SB_SYNK_ITEMS,
    SB_TOTAL_RANGE,
    SB_VOL_ITEMS,
)

__all__ = [
    "SB_REQUIRED_ITEMS",
    "SunnybrookBreakdown",
    "resting_symmetry_score",
    "voluntary_movement_score",
    "synkinesis_score",
    "composite_score",
    "compute_sunnybrook",
    "build_sunnybrook_score",
]

#: Items the VLM must score before the composite can be computed.
SB_REQUIRED_ITEMS: tuple[str, ...] = SB_REST_ITEMS + SB_VOL_ITEMS + SB_SYNK_ITEMS

_REST_MIN, _REST_MAX = 0.0, 20.0
_VOL_MIN, _VOL_MAX = 20.0, 100.0
_SYNK_MIN, _SYNK_MAX = 0.0, 15.0


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


@dataclass(frozen=True)
class SunnybrookBreakdown:
    """Deterministic intermediate values of one Sunnybrook score set."""

    rest_raw: float | None
    resting_symmetry: float | None
    voluntary_movement: float | None
    synkinesis: float | None
    composite: float | None
    missing_items: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rest_raw": self.rest_raw,
            "resting_symmetry": self.resting_symmetry,
            "voluntary_movement": self.voluntary_movement,
            "synkinesis": self.synkinesis,
            "composite": self.composite,
            "missing_items": list(self.missing_items),
            "notes": list(self.notes),
        }


def resting_symmetry_score(eye: float, cheek: float, mouth: float) -> float:
    """Weighted resting symmetry score ``5 * (eye + cheek + mouth)`` (0–20)."""
    return _clamp(5.0 * (eye + cheek + mouth), _REST_MIN, _REST_MAX)


def voluntary_movement_score(
    forehead: float,
    eye_closure: float,
    smile: float,
    snarl: float,
    lip_pucker: float,
) -> float:
    """Weighted voluntary movement score ``4 * sum`` (20–100)."""
    total = forehead + eye_closure + smile + snarl + lip_pucker
    return _clamp(4.0 * total, _VOL_MIN, _VOL_MAX)


def synkinesis_score(
    forehead: float,
    eye_closure: float,
    smile: float,
    snarl: float,
    lip_pucker: float,
) -> float:
    """Sunnybrook synkinesis total ``sum`` (0–15)."""
    total = forehead + eye_closure + smile + snarl + lip_pucker
    return _clamp(total, _SYNK_MIN, _SYNK_MAX)


def composite_score(
    voluntary_movement: float, resting_symmetry: float, synkinesis: float
) -> float:
    """Composite ``VM - RS - SYNK`` clamped to 0–100 (negative -> 0)."""
    raw = voluntary_movement - resting_symmetry - synkinesis
    return _clamp(raw, SB_TOTAL_RANGE[0], SB_TOTAL_RANGE[1])


def compute_sunnybrook(
    values: Mapping[str, float | None]
) -> SunnybrookBreakdown:
    """Compute all Sunnybrook subscores from an ``{item_id: value}`` mapping.

    ``None`` marks a missing item; a missing component makes its derived score
    (and the composite) ``None`` so the caller can mark the result provisional
    instead of silently interpolating (FR-12).
    """
    missing_items = tuple(
        item_id for item_id in SB_REQUIRED_ITEMS if values.get(item_id) is None
    )
    notes: list[str] = []

    rest_values = [values.get(item_id) for item_id in SB_REST_ITEMS]
    if any(value is None for value in rest_values):
        rest_raw: float | None = None
        resting: float | None = None
    else:
        rest_nums = [float(value) for value in rest_values]  # type: ignore[arg-type]
        rest_raw = sum(rest_nums)
        resting_raw = 5.0 * rest_raw
        resting = _clamp(resting_raw, _REST_MIN, _REST_MAX)
        if not math.isclose(resting, resting_raw, abs_tol=1e-9):
            notes.append(
                "resting symmetry weighted score "
                f"{format_value(resting_raw)} clamped to {format_value(resting)}"
                " (0-20)"
            )

    vol_values = [values.get(item_id) for item_id in SB_VOL_ITEMS]
    if any(value is None for value in vol_values):
        voluntary: float | None = None
    else:
        vol_nums = [float(value) for value in vol_values]  # type: ignore[arg-type]
        voluntary_raw = 4.0 * sum(vol_nums)
        voluntary = _clamp(voluntary_raw, _VOL_MIN, _VOL_MAX)
        if not math.isclose(voluntary, voluntary_raw, abs_tol=1e-9):
            notes.append(
                "voluntary movement weighted score "
                f"{format_value(voluntary_raw)} clamped to "
                f"{format_value(voluntary)} (20-100)"
            )

    synk_values = [values.get(item_id) for item_id in SB_SYNK_ITEMS]
    if any(value is None for value in synk_values):
        synk: float | None = None
    else:
        synk_nums = [float(value) for value in synk_values]  # type: ignore[arg-type]
        synk_raw = sum(synk_nums)
        synk = _clamp(synk_raw, _SYNK_MIN, _SYNK_MAX)
        if not math.isclose(synk, synk_raw, abs_tol=1e-9):
            notes.append(
                "synkinesis total "
                f"{format_value(synk_raw)} clamped to {format_value(synk)} (0-15)"
            )

    if resting is None or voluntary is None or synk is None:
        composite: float | None = None
    else:
        composite_raw = voluntary - resting - synk
        composite = _clamp(composite_raw, SB_TOTAL_RANGE[0], SB_TOTAL_RANGE[1])
        if not math.isclose(composite, composite_raw, abs_tol=1e-9):
            notes.append(
                "composite "
                f"{format_value(composite_raw)} clamped to "
                f"{format_value(composite)} (VM - RS - synkinesis, 0-100; "
                "negative values reported as 0)"
            )

    return SunnybrookBreakdown(
        rest_raw=rest_raw,
        resting_symmetry=resting,
        voluntary_movement=voluntary,
        synkinesis=synk,
        composite=composite,
        missing_items=missing_items,
        notes=tuple(notes),
    )


def _replace_value(item: ItemScore | None, value: float | None) -> ItemScore:
    """Copy *item* (or create one) with the deterministically derived *value*."""
    if item is None:
        return ItemScore(
            item_id=SB_COMPOSITE_ITEM,
            value=value,
            confidence="low" if value is None else "moderate",
            rationale="computed by rule engine",
            missing=value is None,
        )
    return ItemScore(
        item_id=item.item_id,
        value=value,
        confidence=item.confidence,
        rationale=item.rationale,
        evidence_ids=list(item.evidence_ids),
        missing=value is None,
    )


def build_sunnybrook_score(
    items: ItemSource = None, *, notes: str = ""
) -> ScaleScore:
    """Build the Sunnybrook :class:`ScaleScore` from item scores.

    ``ScaleScore.total`` is the 0–100 composite. Missing required items are
    emitted as ``missing=True`` placeholders and make ``total`` ``None``
    (provisional), never interpolated.
    """
    item_list = as_item_list(items)
    by_id = item_map(item_list)
    values = {item_id: numeric_value(by_id.get(item_id)) for item_id in SB_REQUIRED_ITEMS}
    breakdown = compute_sunnybrook(values)

    out_items: list[ItemScore] = []
    for item_id in SB_ITEMS:
        if item_id == SB_COMPOSITE_ITEM:
            out_items.append(_replace_value(by_id.get(item_id), breakdown.composite))
        elif item_id in by_id:
            out_items.append(by_id[item_id])
        else:
            out_items.append(missing_item(item_id))

    # Keep unrecognised caller-provided items for auditing/UI; the validator
    # flags them as contract drift.
    for item in item_list:
        if item.item_id not in SB_ITEMS:
            out_items.append(item)

    note_parts = [notes, *breakdown.notes]
    provided_composite = numeric_value(by_id.get(SB_COMPOSITE_ITEM))
    if (
        provided_composite is not None
        and breakdown.composite is not None
        and not math.isclose(provided_composite, breakdown.composite, abs_tol=1e-9)
    ):
        note_parts.append(
            f"provided sb.composite={format_value(provided_composite)} overridden "
            f"by computed {format_value(breakdown.composite)}"
        )
    if breakdown.missing_items:
        note_parts.append(
            "missing required item(s) "
            + ", ".join(breakdown.missing_items)
            + "; composite not computable (provisional)"
        )

    return ScaleScore(
        scale="Sunnybrook",
        total=breakdown.composite,
        items=out_items,
        confidence=combine_confidence(out_items),
        notes=note_join(note_parts),
    )
