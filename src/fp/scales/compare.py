"""Per-item AI vs ground-truth comparison (FR-21).

``compare_gt`` flattens a GT dictionary and compares it item by item with the
AI :class:`~fp.core.models.ScaleScore` list, producing one
:class:`~fp.core.models.GTComparison` per item:

* both sides present  -> ``delta = ai - gt`` and ``agree = delta == 0``;
* either side missing -> ``delta = None`` and ``agree = None`` (never a
  silent ``0`` / "agree");
* items present on only one side are still reported (with ``None`` on the
  missing side) so the review UI can show what the VLM added / skipped.

Accepted GT shapes
------------------
Nested by scale (preferred, matches the GT-entry UI)::

    {
        "HB": {"hb.grade": 3},
        "Sunnybrook": {"sb.rest_eye": 0, ..., "sb.composite": 66},
        "Sydney": {"syd.temporal": 3, ..., "syd.synkinesis": 1},
    }

Flat by item id::

    {"hb.grade": 3, "syd.temporal": 3, "syd.synkinesis": 1}

A scalar under a scale key is treated as that scale's total item
(``HB`` -> ``hb.grade``, ``Sunnybrook`` -> ``sb.composite``,
``Sydney`` -> ``syd.movement_total``). ``None`` marks a missing GT item; an
:class:`ItemScore` or a ``{"value": ...}`` mapping is also accepted as a
value. Unknown top-level keys are ignored so GT files may carry metadata
(e.g. ``rater_id``). Totals live in ``ScaleScore.total`` /
``synkinesis_total`` and are compared under the canonical item ids
(``hb.grade`` / ``sb.composite`` / ``syd.movement_total`` /
``syd.synkinesis``).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from ..core.labels import SCALES
from ..core.models import GTComparison, ItemScore, ScaleScore
from .common import numeric_value, to_number
from .items import (
    SCALE_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    canonical_items,
    scale_for_item,
)

__all__ = ["compare_gt"]


def _gt_number(value: Any, *, key: str) -> float | None:
    """Convert one GT value (number / None / ItemScore / {'value': ...})."""
    if value is None:
        return None
    if isinstance(value, ItemScore):
        return numeric_value(value)
    if isinstance(value, Mapping):
        if "value" not in value:
            raise TypeError(
                f"GT value for {key!r} is a mapping without a 'value' key: "
                f"{value!r}"
            )
        return _gt_number(value["value"], key=key)
    if isinstance(value, bool):
        raise TypeError(f"GT value for {key!r} must be a number, not bool")
    if isinstance(value, numbers.Real):
        return float(value)
    raise TypeError(
        f"GT value for {key!r} must be a number, None, ItemScore or "
        f"{{'value': ...}}; got {type(value).__name__!r}"
    )


def _resolve_gt_item(key: str, scale: str | None) -> str | None:
    if key in SCALE_TOTAL_ITEM.values() or scale_for_item(key) is not None:
        return key
    if scale is not None:
        prefix = {"HB": "hb", "Sunnybrook": "sb", "Sydney": "syd"}[scale]
        candidate = f"{prefix}.{key}"
        if scale_for_item(candidate) == scale:
            return candidate
    return None


def _flatten_gt(gt: Mapping[str, Any]) -> dict[str, float | None]:
    """Flatten the accepted GT shapes to ``{item_id: value | None}``."""
    flat: dict[str, float | None] = {}
    for key, value in gt.items():
        if key in SCALES:
            if isinstance(value, Mapping):
                for nested_key, nested_value in value.items():
                    item_id = _resolve_gt_item(str(nested_key), key)
                    if item_id is None:
                        continue
                    flat[item_id] = _gt_number(nested_value, key=str(nested_key))
            else:
                # Scalar under a scale key == that scale's total item.
                flat[SCALE_TOTAL_ITEM[key]] = _gt_number(value, key=key)
            continue
        item_id = _resolve_gt_item(str(key), None)
        if item_id is None:
            # Metadata / unknown key: not a score, ignore.
            continue
        flat[item_id] = _gt_number(value, key=str(key))
    return flat


def _collect_ai(scores: Sequence[ScaleScore] | None) -> dict[str, float | None]:
    """Flatten AI scores to ``{item_id: value | None}``; totals as items."""
    values: dict[str, float | None] = {}
    if scores is None:
        return values
    for score in scores:
        if not isinstance(score, ScaleScore):
            raise TypeError(
                "compare_gt expects ScaleScore entries, got "
                f"{type(score).__name__!r}"
            )
        for item in score.items:
            if not isinstance(item, ItemScore):
                continue
            values[item.item_id] = numeric_value(item)
        total_item = SCALE_TOTAL_ITEM.get(score.scale)
        if (
            total_item is not None
            and values.get(total_item) is None
            and score.total is not None
        ):
            values[total_item] = to_number(score.total)
        if (
            score.scale == "Sydney"
            and values.get(SYD_SYNKINESIS_ITEM) is None
            and score.synkinesis_total is not None
        ):
            values[SYD_SYNKINESIS_ITEM] = to_number(score.synkinesis_total)
    return values


def compare_gt(
    ai_scores: Sequence[ScaleScore] | None, gt: Mapping[str, Any]
) -> list[GTComparison]:
    """Return one :class:`GTComparison` per item present on either side.

    Rows are ordered by the canonical scale/item order from
    ``docs/04_task_breakdown.md`` 3.1, followed by any non-canonical (but
    ``hb.`` / ``sb.`` / ``syd.``-prefixed) items sorted by id.
    """
    if not isinstance(gt, Mapping):
        raise TypeError(
            f"compare_gt expects a GT mapping, got {type(gt).__name__!r}"
        )
    ai_values = _collect_ai(ai_scores)
    gt_values = _flatten_gt(gt)

    ordered: list[str] = []
    seen: set[str] = set()
    for scale in SCALES:
        for item_id in canonical_items(scale):
            if (
                item_id in seen
                or (item_id not in ai_values and item_id not in gt_values)
            ):
                continue
            seen.add(item_id)
            ordered.append(item_id)
    extras = sorted(
        item_id
        for item_id in (set(ai_values) | set(gt_values))
        if item_id not in seen and scale_for_item(item_id) is not None
    )
    ordered.extend(extras)

    comparisons: list[GTComparison] = []
    for item_id in ordered:
        ai_value = ai_values.get(item_id)
        gt_value = gt_values.get(item_id)
        if ai_value is None and gt_value is None:
            continue
        delta: float | None = None
        agree: bool | None = None
        if ai_value is not None and gt_value is not None:
            delta = float(ai_value) - float(gt_value)
            if delta == 0:
                delta = 0.0  # normalise -0.0
            agree = math.isclose(delta, 0.0, abs_tol=1e-9)
        comparisons.append(
            GTComparison(
                item_id=item_id,
                scale=scale_for_item(item_id) or "unknown",
                gt_value=gt_value,
                ai_value=ai_value,
                delta=delta,
                agree=agree,
            )
        )
    return comparisons
