"""House–Brackmann (HB) grade rules.

HB is an ordinal I–VI scale (higher is worse). The VLM grades the whole face;
this module stores the grade as an integer 1–6 and exposes the supporting
descriptive items (``hb.rest_symmetry``, ``hb.voluntary_motion``,
``hb.synkinesis``) as evidence without doing any arithmetic on them.
"""

from __future__ import annotations

from ..core.models import ItemScore, ScaleScore
from .common import (
    ItemSource,
    as_item_list,
    combine_confidence,
    item_map,
    missing_item,
    note_join,
    numeric_value,
)
from .items import (
    HB_GRADE_ITEM,
    HB_ITEMS,
    HB_TOTAL_RANGE,
    canonical_items,
    is_derived_item,
)

__all__ = [
    "HB_GRADE_MIN",
    "HB_GRADE_MAX",
    "VALID_HB_GRADES",
    "hb_grade",
    "build_hb_score",
    "hb_total",
]

HB_GRADE_MIN = int(HB_TOTAL_RANGE[0])
HB_GRADE_MAX = int(HB_TOTAL_RANGE[1])
VALID_HB_GRADES: tuple[int, ...] = tuple(
    range(HB_GRADE_MIN, HB_GRADE_MAX + 1)
)


def hb_grade(items: ItemSource) -> float | None:
    """Return the numeric HB grade from *items* (``None`` when missing)."""
    return numeric_value(item_map(as_item_list(items)).get(HB_GRADE_ITEM))


def hb_total(items: ItemSource) -> float | None:
    """Return the deterministic HB total (the grade item, clamped 1–6)."""
    grade = hb_grade(items)
    if grade is None:
        return None
    low, high = HB_TOTAL_RANGE
    return float(min(high, max(low, grade)))


def build_hb_score(items: ItemSource = None, *, notes: str = "") -> ScaleScore:
    """Build the HB :class:`ScaleScore`.

    ``total`` is the grade item (1–6). A missing grade is emitted as a
    ``missing=True`` placeholder so the UI / evidence bundle can render
    "missing" instead of silently dropping it. The three support items are
    optional descriptive evidence: they are passed through untouched when the
    VLM provides them and are not counted as missing when it does not.

    Invalid values (e.g. grade 0 or 7) are preserved and reported by
    :func:`fp.scales.validation.validate_scores` rather than silently fixed;
    only the derived ``hb_total`` helper clamps.
    """
    item_list = as_item_list(items)
    by_id = item_map(item_list)
    grade_value = numeric_value(by_id.get(HB_GRADE_ITEM))

    out_items: list[ItemScore] = []
    for item_id in canonical_items("HB"):
        item = by_id.get(item_id)
        if item is not None:
            out_items.append(item)
        elif item_id == HB_GRADE_ITEM:
            out_items.append(missing_item(item_id, "missing: HB grade not provided"))

    # Preserve any caller-provided extra items after the canonical block; the
    # validator flags them so contract drift is visible.
    for item in item_list:
        if item.item_id not in HB_ITEMS and not is_derived_item(item.item_id):
            out_items.append(item)

    note_parts = [notes]
    if grade_value is None:
        note_parts.append("missing hb.grade: HB total not computable")
    low, high = HB_TOTAL_RANGE
    if grade_value is not None and not (low <= grade_value <= high):
        note_parts.append(
            f"out-of-range hb.grade {grade_value:g} (expected {low:g}-{high:g})"
        )

    return ScaleScore(
        scale="HB",
        total=grade_value,
        items=out_items,
        confidence=combine_confidence(out_items),
        notes=note_join(note_parts),
    )
