"""Small helpers shared by the scale-rule modules.

These helpers keep the three builders (HB / Sunnybrook / Sydney) consistent:
same accepted input shapes, same missing-value handling, same confidence
aggregation and the same deterministic numeric formatting for ``notes``.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

from ..core.models import ItemScore

__all__ = [
    "ItemSource",
    "as_item_list",
    "item_map",
    "numeric_value",
    "to_number",
    "combine_confidence",
    "missing_item",
    "format_value",
    "note_join",
]

#: Accepted builder input: a list of :class:`ItemScore` (preferred, keeps
#: rationale/evidence), a plain ``{item_id: value}`` mapping, or ``None``.
ItemSource: TypeAlias = (
    Sequence[ItemScore] | Mapping[str, Any] | None
)


def as_item_list(items: ItemSource) -> list[ItemScore]:
    """Normalise the accepted builder inputs to ``list[ItemScore]``.

    A mapping value may be a plain number, ``None`` or an already-built
    :class:`ItemScore`. Plain ``None`` becomes a missing item.
    """
    if items is None:
        return []
    if isinstance(items, Mapping):
        result: list[ItemScore] = []
        for item_id, value in items.items():
            if isinstance(value, ItemScore):
                if value.item_id != item_id:
                    raise ValueError(
                        f"item_id mismatch: key {item_id!r} vs "
                        f"ItemScore.item_id {value.item_id!r}"
                    )
                result.append(value)
            elif value is None:
                result.append(missing_item(str(item_id)))
            else:
                result.append(ItemScore(item_id=str(item_id), value=value))
        return result
    if isinstance(items, Sequence):
        result = []
        for position, item in enumerate(items):
            if not isinstance(item, ItemScore):
                raise TypeError(
                    "scales builders accept ItemScore objects or a "
                    f"{{item_id: value}} mapping; got {type(item).__name__!r} "
                    f"at position {position}"
                )
            result.append(item)
        return result
    raise TypeError(
        "scales builders accept a sequence of ItemScore, a mapping or None; "
        f"got {type(items).__name__!r}"
    )


def item_map(items: Sequence[ItemScore]) -> dict[str, ItemScore]:
    """Map ``item_id -> ItemScore`` (last occurrence wins)."""
    return {item.item_id: item for item in items}


def to_number(value: Any) -> float | None:
    """Return *value* as ``float`` when it is a real number, else ``None``.

    Booleans are rejected: ``True`` is not a valid scale score.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        return float(value)
    return None


def numeric_value(item: ItemScore | None) -> float | None:
    """Scored value of *item*, or ``None`` when absent / missing / non-numeric."""
    if item is None or item.missing:
        return None
    return to_number(item.value)


def combine_confidence(items: Sequence[ItemScore]) -> str:
    """Aggregate item confidences, downgraded by missing items.

    Rules: any ``low`` or any missing item -> ``low``; else any ``moderate`` ->
    ``moderate``; else ``high``. No items -> ``moderate``.
    """
    if not items:
        return "moderate"
    level = "high"
    for item in items:
        if item.missing or item.value is None:
            return "low"
        confidence = item.confidence
        if confidence == "low":
            return "low"
        if confidence != "high":
            level = "moderate"
    return level


def missing_item(item_id: str, rationale: str = "") -> ItemScore:
    """Build the placeholder emitted for a required item with no score."""
    return ItemScore(
        item_id=item_id,
        value=None,
        confidence="low",
        rationale=rationale or "missing: no score provided",
        missing=True,
    )


def format_value(value: float | None) -> str:
    """Format a score for messages/notes: ints without ``.0``, else 2 dp."""
    if value is None:
        return "None"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def note_join(notes: Sequence[str]) -> str:
    """Join non-empty note fragments with ``"; "``."""
    return "; ".join(note for note in notes if note)
