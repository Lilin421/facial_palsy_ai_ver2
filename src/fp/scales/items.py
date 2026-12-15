"""Canonical item ids and numeric ranges for the three scales (T6).

The item ids are frozen by ``docs/04_task_breakdown.md`` section 3.1 and are
shared with T5 (VLM) and T7 (pipeline). Do not rename them.

Numeric conventions (docs/03_requirements_v0.3.md 4.4 and Prompt 3.0):

* HB            — grade I–VI stored as integers 1–6 (higher is worse).
* Sunnybrook    — resting symmetry 0–20, voluntary movement 20–100,
                  synkinesis 0–15, composite 0–100 (higher is better).
* Sydney        — five nerve branches 0–3 each -> movement total 0–15
                  (higher is better); synkinesis is a **separate** 0–3 score
                  (higher is worse) and is *not* added to the movement total.
                  The revised 0–18 composite from Prompt 3.0 is deliberately
                  not produced by this module.

All scored items are integers. Sydney is the original integer 0/1/2/3 scale;
the 0.5-step refinement from Prompt 3.0 is treated as a revised scale and is
rejected by :func:`fp.scales.validation.validate_scores`.
"""

from __future__ import annotations

from typing import Final

from ..core.labels import SYDNEY_BRANCHES

__all__ = [
    "HB_GRADE_ITEM",
    "HB_SUPPORT_ITEMS",
    "HB_ITEMS",
    "SB_REST_ITEMS",
    "SB_VOL_ITEMS",
    "SB_SYNK_ITEMS",
    "SB_COMPOSITE_ITEM",
    "SB_ITEMS",
    "SYD_BRANCH_ITEMS",
    "SYD_MOVEMENT_TOTAL_ITEM",
    "SYD_SYNKINESIS_ITEM",
    "SYD_ITEMS",
    "SCALE_ITEMS",
    "ITEM_SCALE",
    "ITEM_RANGES",
    "UNSTRUCTURED_ITEMS",
    "DERIVED_ITEMS",
    "SCALE_TOTAL_ITEM",
    "HB_TOTAL_RANGE",
    "SB_TOTAL_RANGE",
    "SYD_TOTAL_RANGE",
    "SYD_SYNKINESIS_RANGE",
    "scale_for_item",
    "canonical_items",
    "is_derived_item",
]

# --------------------------------------------------------------------------- #
# House–Brackmann (HB)
# --------------------------------------------------------------------------- #
HB_GRADE_ITEM: Final = "hb.grade"
#: Descriptive support items (evidence for the grade, not extra arithmetic).
#: Their values are qualitative/optional; the rule engine does not impose a
#: numeric range on them.
HB_SUPPORT_ITEMS: Final[tuple[str, ...]] = (
    "hb.rest_symmetry",
    "hb.voluntary_motion",
    "hb.synkinesis",
)
HB_ITEMS: Final[tuple[str, ...]] = (HB_GRADE_ITEM,) + HB_SUPPORT_ITEMS

HB_TOTAL_RANGE: Final[tuple[float, float]] = (1.0, 6.0)

# --------------------------------------------------------------------------- #
# Sunnybrook (SB)
# --------------------------------------------------------------------------- #
SB_REST_ITEMS: Final[tuple[str, ...]] = (
    "sb.rest_eye",
    "sb.rest_cheek",
    "sb.rest_mouth",
)
SB_VOL_ITEMS: Final[tuple[str, ...]] = (
    "sb.vol_forehead",
    "sb.vol_eye_closure",
    "sb.vol_smile",
    "sb.vol_snarl",
    "sb.vol_lip_pucker",
)
SB_SYNK_ITEMS: Final[tuple[str, ...]] = (
    "sb.synk_forehead",
    "sb.synk_eye_closure",
    "sb.synk_smile",
    "sb.synk_snarl",
    "sb.synk_lip_pucker",
)
SB_COMPOSITE_ITEM: Final = "sb.composite"
SB_ITEMS: Final[tuple[str, ...]] = (
    SB_REST_ITEMS + SB_VOL_ITEMS + SB_SYNK_ITEMS + (SB_COMPOSITE_ITEM,)
)

SB_TOTAL_RANGE: Final[tuple[float, float]] = (0.0, 100.0)

# --------------------------------------------------------------------------- #
# Sydney (SYD)
# --------------------------------------------------------------------------- #
SYD_BRANCH_ITEMS: Final[tuple[str, ...]] = tuple(
    f"syd.{branch}" for branch in SYDNEY_BRANCHES
)
SYD_MOVEMENT_TOTAL_ITEM: Final = "syd.movement_total"
SYD_SYNKINESIS_ITEM: Final = "syd.synkinesis"
SYD_ITEMS: Final[tuple[str, ...]] = (
    SYD_BRANCH_ITEMS + (SYD_SYNKINESIS_ITEM, SYD_MOVEMENT_TOTAL_ITEM)
)

SYD_TOTAL_RANGE: Final[tuple[float, float]] = (0.0, 15.0)
SYD_SYNKINESIS_RANGE: Final[tuple[float, float]] = (0.0, 3.0)

# --------------------------------------------------------------------------- #
# Lookup tables
# --------------------------------------------------------------------------- #
SCALE_ITEMS: Final[dict[str, tuple[str, ...]]] = {
    "HB": HB_ITEMS,
    "Sunnybrook": SB_ITEMS,
    "Sydney": SYD_ITEMS,
}

ITEM_SCALE: Final[dict[str, str]] = {
    item_id: scale for scale, item_ids in SCALE_ITEMS.items() for item_id in item_ids
}

#: Inclusive numeric range for every *scored* item id.
#:
#: Sunnybrook resting items are documented as 0/1 (eye, mouth) and 0/1/2
#: (cheek) in Prompt 3.0; the T6 spec accepts 0–2 for all three so a VLM that
#: returns the granular values is still usable. The weighted score is clamped
#: at 20 and the clamp is recorded in ``ScaleScore.notes``.
ITEM_RANGES: Final[dict[str, tuple[float, float]]] = {
    HB_GRADE_ITEM: HB_TOTAL_RANGE,
    "sb.rest_eye": (0.0, 2.0),
    "sb.rest_cheek": (0.0, 2.0),
    "sb.rest_mouth": (0.0, 2.0),
    "sb.vol_forehead": (1.0, 5.0),
    "sb.vol_eye_closure": (1.0, 5.0),
    "sb.vol_smile": (1.0, 5.0),
    "sb.vol_snarl": (1.0, 5.0),
    "sb.vol_lip_pucker": (1.0, 5.0),
    "sb.synk_forehead": (0.0, 3.0),
    "sb.synk_eye_closure": (0.0, 3.0),
    "sb.synk_smile": (0.0, 3.0),
    "sb.synk_snarl": (0.0, 3.0),
    "sb.synk_lip_pucker": (0.0, 3.0),
    SB_COMPOSITE_ITEM: SB_TOTAL_RANGE,
    "syd.temporal": (0.0, 3.0),
    "syd.zygomatic": (0.0, 3.0),
    "syd.buccal": (0.0, 3.0),
    "syd.marginal_mandibular": (0.0, 3.0),
    "syd.cervical": (0.0, 3.0),
    SYD_MOVEMENT_TOTAL_ITEM: SYD_TOTAL_RANGE,
    SYD_SYNKINESIS_ITEM: SYD_SYNKINESIS_RANGE,
}

#: Item ids whose numeric value is descriptive only (no range checks).
UNSTRUCTURED_ITEMS: Final[frozenset[str]] = frozenset(HB_SUPPORT_ITEMS)

#: Item ids computed deterministically by the rule engine.
DERIVED_ITEMS: Final[frozenset[str]] = frozenset(
    {SB_COMPOSITE_ITEM, SYD_MOVEMENT_TOTAL_ITEM}
)

#: The item id that mirrors ``ScaleScore.total`` for each scale.
SCALE_TOTAL_ITEM: Final[dict[str, str]] = {
    "HB": HB_GRADE_ITEM,
    "Sunnybrook": SB_COMPOSITE_ITEM,
    "Sydney": SYD_MOVEMENT_TOTAL_ITEM,
}

_SCALE_PREFIX: Final[dict[str, str]] = {
    "hb": "HB",
    "sb": "Sunnybrook",
    "syd": "Sydney",
}


def scale_for_item(item_id: str) -> str | None:
    """Return the scale owning *item_id* (contract id or unknown ``xx.`` prefix)."""
    scale = ITEM_SCALE.get(item_id)
    if scale is not None:
        return scale
    prefix = item_id.split(".", 1)[0]
    return _SCALE_PREFIX.get(prefix)


def canonical_items(scale: str) -> tuple[str, ...]:
    """Return the canonical item ids for *scale* (empty tuple if unknown)."""
    return SCALE_ITEMS.get(scale, ())


def is_derived_item(item_id: str) -> bool:
    """True if *item_id* is computed by the rule engine, not scored by the VLM."""
    return item_id in DERIVED_ITEMS
