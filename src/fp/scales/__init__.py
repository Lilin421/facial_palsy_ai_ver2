"""T6 — deterministic rule engine for HB / Sunnybrook / Sydney (FR-10/11/21).

The VLM only produces per-item scores (design judgement D4); this package turns
them into the three :class:`~fp.core.models.ScaleScore` totals with fixed
formulas, validates the result, and compares it with a single clinician's
ground truth item by item.

Quick start::

    from fp.scales import (
        build_hb_score,
        build_sunnybrook_score,
        build_sydney_score,
        build_scale_scores,
        validate_scores,
        compare_gt,
    )

    hb  = build_hb_score({"hb.grade": 3})
    sb  = build_sunnybrook_score(sunnybrook_values)   # see fp.scales.items
    syd = build_sydney_score(sydney_values)

    scores = build_scale_scores({
        "HB": {"hb.grade": 3},
        "Sunnybrook": sunnybrook_values,
        "Sydney": sydney_values,
    })
    issues = validate_scores(scores)          # [] when internally consistent
    diffs = compare_gt(scores, gt_dict)       # list[GTComparison]

Builders accept either a list of :class:`~fp.core.models.ItemScore` (keeps
rationale / evidence ids, preferred) or a plain ``{item_id: value}`` mapping.
Missing required items become ``missing=True`` placeholders and derived
totals become ``None`` (provisional) — never silently interpolated.

Scale conventions (docs/03_requirements_v0.3.md 4.4, docs/04_task_breakdown.md
3.1):

* HB: total = grade 1–6 (higher is worse).
* Sunnybrook: total = composite 0–100 (higher is better).
* Sydney: ``total`` = movement total 0–15 (higher is better);
  ``synkinesis_total`` = separate synkinesis 0–3 (higher is worse), never
  added into the movement total (no 0–18 revised composite).
"""

from __future__ import annotations

from collections.abc import Mapping

from ..core.models import ScaleScore
from .common import ItemSource
from .compare import compare_gt
from .hb import (
    VALID_HB_GRADES,
    build_hb_score,
    hb_grade,
    hb_total,
)
from .items import (
    HB_GRADE_ITEM,
    HB_ITEMS,
    ITEM_RANGES,
    SCALE_ITEMS,
    SCALE_TOTAL_ITEM,
    SB_COMPOSITE_ITEM,
    SB_ITEMS,
    SB_REST_ITEMS,
    SB_SYNK_ITEMS,
    SB_VOL_ITEMS,
    SYD_BRANCH_ITEMS,
    SYD_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    canonical_items,
    scale_for_item,
)
from .sunnybrook import (
    SB_REQUIRED_ITEMS,
    SunnybrookBreakdown,
    build_sunnybrook_score,
    composite_score,
    compute_sunnybrook,
    resting_symmetry_score,
    synkinesis_score,
    voluntary_movement_score,
)
from .sydney import (
    SYD_REQUIRED_ITEMS,
    SydneyBreakdown,
    build_sydney_score,
    compute_sydney,
    movement_total,
)
from .validation import validate_scores

__all__ = [
    # builders
    "build_hb_score",
    "build_sunnybrook_score",
    "build_sydney_score",
    "build_scale_scores",
    # pure computation / breakdowns
    "hb_grade",
    "hb_total",
    "VALID_HB_GRADES",
    "SunnybrookBreakdown",
    "compute_sunnybrook",
    "resting_symmetry_score",
    "voluntary_movement_score",
    "synkinesis_score",
    "composite_score",
    "SydneyBreakdown",
    "compute_sydney",
    "movement_total",
    # validation / GT comparison
    "validate_scores",
    "compare_gt",
    # item contract
    "ItemSource",
    "HB_GRADE_ITEM",
    "HB_ITEMS",
    "SB_COMPOSITE_ITEM",
    "SB_ITEMS",
    "SB_REST_ITEMS",
    "SB_SYNK_ITEMS",
    "SB_VOL_ITEMS",
    "SB_REQUIRED_ITEMS",
    "SYD_BRANCH_ITEMS",
    "SYD_ITEMS",
    "SYD_MOVEMENT_TOTAL_ITEM",
    "SYD_SYNKINESIS_ITEM",
    "SYD_REQUIRED_ITEMS",
    "SCALE_ITEMS",
    "SCALE_TOTAL_ITEM",
    "ITEM_RANGES",
    "canonical_items",
    "scale_for_item",
]


def build_scale_scores(
    items_by_scale: Mapping[str, ItemSource] | None = None,
) -> list[ScaleScore]:
    """Build all three :class:`ScaleScore` objects from a per-scale mapping.

    ``items_by_scale`` maps ``"HB"`` / ``"Sunnybrook"`` / ``"Sydney"`` to
    either a list of :class:`~fp.core.models.ItemScore` or an
    ``{item_id: value}`` mapping. Omitted scales are still emitted (with all
    required items marked missing) so the report always has three scales.

    Raises
    ------
    ValueError
        For an unknown scale key or a non-mapping argument.
    """
    if items_by_scale is None:
        items_by_scale = {}
    if not isinstance(items_by_scale, Mapping):
        raise ValueError(
            "build_scale_scores expects a mapping of scale -> items, got "
            f"{type(items_by_scale).__name__!r}"
        )
    unknown = set(items_by_scale) - {"HB", "Sunnybrook", "Sydney"}
    if unknown:
        raise ValueError(
            "unknown scale key(s) "
            + ", ".join(sorted(map(str, unknown)))
            + "; expected HB, Sunnybrook, Sydney"
        )
    return [
        build_hb_score(items_by_scale.get("HB")),
        build_sunnybrook_score(items_by_scale.get("Sunnybrook")),
        build_sydney_score(items_by_scale.get("Sydney")),
    ]
