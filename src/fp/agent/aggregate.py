"""Deterministic score aggregation: per-action analyses -> three-scale report (T15).

This module is the only place where per-expression VLM observations become
final scale scores.  The model never does arithmetic here: every total is
computed by :mod:`fp.scales` from integer item values mapped from the
:class:`~fp.agent.models.ExpressionAnalysis` objects produced by
:mod:`fp.agent.analyze` (one analysis per approved clip).

Public entry point
------------------
``aggregate_analyses(analyses, video)`` returns an
:class:`~fp.agent.models.AggregatedReport` with:

* ``scores`` -- ``{"HB": ScaleScore, "Sunnybrook": ScaleScore,
  "Sydney": ScaleScore}``.  ``ScaleScore.total`` is the scale total produced by
  :func:`fp.scales.build_scale_scores` (HB grade 1-6, Sunnybrook composite
  0-100, Sydney movement 0-15); ``ScaleScore.synkinesis_total`` carries the
  **separate** Sydney synkinesis 0-3.
* ``analyses`` -- every input analysis (all attempts are kept for audit; the
  report notes state which attempt was used).
* ``consistency`` -- ``isolated_abnormality``, ``needs_review``, ``issues``,
  ``overrides`` and ``data_completeness`` (schema 5 in
  ``agent/reference/schemas.md``).
* ``confidence`` -- report-level confidence (see the confidence policy below).
* ``notes`` -- mapping decisions, HB supporting findings, missing data,
  cross-checks, rule versions and the "decision support, not a diagnosis"
  statement.

Value mapping (``agent/skills/score_aggregation/SKILL.md`` section 2)
---------------------------------------------------------------------
Sunnybrook voluntary items come from the **best attested** analysis for each
item: highest confidence first, then the more specific action on a tie
(``big_smile`` over ``gentle_smile``, ``forced_eye_closure`` over
``gentle_eye_closure``, ``raise_upper_lip`` > ``nose_wrinkle`` >
``depress_lower_lip``).  The paired ``sb.synk_*`` item is taken from the same
analysis.  ``rest`` maps ``rest_eye_0_2`` / ``rest_cheek_0_2`` /
``rest_mouth_0_2`` to ``sb.rest_*``.  ``repeated_blinking`` may support
``sb.vol_eye_closure`` only when no eye-closure clip exists (noted).

Sydney branch values use the documented 1-5 -> 0-3 crosswalk::

    5 -> 3   4 -> 2   3 -> 2   2 -> 1   1 -> 0

This crosswalk is **project-operational, not a validated conversion**; it is
versioned with this rule engine (``CROSSWALK_VERSION``), is recorded in the
report notes, and caps mapped Sydney confidence at ``moderate``.  Sydney
movement (0-15) and synkinesis (0-3) are always kept separate -- this module
never emits a 0-18 composite.

HB grade uses the explicit P1 rule table from the aggregation skill (first
match wins) over the mapped movement values, resting raw score and maximum
synkinesis.  The grade is a **project rule table, not a validated HB
algorithm**; the descriptive support items (``hb.rest_symmetry``,
``hb.voluntary_motion``, ``hb.synkinesis``) are derived as evidence and never
added into the grade.

Isolated-abnormality rule (skill section 5, architecture section 7)
-------------------------------------------------------------------
Explicit abnormality threshold used here:

* an expression analysis is **abnormal** when ``movement_0_5 < 5`` (only 5 is
  normal; 4 is mild but definite abnormality) **or** ``asymmetry_0_1 >= 0.3``;
* resting is **abnormal** when any ``sb.rest_*`` item is ``>= 1`` and is only
  considered **normal** when all three rest items are available and zero;
* synkinesis is **abnormal** when any ``synkinesis_0_3 >= 1``.

If exactly one distinct action is abnormal, resting is normal and there is no
synkinesis, ``consistency.isolated_abnormality`` is set to ``true``, report
confidence is capped at ``moderate`` and a review note is emitted.  Two or
more abnormal actions, abnormal resting, or synkinesis mark the finding as
consistent (no cap).  The count uses distinct action labels: repeated attempts
of the same expression count once.

Confidence policy
-----------------
Report confidence starts from the lowest confidence among the usable analyses
(``low`` if none).  Because the P1 HB rule table and the Sydney crosswalk are
project-operational mappings, report confidence is capped at ``moderate``; the
isolated-abnormality rule also caps at ``moderate``.  Completeness is reported
separately (``data_completeness`` and the provisional note) instead of
silently downgrading the confidence of what *was* observed.

``consistency.needs_review`` is set when :func:`fp.scales.validate_scores`
returns any issue (including missing required items) or when input values had
to be coerced.  Cross-check findings that are informational only (e.g. HB I
with a Sunnybrook composite below 90) are recorded in ``notes`` and never
change a score silently.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from fp.core.labels import EXPRESSION_LABELS, is_valid_label
from fp.core.models import ItemScore, ScaleScore
from fp.scales import (
    HB_GRADE_ITEM,
    SB_COMPOSITE_ITEM,
    SB_REST_ITEMS,
    SB_SYNK_ITEMS,
    SB_VOL_ITEMS,
    SYD_BRANCH_ITEMS,
    SYD_MOVEMENT_TOTAL_ITEM,
    SYD_SYNKINESIS_ITEM,
    build_scale_scores,
    validate_scores,
)

from .models import AggregatedReport, ExpressionAnalysis

__all__ = [
    "ABNORMAL_ASYMMETRY_MIN",
    "ABNORMAL_MOVEMENT_MAX",
    "ABNORMAL_REST_MIN",
    "ABNORMAL_SYNKINESIS_MIN",
    "CROSSWALK_VERSION",
    "ISOLATED_NOTE",
    "RULE_VERSION",
    "SYDNEY_CROSSWALK",
    "aggregate_analyses",
    "sydney_crosswalk",
]

#: Version of this aggregation rule engine (recorded in every report).
RULE_VERSION: str = "aggregate-p1@1"

#: Version of the project-operational Sunnybrook movement -> Sydney branch map.
CROSSWALK_VERSION: str = "sydney-movement-1-5-to-0-3@1"

#: ``movement_0_5`` below 5 marks an abnormal action attempt.  Only 5 is normal
#: (clinician-confirmed); 4 is mild but definite abnormality.
ABNORMAL_MOVEMENT_MAX: int = 4

#: ``asymmetry_0_1`` at or above this value marks an abnormal action attempt.
ABNORMAL_ASYMMETRY_MIN: float = 0.3

#: A Sunnybrook resting sub-item at or above this value is abnormal.
ABNORMAL_REST_MIN: int = 1

#: A ``synkinesis_0_3`` value at or above this marks synkinesis as abnormal.
ABNORMAL_SYNKINESIS_MIN: int = 1

#: Minimum number of expression analyses for the HB rule table (rule 1).
HB_MIN_EXPRESSION_ANALYSES: int = 6

#: Project-operational 1-5 Sunnybrook movement -> 0-3 Sydney branch crosswalk.
#: The 4 -> 2 step is deliberately conservative ("almost complete with mild
#: asymmetry" is not a normal branch).  NOT a validated conversion.
SYDNEY_CROSSWALK: dict[int, int] = {5: 3, 4: 2, 3: 2, 2: 1, 1: 0}

#: Exact review note required by the isolated-abnormality rule.
ISOLATED_NOTE: str = (
    "Single abnormal action with normal rest and no synkinesis; this may be a "
    "normal variant, a clip artefact, or a focal deficit. Do not upgrade "
    "severity from one clip; clinician review required."
)

#: Mapping disclaimer recorded in every report.
_MAPPING_WARNING: str = (
    "The HB grade uses a project-operational P1 rule table and the Sydney "
    "branch values use a project-operational 1-5 -> 0-3 crosswalk; neither is "
    "a validated clinical conversion. A clinician must confirm every result."
)

_STATUSES: frozenset[str] = frozenset({"ok", "low_confidence", "failed"})
_CONFIDENCE_LEVELS: tuple[str, ...] = ("low", "moderate", "high")
_CONFIDENCE_RANK: dict[str, int] = {
    "low": 0,
    "moderate": 1,
    "high": 2,
}

#: ``ExpressionAnalysis.regional_scores`` key -> Sunnybrook resting item id.
_REST_FIELDS: dict[str, str] = {
    "sb.rest_eye": "rest_eye_0_2",
    "sb.rest_cheek": "rest_cheek_0_2",
    "sb.rest_mouth": "rest_mouth_0_2",
}

#: Sunnybrook voluntary item -> candidate source actions, most specific first.
#: The order is only a tie-break; higher analysis confidence always wins.
_VOLUNTARY_SOURCES: dict[str, tuple[str, ...]] = {
    "sb.vol_forehead": ("raise_eyebrows",),
    "sb.vol_eye_closure": ("forced_eye_closure", "gentle_eye_closure"),
    "sb.vol_smile": ("big_smile", "gentle_smile"),
    "sb.vol_snarl": ("raise_upper_lip", "nose_wrinkle", "depress_lower_lip"),
    "sb.vol_lip_pucker": ("lip_pucker",),
}

#: Sunnybrook voluntary item -> its paired synkinesis item.
_SYNKINESIS_FOR_VOLUNTARY: dict[str, str] = {
    "sb.vol_forehead": "sb.synk_forehead",
    "sb.vol_eye_closure": "sb.synk_eye_closure",
    "sb.vol_smile": "sb.synk_smile",
    "sb.vol_snarl": "sb.synk_snarl",
    "sb.vol_lip_pucker": "sb.synk_lip_pucker",
}

#: Eye-closure source actions for the HB ``mv_eye`` definition.
_CLOSURE_ACTIONS: tuple[str, ...] = ("gentle_eye_closure", "forced_eye_closure")

#: Sydney branch item -> actions mapped to that branch (skill section 2.2).
_SYDNEY_BRANCH_SOURCES: dict[str, tuple[str, ...]] = {
    "syd.temporal": ("raise_eyebrows",),
    "syd.zygomatic": (
        "gentle_eye_closure",
        "forced_eye_closure",
        "repeated_blinking",
    ),
    "syd.buccal": (
        "gentle_smile",
        "big_smile",
        "puff_cheeks",
        "nose_wrinkle",
        "raise_upper_lip",
        "lip_pucker",
    ),
    "syd.marginal_mandibular": ("depress_lower_lip",),
    "syd.cervical": ("platysma",),
}

#: Required scored items per scale, for ``data_completeness.evaluable_items``.
_REQUIRED_ITEMS: dict[str, tuple[str, ...]] = {
    "HB": (HB_GRADE_ITEM,),
    "Sunnybrook": SB_REST_ITEMS + SB_VOL_ITEMS + SB_SYNK_ITEMS,
    "Sydney": SYD_BRANCH_ITEMS + (SYD_SYNKINESIS_ITEM,),
}

_REQUIRED_ACTIONS: int = len(EXPRESSION_LABELS)

#: Derived items are emitted by the rule engine; they are never "missing input".
_DERIVED_ITEMS: frozenset[str] = frozenset(
    {SB_COMPOSITE_ITEM, SYD_MOVEMENT_TOTAL_ITEM}
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _join(parts: Sequence[str]) -> str:
    return "; ".join(part for part in parts if part)


def _cap_confidence(level: str, cap: str) -> str:
    """Return *level* capped at *cap* (``low`` < ``moderate`` < ``high``)."""
    if _CONFIDENCE_RANK.get(level, 0) <= _CONFIDENCE_RANK.get(cap, 0):
        return level
    return cap


def _min_confidence(records: Sequence["_ActionRecord"]) -> str:
    ranks = [record.confidence_rank for record in records if record.usable]
    if not ranks:
        return "low"
    return _CONFIDENCE_LEVELS[min(ranks)]


def _le(value: float | None, limit: float) -> bool:
    """True only when *value* is known and ``<= limit``."""
    return value is not None and value <= limit


def _ge(value: float | None, limit: float) -> bool:
    """True only when *value* is known and ``>= limit``."""
    return value is not None and value >= limit


def _missing_item(item_id: str, rationale: str) -> ItemScore:
    """Build the ``missing=True`` placeholder for a required item."""
    return ItemScore(
        item_id=item_id,
        value=None,
        confidence="low",
        rationale=rationale,
        missing=True,
    )


def _unique_evidence(records: Sequence["_ActionRecord"]) -> list[str]:
    seen: list[str] = []
    for record in records:
        evidence = record.evidence_id
        if evidence and evidence not in seen:
            seen.append(evidence)
    return seen


def _derived_placeholder(
    item_id: str, rationale: str, items: Sequence[ItemScore]
) -> ItemScore:
    """Placeholder for a rule-engine derived item, carrying mapped evidence.

    The scale builders overwrite the value with their deterministic total; the
    placeholder only supplies the rationale and evidence links so every item in
    the report is traceable.
    """
    evidence: list[str] = []
    for item in items:
        for evidence_id in item.evidence_ids:
            if evidence_id and evidence_id not in evidence:
                evidence.append(evidence_id)
    return ItemScore(
        item_id=item_id,
        value=None,
        confidence="moderate",
        rationale=rationale,
        evidence_ids=evidence,
        missing=True,
    )


def _coerce_number(
    value: Any,
    low: float,
    high: float,
    *,
    integer: bool,
    label: str,
    issues: list[str],
) -> float | None:
    """Coerce one regional-score value into its documented range.

    ``None`` / non-numeric values become ``None`` (missing).  Numeric values
    are rounded to an integer when the contract requires one and clamped into
    ``[low, high]``; every coercion is recorded as an issue so the report is
    marked ``needs_review`` instead of silently changing a score.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        issues.append(f"{label}: non-numeric value {value!r} treated as missing")
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        issues.append(f"{label}: non-finite value {value!r} treated as missing")
        return None
    if integer:
        rounded = int(math.floor(number + 0.5))
        if rounded != number:
            issues.append(
                f"{label}: non-integer value {number:g} rounded to {rounded}"
            )
        number = float(rounded)
    if number < low or number > high:
        clamped = min(float(high), max(float(low), number))
        issues.append(
            f"{label}: value {number:g} outside {low:g}-{high:g}, "
            f"clamped to {clamped:g}"
        )
        number = clamped
    return number


def sydney_crosswalk(movement: int) -> int:
    """Map a Sunnybrook 1-5 movement value to a 0-3 Sydney branch value.

    Project-operational (``CROSSWALK_VERSION``), **not** a validated
    conversion: 5->3, 4->2, 3->2, 2->1, 1->0.
    """
    if isinstance(movement, bool) or not isinstance(movement, numbers.Real):
        raise ValueError(
            f"movement must be an integer 1-5 for the Sydney crosswalk, "
            f"got {movement!r}"
        )
    value = float(movement)
    if not value.is_integer():
        raise ValueError(
            f"movement must be an integer 1-5 for the Sydney crosswalk, "
            f"got {movement!r}"
        )
    try:
        return SYDNEY_CROSSWALK[int(value)]
    except KeyError as exc:
        raise ValueError(
            f"movement must be an integer 1-5 for the Sydney crosswalk, "
            f"got {movement!r}"
        ) from exc


# --------------------------------------------------------------------------- #
# parsed analysis records
# --------------------------------------------------------------------------- #
@dataclass
class _ActionRecord:
    """One ``ExpressionAnalysis`` with parsed, range-checked regional scores."""

    analysis: ExpressionAnalysis
    action: str
    position: int
    status: str
    confidence: str
    movement: int | None = None
    asymmetry: float | None = None
    synkinesis: int | None = None
    rest: dict[str, int] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """True when the analysis is not ``failed`` (values still may be missing)."""
        return self.status in ("ok", "low_confidence")

    @property
    def clip(self) -> str:
        return self.analysis.clip_path

    @property
    def evidence_id(self) -> str:
        return self.clip or f"analysis:{self.action}"

    @property
    def confidence_rank(self) -> int:
        return _CONFIDENCE_RANK.get(self.confidence, 0)


def _coerce_analysis(entry: Any, position: int) -> ExpressionAnalysis:
    """Accept an :class:`ExpressionAnalysis` or its ``to_dict()`` mapping."""
    if isinstance(entry, ExpressionAnalysis):
        return entry
    if isinstance(entry, Mapping):
        try:
            return ExpressionAnalysis(**dict(entry))
        except TypeError as exc:  # unknown field / bad payload
            raise TypeError(
                f"analysis {position}: cannot build ExpressionAnalysis from "
                f"mapping: {exc}"
            ) from exc
    raise TypeError(
        f"analysis {position}: expected ExpressionAnalysis or a mapping, "
        f"got {type(entry).__name__!r}"
    )


def _parse_analyses(
    analyses: Sequence[Any] | None, issues: list[str]
) -> list[_ActionRecord]:
    """Parse and range-check every analysis into an :class:`_ActionRecord`."""
    if analyses is None:
        return []
    if isinstance(analyses, (str, bytes)) or not isinstance(analyses, Sequence):
        raise TypeError(
            "aggregate_analyses expects a sequence of ExpressionAnalysis, "
            f"got {type(analyses).__name__!r}"
        )
    records: list[_ActionRecord] = []
    for position, entry in enumerate(analyses):
        analysis = _coerce_analysis(entry, position)
        action = str(analysis.action)
        if not is_valid_label(action):
            raise ValueError(
                f"analysis {position}: unknown action label {action!r}; "
                "expected one of " + ", ".join(EXPRESSION_LABELS + ["rest"])
            )
        status = str(analysis.status)
        if status not in _STATUSES:
            raise ValueError(
                f"analysis {position} ({action}): unknown status {status!r}; "
                "expected one of " + ", ".join(sorted(_STATUSES))
            )
        confidence = str(analysis.confidence)
        if confidence not in _CONFIDENCE_RANK:
            issues.append(
                f"{action}: unknown confidence {confidence!r} treated as moderate"
            )
            confidence = "moderate"
        if status == "low_confidence":
            # Provisional analysis -> provisional item confidence.
            confidence = "low"

        scores = analysis.regional_scores or {}
        if not isinstance(scores, Mapping):
            raise ValueError(
                f"analysis {position} ({action}): regional_scores must be a "
                f"mapping, got {type(scores).__name__!r}"
            )

        record = _ActionRecord(
            analysis=analysis,
            action=action,
            position=position,
            status=status,
            confidence=confidence,
        )
        if status == "failed":
            # A failed clip is missing evidence, never normal scores.
            if scores:
                issues.append(
                    f"{action}: failed analysis carried regional_scores; "
                    "ignored (treated as missing)"
                )
            records.append(record)
            continue

        if action == "rest":
            for item_id, key in _REST_FIELDS.items():
                value = _coerce_number(
                    scores.get(key),
                    0.0,
                    2.0,
                    integer=True,
                    label=f"{action}.{key}",
                    issues=issues,
                )
                if value is not None:
                    record.rest[item_id] = int(value)
            record.asymmetry = _coerce_number(
                scores.get("asymmetry_0_1"),
                0.0,
                1.0,
                integer=False,
                label=f"{action}.asymmetry_0_1",
                issues=issues,
            )
        else:
            movement = _coerce_number(
                scores.get("movement_0_5"),
                1.0,
                5.0,
                integer=True,
                label=f"{action}.movement_0_5",
                issues=issues,
            )
            record.movement = None if movement is None else int(movement)
            record.asymmetry = _coerce_number(
                scores.get("asymmetry_0_1"),
                0.0,
                1.0,
                integer=False,
                label=f"{action}.asymmetry_0_1",
                issues=issues,
            )
            synkinesis = _coerce_number(
                scores.get("synkinesis_0_3"),
                0.0,
                3.0,
                integer=True,
                label=f"{action}.synkinesis_0_3",
                issues=issues,
            )
            record.synkinesis = None if synkinesis is None else int(synkinesis)
            if status == "ok" and record.movement is None:
                issues.append(
                    f"{action}: status='ok' but movement_0_5 is missing; "
                    "the affected items are treated as missing"
                )
        records.append(record)
    return records


# --------------------------------------------------------------------------- #
# selection helpers
# --------------------------------------------------------------------------- #
def _group_by_action(records: Sequence[_ActionRecord]) -> dict[str, list[_ActionRecord]]:
    grouped: dict[str, list[_ActionRecord]] = {}
    for record in records:
        grouped.setdefault(record.action, []).append(record)
    return grouped


def _best_attempt(records: Sequence[_ActionRecord]) -> _ActionRecord | None:
    """Highest-confidence usable attempt; ties go to the last attempt."""
    candidates = [record for record in records if record.usable]
    if not candidates:
        return None
    return max(candidates, key=lambda record: (record.confidence_rank, record.position))


def _select_voluntary_record(
    grouped: Mapping[str, list[_ActionRecord]], actions: Sequence[str]
) -> _ActionRecord | None:
    """Best attested record for one Sunnybrook voluntary item.

    Confidence wins first; the action preference order is only a tie-break,
    matching the "more specific action" rule in the aggregation skill.
    """
    best: _ActionRecord | None = None
    best_key: tuple[int, int] | None = None
    for preference, action in enumerate(actions):
        attempts = [
            record
            for record in grouped.get(action, [])
            if record.usable and record.movement is not None
        ]
        record = _best_attempt(attempts)
        if record is None:
            continue
        key = (record.confidence_rank, -preference)
        if best_key is None or key > best_key:
            best = record
            best_key = key
    return best


# --------------------------------------------------------------------------- #
# Sunnybrook mapping
# --------------------------------------------------------------------------- #
@dataclass
class _SunnybrookMapping:
    items: list[ItemScore]
    rest_values: dict[str, int | None]
    vol_values: dict[str, int | None]
    synk_values: dict[str, int | None]
    selected_actions: dict[str, str]
    rest_record: _ActionRecord | None


def _map_sunnybrook(
    records: Sequence[_ActionRecord], notes: list[str]
) -> _SunnybrookMapping:
    """Map analyses to the 3 resting + 5 voluntary + 5 synkinesis items."""
    grouped = _group_by_action(records)
    items: list[ItemScore] = []
    rest_values: dict[str, int | None] = {item_id: None for item_id in SB_REST_ITEMS}
    vol_values: dict[str, int | None] = {item_id: None for item_id in SB_VOL_ITEMS}
    synk_values: dict[str, int | None] = {item_id: None for item_id in SB_SYNK_ITEMS}
    selected_actions: dict[str, str] = {}

    rest_record = _best_attempt(grouped.get("rest", []))
    if rest_record is None:
        notes.append(
            "Missing rest analysis: the three Sunnybrook resting items are "
            "missing and the composite is not computable."
        )
    for item_id in SB_REST_ITEMS:
        key = _REST_FIELDS[item_id]
        value = rest_record.rest.get(item_id) if rest_record is not None else None
        if value is None:
            reason = (
                "missing: no rest analysis"
                if rest_record is None
                else f"missing: rest analysis did not report {key}"
            )
            items.append(_missing_item(item_id, reason))
            continue
        rest_values[item_id] = value
        items.append(
            ItemScore(
                item_id=item_id,
                value=value,
                confidence=rest_record.confidence,
                rationale=f"rest analysis ({key}={value})",
                evidence_ids=[rest_record.evidence_id],
                missing=False,
            )
        )

    for vol_item in SB_VOL_ITEMS:
        actions = _VOLUNTARY_SOURCES[vol_item]
        record = _select_voluntary_record(grouped, actions)
        fallback = False
        if record is None and vol_item == "sb.vol_eye_closure":
            # repeated_blinking may support closure only when no closure clip exists.
            blinking = _best_attempt(
                [
                    candidate
                    for candidate in grouped.get("repeated_blinking", [])
                    if candidate.usable and candidate.movement is not None
                ]
            )
            if blinking is not None:
                record = blinking
                fallback = True
        synk_item = _SYNKINESIS_FOR_VOLUNTARY[vol_item]

        if record is None:
            items.append(
                _missing_item(
                    vol_item,
                    "missing: no valid analysis for " + " / ".join(actions),
                )
            )
            items.append(
                _missing_item(
                    synk_item,
                    "missing: no valid analysis for " + " / ".join(actions),
                )
            )
            continue

        selected_actions[vol_item] = record.action
        vol_values[vol_item] = record.movement
        rationale = (
            f"mapped from {record.action} movement_0_5={record.movement}"
        )
        if fallback:
            rationale += " (repeated_blinking supports closure: no closure clip available)"
            notes.append(
                "sb.vol_eye_closure was supported by repeated_blinking because "
                "no gentle/forced eye-closure analysis was available."
            )
        items.append(
            ItemScore(
                item_id=vol_item,
                value=record.movement,
                confidence=record.confidence,
                rationale=rationale,
                evidence_ids=[record.evidence_id],
                missing=False,
            )
        )
        if record.synkinesis is None:
            items.append(
                _missing_item(
                    synk_item,
                    f"missing: {record.action} did not report synkinesis_0_3",
                )
            )
        else:
            synk_values[synk_item] = record.synkinesis
            items.append(
                ItemScore(
                    item_id=synk_item,
                    value=record.synkinesis,
                    confidence=record.confidence,
                    rationale=(
                        f"mapped from {record.action} "
                        f"synkinesis_0_3={record.synkinesis}"
                    ),
                    evidence_ids=[record.evidence_id],
                    missing=False,
                )
            )

    if selected_actions:
        notes.append(
            "Sunnybrook source actions: "
            + ", ".join(
                f"{item_id}={action}"
                for item_id, action in selected_actions.items()
            )
            + "."
        )
    items.append(
        _derived_placeholder(
            SB_COMPOSITE_ITEM,
            "computed by rule engine: VM - resting symmetry - synkinesis",
            items,
        )
    )
    return _SunnybrookMapping(
        items=items,
        rest_values=rest_values,
        vol_values=vol_values,
        synk_values=synk_values,
        selected_actions=selected_actions,
        rest_record=rest_record,
    )


# --------------------------------------------------------------------------- #
# Sydney mapping
# --------------------------------------------------------------------------- #
@dataclass
class _SydneyMapping:
    items: list[ItemScore]
    branches: dict[str, int | None]
    synkinesis: int | None
    selected_actions: dict[str, str]


def _map_sydney(
    records: Sequence[_ActionRecord], notes: list[str]
) -> _SydneyMapping:
    """Map analyses to the five 0-3 branches plus the separate 0-3 synkinesis."""
    items: list[ItemScore] = []
    branches: dict[str, int | None] = {item_id: None for item_id in SYD_BRANCH_ITEMS}
    selected_actions: dict[str, str] = {}

    for branch_item in SYD_BRANCH_ITEMS:
        actions = _SYDNEY_BRANCH_SOURCES[branch_item]
        candidates: list[tuple[int, _ActionRecord]] = []
        for action in actions:
            for record in records:
                if record.action != action or not record.usable:
                    continue
                if record.movement is None:
                    continue
                candidates.append((sydney_crosswalk(record.movement), record))
        if not candidates:
            items.append(
                _missing_item(
                    branch_item,
                    "missing: no valid analysis mapped to " + " / ".join(actions),
                )
            )
            continue
        value, record = max(
            candidates,
            key=lambda pair: (
                pair[0],
                pair[1].confidence_rank,
                pair[1].position,
            ),
        )
        branches[branch_item] = value
        selected_actions[branch_item] = record.action
        # The crosswalk is project-operational, so mapped branch confidence is
        # capped at moderate regardless of the underlying analysis confidence.
        confidence = _cap_confidence(record.confidence, "moderate")
        items.append(
            ItemScore(
                item_id=branch_item,
                value=value,
                confidence=confidence,
                rationale=(
                    f"crosswalked from {record.action} movement_0_5="
                    f"{record.movement} -> {value} (project-operational "
                    f"{CROSSWALK_VERSION}; not a validated conversion)"
                ),
                evidence_ids=[record.evidence_id],
                missing=False,
            )
        )

    synk_candidates = [
        (record.synkinesis, record)
        for record in records
        if record.usable and record.synkinesis is not None
    ]
    if not synk_candidates:
        items.append(
            _missing_item(
                SYD_SYNKINESIS_ITEM,
                "missing: no analysis reported synkinesis_0_3",
            )
        )
        synkinesis: int | None = None
    else:
        value, record = max(
            synk_candidates,
            key=lambda pair: (pair[0], pair[1].confidence_rank, pair[1].position),
        )
        synkinesis = value
        items.append(
            ItemScore(
                item_id=SYD_SYNKINESIS_ITEM,
                value=value,
                confidence=record.confidence,
                rationale=(
                    f"maximum observed synkinesis_0_3={value} "
                    f"({record.action}); separate from the movement total"
                ),
                evidence_ids=[record.evidence_id],
                missing=False,
            )
        )

    notes.append(
        "Sydney branches use the project-operational 1-5 -> 0-3 crosswalk "
        f"({CROSSWALK_VERSION}); mapped branch confidence is capped at "
        "moderate. Movement (0-15) and synkinesis (0-3) are reported "
        "separately; no 0-18 composite is produced."
    )
    items.append(
        _derived_placeholder(
            SYD_MOVEMENT_TOTAL_ITEM,
            "computed by rule engine: sum of the five Sydney branches (0-15); "
            "synkinesis is separate",
            items,
        )
    )
    return _SydneyMapping(
        items=items,
        branches=branches,
        synkinesis=synkinesis,
        selected_actions=selected_actions,
    )


# --------------------------------------------------------------------------- #
# HB rule table
# --------------------------------------------------------------------------- #
@dataclass
class _HbMapping:
    items: list[ItemScore]
    grade: int | None
    rule: str
    rest_raw: int | None
    mv_min: int | None
    mv_mean: float | None
    mv_eye: int | None
    synk_max: int | None
    support: dict[str, float]


def _hb_rest_symmetry_level(rest_raw: int) -> int:
    """``hb.rest_symmetry`` support item: 0 (normal) .. 3 (severe)."""
    if rest_raw <= 0:
        return 0
    if rest_raw <= 2:
        return 1
    if rest_raw <= 4:
        return 2
    return 3


def _hb_voluntary_motion_level(mv_mean: float) -> int:
    """``hb.voluntary_motion`` support item: 0 (normal) .. 3 (no movement)."""
    if mv_mean >= 4.5:
        return 0
    if mv_mean >= 3.5:
        return 1
    if mv_mean >= 2.5:
        return 2
    return 3


def _derive_hb(
    records: Sequence[_ActionRecord], sunnybrook: _SunnybrookMapping
) -> _HbMapping:
    """Derive the HB candidate grade from the explicit P1 rule table.

    The rule table (first match wins) is documented in
    ``agent/skills/score_aggregation/SKILL.md`` section 2.3.  It is a
    project-operational rule table, not a validated HB algorithm.
    """
    expression_records = [
        record
        for record in records
        if record.action != "rest" and record.usable
    ]
    movements = [
        record.movement
        for record in expression_records
        if record.movement is not None
    ]
    n_expr = len(movements)
    mv_min = min(movements) if movements else None
    mv_mean = (sum(movements) / len(movements)) if movements else None
    closure_movements = [
        record.movement
        for record in expression_records
        if record.action in _CLOSURE_ACTIONS and record.movement is not None
    ]
    mv_eye = max(closure_movements) if closure_movements else None
    mv_brow = sunnybrook.vol_values.get("sb.vol_forehead")
    mv_smile = sunnybrook.vol_values.get("sb.vol_smile")
    mv_snarl = sunnybrook.vol_values.get("sb.vol_snarl")
    mv_pucker = sunnybrook.vol_values.get("sb.vol_lip_pucker")
    rest_values = [sunnybrook.rest_values.get(item_id) for item_id in SB_REST_ITEMS]
    rest_raw = (
        int(sum(rest_values)) if all(value is not None for value in rest_values) else None
    )
    synk_values = [
        record.synkinesis
        for record in expression_records
        if record.synkinesis is not None
    ]
    synk_max = max(synk_values) if synk_values else None

    grade: int | None = None
    rule = ""
    if n_expr < HB_MIN_EXPRESSION_ANALYSES:
        rule = (
            f"insufficient evidence: {n_expr} expression analysis(es) "
            f"available, {HB_MIN_EXPRESSION_ANALYSES} required"
        )
    elif rest_raw is None:
        rule = "insufficient evidence: resting analysis incomplete (rest_raw unavailable)"
    elif (
        n_expr >= 8
        and all(movement == 1 for movement in movements)
        and (synk_max is None or synk_max == 0)
        and rest_raw >= 3
    ):
        grade = 6
        rule = (
            f"rule 2 (VI): {n_expr} expressions all movement 1, no synkinesis, "
            f"rest_raw={rest_raw}>=3"
        )
    elif _le(mv_min, 2) and _le(mv_eye, 2) and _le(mv_smile, 2):
        grade = 5
        rule = (
            f"rule 3 (V): mv_min={mv_min}, mv_eye={mv_eye}, "
            f"mv_smile={mv_smile} all <=2"
        )
    elif (
        (_le(mv_eye, 3) and _le(mv_brow, 3))
        or _ge(synk_max, 3)
        or (rest_raw >= 3 and _le(mv_eye, 3))
    ):
        grade = 4
        rule = (
            f"rule 4 (IV): mv_eye={mv_eye}, mv_brow={mv_brow}, "
            f"synk_max={synk_max}, rest_raw={rest_raw}"
        )
    elif _ge(mv_eye, 3) and (
        _le(mv_brow, 3)
        or _le(mv_smile, 3)
        or _le(mv_snarl, 3)
        or _le(mv_pucker, 3)
        or rest_raw >= 1
    ):
        grade = 3
        rule = (
            f"rule 5 (III): mv_eye={mv_eye}>=3 with mv_brow={mv_brow}, "
            f"mv_smile={mv_smile}, mv_snarl={mv_snarl}, "
            f"mv_pucker={mv_pucker}, rest_raw={rest_raw}"
        )
    elif (
        movements
        and all(movement == 5 for movement in movements)
        and synk_max == 0
        and rest_raw == 0
    ):
        grade = 1
        rule = "rule 6 (I): all movement 5, synkinesis 0, rest_raw 0"
    elif (
        movements
        and all(movement >= 4 for movement in movements)
        and _le(synk_max, 1)
        and rest_raw == 0
    ):
        grade = 2
        rule = (
            "rule 7 (II): all movement >=4, synkinesis <=1, rest_raw 0"
        )
    else:
        rule = "no rule matched (inconsistent or insufficient findings); HB provisional"

    items: list[ItemScore] = []
    support: dict[str, float] = {}
    if grade is None:
        items.append(
            _missing_item(
                HB_GRADE_ITEM,
                f"missing: HB grade not derivable ({rule})",
            )
        )
    else:
        grade_confidence = _cap_confidence(
            _min_confidence(expression_records), "moderate"
        )
        items.append(
            ItemScore(
                item_id=HB_GRADE_ITEM,
                value=grade,
                confidence=grade_confidence,
                rationale=(
                    f"P1 project-operational HB rule table ({RULE_VERSION}): "
                    f"{rule}. Not a validated HB algorithm; clinician must confirm."
                ),
                evidence_ids=_unique_evidence(expression_records),
                missing=False,
            )
        )

    if rest_raw is not None:
        level = _hb_rest_symmetry_level(rest_raw)
        support["hb.rest_symmetry"] = level
        rest_evidence = (
            [sunnybrook.rest_record.evidence_id]
            if sunnybrook.rest_record is not None
            else []
        )
        items.append(
            ItemScore(
                item_id="hb.rest_symmetry",
                value=level,
                confidence=(
                    sunnybrook.rest_record.confidence
                    if sunnybrook.rest_record is not None
                    else "low"
                ),
                rationale=f"rest_raw={rest_raw} -> {level} (0 normal .. 3 severe)",
                evidence_ids=rest_evidence,
                missing=False,
            )
        )
    if mv_mean is not None:
        level = _hb_voluntary_motion_level(mv_mean)
        support["hb.voluntary_motion"] = level
        items.append(
            ItemScore(
                item_id="hb.voluntary_motion",
                value=level,
                confidence=_cap_confidence(
                    _min_confidence(expression_records), "moderate"
                ),
                rationale=(
                    f"mean movement over {n_expr} expression(s)="
                    f"{mv_mean:.2f} -> {level} (0 normal .. 3 no movement)"
                ),
                evidence_ids=_unique_evidence(expression_records),
                missing=False,
            )
        )
    if synk_max is not None:
        support["hb.synkinesis"] = synk_max
        items.append(
            ItemScore(
                item_id="hb.synkinesis",
                value=synk_max,
                confidence=_cap_confidence(
                    _min_confidence(expression_records), "moderate"
                ),
                rationale=(
                    f"maximum synkinesis_0_3 over analyses={synk_max} "
                    "(0 none .. 3 severe)"
                ),
                evidence_ids=_unique_evidence(expression_records),
                missing=False,
            )
        )

    return _HbMapping(
        items=items,
        grade=grade,
        rule=rule,
        rest_raw=rest_raw,
        mv_min=mv_min,
        mv_mean=mv_mean,
        mv_eye=mv_eye,
        synk_max=synk_max,
        support=support,
    )


# --------------------------------------------------------------------------- #
# consistency / isolated-abnormality rule
# --------------------------------------------------------------------------- #
@dataclass
class _ConsistencyFindings:
    isolated: bool
    abnormal_actions: list[str]
    rest_complete: bool
    rest_abnormal: bool
    synkinesis_abnormal: bool
    description: str


def _evaluate_consistency(
    records: Sequence[_ActionRecord], sunnybrook: _SunnybrookMapping
) -> _ConsistencyFindings:
    """Apply the isolated-abnormality rule (skill section 5).

    Explicit thresholds: action abnormal when ``movement_0_5 <= 4`` or
    ``asymmetry_0_1 >= 0.3``; resting abnormal when any rest item ``>= 1``;
    synkinesis abnormal when any ``synkinesis_0_3 >= 1``.  Distinct action
    labels are counted once regardless of how many attempts exist.
    """
    expression_records = [
        record for record in records if record.action != "rest" and record.usable
    ]
    rest_complete = all(
        sunnybrook.rest_values.get(item_id) is not None for item_id in SB_REST_ITEMS
    )
    rest_abnormal = any(
        value is not None and value >= ABNORMAL_REST_MIN
        for value in sunnybrook.rest_values.values()
    )
    rest_normal = rest_complete and not rest_abnormal

    abnormal_actions: list[str] = []
    for record in expression_records:
        if record.movement is not None and record.movement <= ABNORMAL_MOVEMENT_MAX:
            abnormal_actions.append(record.action)
            continue
        if (
            record.asymmetry is not None
            and record.asymmetry >= ABNORMAL_ASYMMETRY_MIN
        ):
            abnormal_actions.append(record.action)
    unique_abnormal = sorted(set(abnormal_actions))

    synkinesis_abnormal = any(
        record.synkinesis is not None
        and record.synkinesis >= ABNORMAL_SYNKINESIS_MIN
        for record in expression_records
    )

    isolated = (
        len(unique_abnormal) == 1 and rest_normal and not synkinesis_abnormal
    )

    if not expression_records:
        description = (
            "no usable expression analysis; consistency cannot be evaluated"
        )
    elif isolated:
        description = (
            "isolated abnormality: exactly one abnormal action "
            f"({unique_abnormal[0]}) with normal resting symmetry and no "
            "synkinesis; severity must not be upgraded from a single clip"
        )
    elif not unique_abnormal:
        if rest_normal and not synkinesis_abnormal:
            description = (
                "consistent normal finding: no abnormal action, resting "
                "symmetry normal, no synkinesis"
            )
        else:
            description = (
                "no abnormal expression action but rest_abnormal="
                f"{rest_abnormal}, rest_complete={rest_complete}, "
                f"synkinesis_abnormal={synkinesis_abnormal}"
            )
    else:
        description = (
            f"consistent finding: {len(unique_abnormal)} abnormal action(s) "
            f"({', '.join(unique_abnormal)}); rest_abnormal={rest_abnormal}, "
            f"rest_complete={rest_complete}, "
            f"synkinesis_abnormal={synkinesis_abnormal}"
        )

    return _ConsistencyFindings(
        isolated=isolated,
        abnormal_actions=unique_abnormal,
        rest_complete=rest_complete,
        rest_abnormal=rest_abnormal,
        synkinesis_abnormal=synkinesis_abnormal,
        description=description,
    )


# --------------------------------------------------------------------------- #
# cross-checks (flag, never auto-correct)
# --------------------------------------------------------------------------- #
def _score_item_value(score: ScaleScore, item_id: str) -> float | None:
    for item in score.items:
        if item.item_id == item_id and not item.missing:
            value = item.value
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                return float(value)
    return None


def _sunnybrook_synkinesis_sum(score: ScaleScore) -> float | None:
    values = [_score_item_value(score, item_id) for item_id in SB_SYNK_ITEMS]
    if any(value is None for value in values):
        return None
    return float(sum(value for value in values if value is not None))


def _cross_check_notes(
    scores: Mapping[str, ScaleScore],
    records: Sequence[_ActionRecord],
    notes: list[str],
) -> None:
    """Informational HB-vs-Sunnybrook/Sydney cross-checks (flag, never fix)."""
    hb = scores["HB"].total
    sb = scores["Sunnybrook"].total
    syd = scores["Sydney"].total
    syd_synk = scores["Sydney"].synkinesis_total
    sb_synk = _sunnybrook_synkinesis_sum(scores["Sunnybrook"])
    max_synk = max(
        (
            record.synkinesis
            for record in records
            if record.usable and record.synkinesis is not None
        ),
        default=None,
    )

    if hb is not None and sb is not None:
        if hb == 1 and sb < 90:
            notes.append(
                f"Cross-check: HB I with a Sunnybrook composite of {sb:g} (<90) "
                "is inconsistent; review the HB grade."
            )
        if hb == 2 and sb < 75:
            notes.append(
                f"Cross-check: HB II with a Sunnybrook composite of {sb:g} (<75) "
                "is inconsistent; review the HB grade."
            )
        if hb in (5, 6) and sb > 40:
            notes.append(
                f"Cross-check: HB {'V' if hb == 5 else 'VI'} with a Sunnybrook "
                f"composite of {sb:g} (>40) is inconsistent; review the HB grade."
            )
    if hb in (1, 2) and syd is not None and syd < 12:
        notes.append(
            f"Cross-check: HB {'I' if hb == 1 else 'II'} with a Sydney movement "
            f"total of {syd:g} (<12) is inconsistent; review the HB grade."
        )
    if hb == 6 and max_synk is not None and max_synk > 0:
        notes.append(
            "Cross-check: HB VI implies no synkinesis but a synkinesis "
            f"value of {max_synk:g} was observed."
        )
    if (
        syd_synk is not None
        and sb_synk is not None
        and syd_synk >= 2
        and sb_synk <= 2
    ):
        notes.append(
            f"Cross-check: Sydney synkinesis {syd_synk:g} (>=2) while the "
            f"Sunnybrook synkinesis sum is {sb_synk:g} (<=2); review both."
        )


# --------------------------------------------------------------------------- #
# completeness / confidence
# --------------------------------------------------------------------------- #
def _evaluable_items(scores: Mapping[str, ScaleScore]) -> dict[str, str]:
    """Per-scale ``evaluable/required`` strings for ``data_completeness``."""
    evaluable: dict[str, str] = {}
    for scale, required in _REQUIRED_ITEMS.items():
        score = scores[scale]
        by_id = {item.item_id: item for item in score.items}
        available = 0
        for item_id in required:
            item = by_id.get(item_id)
            if item is not None and not item.missing and item.value is not None:
                available += 1
        evaluable[scale] = f"{available}/{len(required)}"
    return evaluable


def _available_actions(records: Sequence[_ActionRecord]) -> int:
    return len(
        {
            record.action
            for record in records
            if record.action != "rest"
            and record.usable
            and record.movement is not None
        }
    )


def _attempt_notes(records: Sequence[_ActionRecord]) -> list[str]:
    """Note which attempt was used when an action has multiple analyses."""
    grouped = _group_by_action(records)
    notes: list[str] = []
    for action in sorted(grouped):
        attempts = [record for record in grouped[action] if record.usable]
        if len(attempts) <= 1:
            continue
        used = _best_attempt(attempts)
        clips = ", ".join(record.evidence_id for record in attempts)
        notes.append(
            f"{action}: {len(attempts)} attempts analysed ({clips}); used "
            f"{used.evidence_id if used is not None else 'none'} "
            "(best attested: highest confidence, then last attempt)."
        )
    return notes


def _provisional_note(scores: Mapping[str, ScaleScore]) -> str | None:
    missing: list[str] = []
    for score in scores.values():
        for item in score.items:
            if item.missing and item.item_id not in _DERIVED_ITEMS:
                missing.append(item.item_id)
    if not missing:
        return None
    return (
        f"Report is provisional: {len(missing)} required input item(s) missing "
        "-> affected totals are None (no interpolation): "
        + ", ".join(missing)
        + "."
    )


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def aggregate_analyses(
    analyses: Sequence[ExpressionAnalysis] | Sequence[Mapping[str, Any]] | None,
    video: str,
) -> AggregatedReport:
    """Aggregate per-expression analyses into the final three-scale report.

    Parameters
    ----------
    analyses:
        One :class:`~fp.agent.models.ExpressionAnalysis` per approved clip (or
        its ``to_dict()`` mapping).  All attempts are kept in the report for
        audit; the best attested attempt is used for scoring.
    video:
        Video id / path recorded on the report.

    Returns
    -------
    AggregatedReport
        ``scores`` holds the three :class:`~fp.core.models.ScaleScore` objects
        (totals already computed by :func:`fp.scales.build_scale_scores`);
        ``consistency`` holds the schema-5 keys; ``confidence`` is capped at
        ``moderate`` for the P1 mappings and by the isolated-abnormality rule.

    Raises
    ------
    TypeError
        If *analyses* is not a sequence of analyses / mappings.
    ValueError
        For an unknown action label or analysis status (fail loudly instead of
        silently coercing it).
    """
    issues: list[str] = []
    notes: list[str] = []

    records = _parse_analyses(analyses, issues)

    # Contract drift / coercion / "ok but missing movement" issues are recorded
    # in the notes as a short audit line (full strings live in issues).
    failed_clips = [
        record.evidence_id for record in records if record.status == "failed"
    ]

    sunnybrook = _map_sunnybrook(records, notes)
    sydney = _map_sydney(records, notes)
    hb = _derive_hb(records, sunnybrook)
    findings = _evaluate_consistency(records, sunnybrook)

    items_by_scale: dict[str, list[ItemScore]] = {
        "HB": hb.items,
        "Sunnybrook": sunnybrook.items,
        "Sydney": sydney.items,
    }
    score_list = build_scale_scores(items_by_scale)
    scores: dict[str, ScaleScore] = {score.scale: score for score in score_list}

    hb_note = (
        f"HB grade derived by the P1 project-operational rule table "
        f"({RULE_VERSION}); {hb.rule}. Not a validated HB algorithm; "
        "clinician must confirm."
    )
    if findings.isolated and hb.grade is not None and hb.grade >= 4:
        # Defensive: the table can only reach IV+ from multiple abnormal
        # regions / rest / synkinesis in practice, but never publish a severe
        # grade that rests on one clip.
        hb_note += (
            " The grade depends on a single abnormal action and must be "
            "treated as provisional."
        )
    sunnybrook_note = (
        "Sunnybrook items mapped from expression analyses; the composite "
        "(VM - resting symmetry - synkinesis) is computed by fp.scales only."
    )
    sydney_note = (
        f"Sydney movement total 0-15 (five branches) uses the "
        f"project-operational 1-5 -> 0-3 crosswalk ({CROSSWALK_VERSION}) and "
        "is therefore capped at moderate confidence; synkinesis is a separate "
        "0-3 score and is never added to the movement total (no 0-18 total)."
    )
    scores["HB"] = replace(scores["HB"], notes=_join([scores["HB"].notes, hb_note]))
    scores["Sunnybrook"] = replace(
        scores["Sunnybrook"], notes=_join([scores["Sunnybrook"].notes, sunnybrook_note])
    )
    scores["Sydney"] = replace(
        scores["Sydney"], notes=_join([scores["Sydney"].notes, sydney_note])
    )

    validation_issues = validate_scores(list(scores.values()))
    all_issues = list(dict.fromkeys([*issues, *validation_issues]))

    # Report-level notes: versions, mapping, attempt selection, findings.
    notes.insert(0, f"rule_version={RULE_VERSION}; crosswalk_version={CROSSWALK_VERSION}.")
    notes.insert(1, _MAPPING_WARNING)
    notes.insert(
        2,
        "All scale totals are computed by fp.scales; model-provided totals are "
        "not used.",
    )
    notes.extend(_attempt_notes(records))
    if failed_clips:
        notes.append(
            "Failed analyses are missing evidence, not normal scores: "
            + ", ".join(failed_clips)
            + "."
        )
    notes.append(
        "HB grade: "
        + ("not derivable (provisional)" if hb.grade is None else str(hb.grade))
        + f" ({hb.rule})."
    )
    notes.append(
        "HB supporting findings: "
        + ", ".join(
            f"{item_id}={value:g}" for item_id, value in hb.support.items()
        )
        + f" (rest_raw={hb.rest_raw}, mv_min={hb.mv_min}, mv_eye={hb.mv_eye}, "
        f"synk_max={hb.synk_max})."
    )
    notes.append("Consistency check: " + findings.description + ".")
    if findings.isolated:
        notes.append(ISOLATED_NOTE)

    _cross_check_notes(scores, records, notes)

    provisional = _provisional_note(scores)
    if provisional:
        notes.append(provisional)
    notes.append("Research decision support, not a diagnosis.")

    available_actions = _available_actions(records)
    completeness = {
        "available_actions": available_actions,
        "required_actions": _REQUIRED_ACTIONS,
        "fraction": (
            round(available_actions / _REQUIRED_ACTIONS, 4)
            if _REQUIRED_ACTIONS
            else 0.0
        ),
        "evaluable_items": _evaluable_items(scores),
    }

    confidence = _cap_confidence(_min_confidence(records), "moderate")
    if findings.isolated:
        confidence = _cap_confidence(confidence, "moderate")

    return AggregatedReport(
        video=video,
        scores=scores,
        analyses=[record.analysis for record in records],
        consistency={
            "isolated_abnormality": findings.isolated,
            "needs_review": bool(all_issues),
            "issues": all_issues,
            "overrides": [],
            "data_completeness": completeness,
        },
        confidence=confidence,
        notes=notes,
        created_at=_now(),
    )
