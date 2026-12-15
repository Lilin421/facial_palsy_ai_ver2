"""VLM output contract: item registry, JSON parsing and schema validation.

Contract summary (FR-09/10/11, docs/04_task_breakdown.md section 3.1)
---------------------------------------------------------------------
Every ``VLMClient.score(scale, case_context)`` call returns a JSON object::

    {
      "scale": "HB" | "Sunnybrook" | "Sydney",
      "items": [
        {
          "item_id": "hb.grade",
          "value": 3,                      # number, or null when missing
          "confidence": "high|moderate|low",
          "rationale": "short clinical justification",
          "evidence_times": [[12.0, 14.0]],  # [start_sec, end_sec] pairs
          "missing": false
        },
        ...
      ],
      "notes": "free-text caveats"
    }

Sydney additionally carries a top-level ``"synkinesis"`` number (0-3) that is
the synkinesis sub-score **kept separate** from the 0-15 regional movement sum
(B1 in ``docs/03_requirements_v0.3.md``); it must never be added to movement.

Design rules enforced here
--------------------------
1. ``item_id`` values are exactly the unified ids from docs/04 section 3.1.
2. Every *observational* item of the requested scale must appear exactly once.
3. Scored items (``missing == false``) need a numeric ``value`` inside the
   per-item range/step, a valid ``confidence``, a non-empty ``rationale`` and
   at least one ``evidence_times`` interval (FR-08 evidence traceability).
4. Missing items carry ``value: null`` and ``evidence_times: []`` -- no silent
   interpolation (FR-12).
5. Derived totals (``sb.composite``, ``syd.movement_total``) are **not** part
   of the VLM payload: D4/FR-11 keep all arithmetic in the deterministic rule
   engine (T6). Sending them is a schema error.
6. Sydney synkinesis (0-3) is separate from the five 0-3 regional items; the
   payload never contains a mixed 0-18 value.

The deterministic rule engine (T6) consumes these dicts and computes totals;
:func:`to_scale_score` is a convenience adapter to :class:`fp.core.models.ScaleScore`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from fp.core.labels import CONFIDENCE_SET, SCALE_SET
from fp.core.models import ItemScore, ScaleScore

from .errors import VLMResponseError, VLMSchemaError

__all__ = [
    "ITEM_IDS",
    "VLM_ITEM_IDS",
    "DERIVED_ITEM_IDS",
    "ITEM_SPECS",
    "ItemSpec",
    "canonical_scale",
    "vlm_item_ids",
    "is_known_item_id",
    "is_vlm_item_id",
    "get_item_spec",
    "parse_vlm_json",
    "normalize_vlm_output",
    "validate_vlm_output",
    "to_scale_score",
]

# --------------------------------------------------------------------------- #
# item registry (docs/04_task_breakdown.md section 3.1 -- do not rename)
# --------------------------------------------------------------------------- #
#: Full unified item-id list for every scale, exactly as in docs/04 section 3.1.
ITEM_IDS: dict[str, list[str]] = {
    "HB": ["hb.grade", "hb.rest_symmetry", "hb.voluntary_motion", "hb.synkinesis"],
    "Sunnybrook": [
        "sb.rest_eye",
        "sb.rest_cheek",
        "sb.rest_mouth",
        "sb.vol_forehead",
        "sb.vol_eye_closure",
        "sb.vol_smile",
        "sb.vol_snarl",
        "sb.vol_lip_pucker",
        "sb.synk_forehead",
        "sb.synk_eye_closure",
        "sb.synk_smile",
        "sb.synk_snarl",
        "sb.synk_lip_pucker",
        "sb.composite",
    ],
    "Sydney": [
        "syd.temporal",
        "syd.zygomatic",
        "syd.buccal",
        "syd.marginal_mandibular",
        "syd.cervical",
        "syd.synkinesis",
        "syd.movement_total",
    ],
}

#: Totals computed by the deterministic rule engine (T6), never by the VLM.
DERIVED_ITEM_IDS: frozenset[str] = frozenset({"sb.composite", "syd.movement_total"})

#: Items the VLM must emit (everything except the derived totals).
VLM_ITEM_IDS: dict[str, list[str]] = {
    scale: [item_id for item_id in ids if item_id not in DERIVED_ITEM_IDS]
    for scale, ids in ITEM_IDS.items()
}


@dataclass(frozen=True)
class ItemSpec:
    """Range / step / meaning of one unified item id."""

    item_id: str
    scale: str
    min_value: float
    max_value: float
    step: float
    description: str

    @property
    def derived(self) -> bool:
        """True when the item is a computed total (rule engine only)."""
        return self.item_id in DERIVED_ITEM_IDS


def _spec(
    item_id: str,
    scale: str,
    min_value: float,
    max_value: float,
    step: float,
    description: str,
) -> ItemSpec:
    return ItemSpec(
        item_id=item_id,
        scale=scale,
        min_value=min_value,
        max_value=max_value,
        step=step,
        description=description,
    )


_SPECS: list[ItemSpec] = [
    # --- House-Brackmann --------------------------------------------------- #
    _spec("hb.grade", "HB", 1, 6, 1, "Overall HB grade (1 = normal, 6 = total paralysis)."),
    _spec(
        "hb.rest_symmetry",
        "HB",
        0,
        3,
        0.5,
        "Severity of resting asymmetry (0 = normal, 3 = severe).",
    ),
    _spec(
        "hb.voluntary_motion",
        "HB",
        0,
        3,
        0.5,
        "Impairment of voluntary movement (0 = normal, 3 = no movement).",
    ),
    _spec(
        "hb.synkinesis",
        "HB",
        0,
        3,
        0.5,
        "Synkinesis / mass movement severity (0 = none, 3 = severe).",
    ),
    # --- Sunnybrook resting symmetry (raw 0-1 / 0-2 / 0-1) ----------------- #
    _spec("sb.rest_eye", "Sunnybrook", 0, 1, 1, "Resting eye symmetry (0 normal, 1 abnormal)."),
    _spec(
        "sb.rest_cheek",
        "Sunnybrook",
        0,
        2,
        1,
        "Resting cheek / nasolabial fold (0 normal, 1 less or more pronounced, 2 absent).",
    ),
    _spec("sb.rest_mouth", "Sunnybrook", 0, 1, 1, "Resting mouth symmetry (0 normal, 1 abnormal)."),
    # --- Sunnybrook voluntary movement (1-5 each) -------------------------- #
    _spec(
        "sb.vol_forehead",
        "Sunnybrook",
        1,
        5,
        1,
        "Forehead wrinkle / raise eyebrows excursion (1 none/gross asymmetry - 5 normal).",
    ),
    _spec(
        "sb.vol_eye_closure",
        "Sunnybrook",
        1,
        5,
        1,
        "Gentle eye closure excursion (1 none - 5 complete).",
    ),
    _spec("sb.vol_smile", "Sunnybrook", 1, 5, 1, "Open-mouth smile excursion (1 none - 5 normal)."),
    _spec("sb.vol_snarl", "Sunnybrook", 1, 5, 1, "Snarl / upper-lip raise excursion (1 none - 5 normal)."),
    _spec("sb.vol_lip_pucker", "Sunnybrook", 1, 5, 1, "Lip pucker excursion (1 none - 5 normal)."),
    # --- Sunnybrook synkinesis (0-3 each) ---------------------------------- #
    _spec("sb.synk_forehead", "Sunnybrook", 0, 3, 1, "Synkinesis with forehead movement (0 none - 3 severe)."),
    _spec(
        "sb.synk_eye_closure",
        "Sunnybrook",
        0,
        3,
        1,
        "Synkinesis with eye closure (0 none - 3 severe).",
    ),
    _spec("sb.synk_smile", "Sunnybrook", 0, 3, 1, "Synkinesis with smile (0 none - 3 severe)."),
    _spec("sb.synk_snarl", "Sunnybrook", 0, 3, 1, "Synkinesis with snarl (0 none - 3 severe)."),
    _spec(
        "sb.synk_lip_pucker",
        "Sunnybrook",
        0,
        3,
        1,
        "Synkinesis with lip pucker (0 none - 3 severe).",
    ),
    _spec(
        "sb.composite",
        "Sunnybrook",
        0,
        100,
        1,
        "DERIVED Sunnybrook composite (VM - RS - synkinesis); rule engine only.",
    ),
    # --- Sydney regional movement (0-3 each, original integer scheme) ------ #
    _spec("syd.temporal", "Sydney", 0, 3, 1, "Temporal branch: brow raise (0 none - 3 normal)."),
    _spec("syd.zygomatic", "Sydney", 0, 3, 1, "Zygomatic branch: eye closure (0 none - 3 normal)."),
    _spec("syd.buccal", "Sydney", 0, 3, 1, "Buccal branch: smile / midface (0 none - 3 normal)."),
    _spec(
        "syd.marginal_mandibular",
        "Sydney",
        0,
        3,
        1,
        "Marginal mandibular branch: lower lip (0 none - 3 normal).",
    ),
    _spec("syd.cervical", "Sydney", 0, 3, 1, "Cervical branch: platysma (0 none - 3 normal)."),
    _spec(
        "syd.synkinesis",
        "Sydney",
        0,
        3,
        1,
        "Sydney synkinesis, reported separately (0 none - 3 severe); never added to movement.",
    ),
    _spec(
        "syd.movement_total",
        "Sydney",
        0,
        15,
        1,
        "DERIVED regional movement total 0-15; rule engine only.",
    ),
]

#: item_id -> spec lookup.
ITEM_SPECS: dict[str, ItemSpec] = {spec.item_id: spec for spec in _SPECS}

#: lower-case / aliases accepted by :func:`canonical_scale`.
_SCALE_ALIASES: dict[str, str] = {
    "hb": "HB",
    "house-brackmann": "HB",
    "house brackmann": "HB",
    "house-brackmann grade": "HB",
    "sunnybrook": "Sunnybrook",
    "sunnybrook facial grading system": "Sunnybrook",
    "sydney": "Sydney",
    "sydney facial grading system": "Sydney",
}


def canonical_scale(scale: Any) -> str:
    """Return ``HB`` / ``Sunnybrook`` / ``Sydney``; raise on anything else."""
    if isinstance(scale, str):
        stripped = scale.strip()
        for candidate in SCALE_SET:
            if stripped == candidate:
                return candidate
        alias = _SCALE_ALIASES.get(stripped.lower())
        if alias is not None:
            return alias
    raise VLMSchemaError(
        f"unsupported scale {scale!r}; expected one of {sorted(SCALE_SET)}"
    )


def vlm_item_ids(scale: str) -> list[str]:
    """Observational item ids the VLM must emit for *scale*."""
    return list(VLM_ITEM_IDS[canonical_scale(scale)])


def is_known_item_id(item_id: Any) -> bool:
    """True for any unified item id (including derived totals)."""
    return isinstance(item_id, str) and item_id in ITEM_SPECS


def is_vlm_item_id(scale: str, item_id: Any) -> bool:
    """True only for item ids the VLM itself may emit for *scale*."""
    return isinstance(item_id, str) and item_id in VLM_ITEM_IDS[canonical_scale(scale)]


def get_item_spec(item_id: str) -> ItemSpec:
    """Return the :class:`ItemSpec` for *item_id* or raise ``VLMSchemaError``."""
    spec = ITEM_SPECS.get(item_id) if isinstance(item_id, str) else None
    if spec is None:
        raise VLMSchemaError(f"unknown item_id {item_id!r}")
    return spec


# --------------------------------------------------------------------------- #
# JSON extraction from a chat-completion message
# --------------------------------------------------------------------------- #
_FENCED_JSON = re.compile(r"```(?:[ \t]*json)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _balanced_json_objects(text: str) -> list[str]:
    """Return every balanced ``{...}`` substring, outermost first.

    Braces inside JSON strings are ignored. Trying every brace position makes
    the parser tolerant of prose that itself contains braces (e.g. a template
    placeholder printed before the real answer).
    """
    candidates: list[str] = []
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : index + 1])
                    break
    return candidates


def parse_vlm_json(text: str) -> dict[str, Any]:
    """Parse a chat-completion message into a JSON ``dict``.

    Handles Markdown fences, leading/trailing prose, and prose braces that are
    not part of the answer. Raises :class:`VLMResponseError` (retryable) for
    malformed JSON or when no JSON object can be recovered.
    """
    if not isinstance(text, str):
        raise VLMResponseError(
            f"model message content must be a string, got {type(text).__name__}"
        )
    candidate_text = text.strip()
    fenced = _FENCED_JSON.search(candidate_text)
    if fenced:
        candidate_text = fenced.group(1).strip()

    candidates = _balanced_json_objects(candidate_text)
    if not candidates:
        snippet = candidate_text[:200].replace("\n", " ")
        raise VLMResponseError(
            "model response contains no balanced JSON object "
            f"(first 200 chars: {snippet!r})"
        )

    first_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            if first_error is None:
                first_error = exc
            continue
        if isinstance(parsed, dict):
            return parsed
        raise VLMResponseError(
            f"model response JSON must be an object, got {type(parsed).__name__}"
        )
    assert first_error is not None  # every candidate failed to parse
    snippet = candidates[0][:300].replace("\n", " ")
    raise VLMResponseError(
        f"model response is not valid JSON ({first_error.msg} at char "
        f"{first_error.pos}): {snippet!r}"
    ) from first_error


# --------------------------------------------------------------------------- #
# item-level normalization / validation helpers
# --------------------------------------------------------------------------- #
def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_multiple_of(value: float, step: float) -> bool:
    if step <= 0:
        return True
    quotient = value / step
    return abs(quotient - round(quotient)) <= 1e-6


def _normalise_evidence_times(raw: Any, *, item_id: str) -> list[list[float]]:
    """Coerce ``evidence_times`` into a list of ``[start_sec, end_sec]`` pairs."""
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise VLMSchemaError(
            f"item {item_id!r}: evidence_times must be a list of numbers or "
            f"[start, end] pairs, got {type(raw).__name__}"
        )
    pairs: list[list[float]] = []
    for entry in raw:
        if _is_number(entry):
            start = end = float(entry)
        elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
            if len(entry) != 2 or not all(_is_number(part) for part in entry):
                raise VLMSchemaError(
                    f"item {item_id!r}: each evidence interval must be a "
                    f"[start_sec, end_sec] pair of numbers, got {entry!r}"
                )
            start, end = float(entry[0]), float(entry[1])
        else:
            raise VLMSchemaError(
                f"item {item_id!r}: unsupported evidence_times entry {entry!r}; "
                "use a number or a [start_sec, end_sec] pair"
            )
        if start < 0 or end < 0:
            raise VLMSchemaError(
                f"item {item_id!r}: evidence times must be non-negative, got "
                f"[{start}, {end}]"
            )
        if end < start:
            raise VLMSchemaError(
                f"item {item_id!r}: evidence interval end < start: [{start}, {end}]"
            )
        pairs.append([start, end])
    return pairs


def _validate_item(item: Mapping[str, Any], scale: str, index: int) -> None:
    """Validate one item object in-place (raises ``VLMSchemaError``)."""
    item_id = item.get("item_id")
    if not isinstance(item_id, str) or not item_id:
        raise VLMSchemaError(f"items[{index}]: missing or non-string item_id")
    if item_id in DERIVED_ITEM_IDS:
        raise VLMSchemaError(
            f"items[{index}]: {item_id!r} is a derived total and must not be "
            "returned by the VLM; the deterministic rule engine computes it (FR-11)"
        )
    if item_id not in VLM_ITEM_IDS[scale]:
        known = is_known_item_id(item_id)
        raise VLMSchemaError(
            f"items[{index}]: item_id {item_id!r} is not a valid {scale} item; "
            f"expected one of {VLM_ITEM_IDS[scale]}"
            + (f" (it belongs to another/cross-scale item list)" if known else "")
        )
    spec = ITEM_SPECS[item_id]

    missing = item.get("missing", False)
    if not isinstance(missing, bool):
        raise VLMSchemaError(f"{item_id}: 'missing' must be a boolean, got {missing!r}")

    confidence = item.get("confidence")
    if confidence not in CONFIDENCE_SET:
        raise VLMSchemaError(
            f"{item_id}: confidence must be one of {sorted(CONFIDENCE_SET)}, "
            f"got {confidence!r}"
        )

    rationale = item.get("rationale", "")
    if not isinstance(rationale, str):
        raise VLMSchemaError(f"{item_id}: rationale must be a string")

    evidence_times = _normalise_evidence_times(
        item.get("evidence_times", []), item_id=item_id
    )
    value = item.get("value")

    if missing:
        if value is not None:
            raise VLMSchemaError(
                f"{item_id}: missing items must have value=null, got {value!r}"
            )
        if evidence_times:
            raise VLMSchemaError(
                f"{item_id}: missing items must have evidence_times=[], got "
                f"{evidence_times!r}"
            )
        return

    if value is None:
        raise VLMSchemaError(
            f"{item_id}: scored item has value=null; set missing=true when the "
            "item cannot be assessed (no silent interpolation)"
        )
    if not _is_number(value):
        raise VLMSchemaError(f"{item_id}: value must be a number, got {value!r}")
    numeric = float(value)
    if numeric < spec.min_value or numeric > spec.max_value:
        raise VLMSchemaError(
            f"{item_id}: value {numeric} outside allowed range "
            f"[{spec.min_value}, {spec.max_value}]"
        )
    if not _is_multiple_of(numeric, spec.step):
        raise VLMSchemaError(
            f"{item_id}: value {numeric} must be a multiple of {spec.step}"
        )
    if not evidence_times:
        raise VLMSchemaError(
            f"{item_id}: scored item needs at least one evidence_times interval "
            "(FR-08 evidence traceability)"
        )
    if not rationale.strip():
        raise VLMSchemaError(f"{item_id}: scored item needs a non-empty rationale")


def _validate_sydney_summary(payload: Mapping[str, Any], items_by_id: dict[str, Mapping[str, Any]]) -> None:
    """Sydney-specific checks: synkinesis is separate and never mixed."""
    if "synkinesis" not in payload:
        raise VLMSchemaError(
            "Sydney output must include a top-level 'synkinesis' field (0-3), "
            "reported separately from the 0-15 regional movement score"
        )
    summary = payload["synkinesis"]
    synk_item = items_by_id.get("syd.synkinesis")
    item_missing = bool(synk_item.get("missing", False)) if synk_item else True
    item_value = synk_item.get("value") if synk_item else None

    if summary is None:
        if not item_missing:
            raise VLMSchemaError(
                "Sydney top-level synkinesis is null but syd.synkinesis has a "
                f"value ({item_value!r})"
            )
        return
    if not _is_number(summary) or float(summary) < 0 or float(summary) > 3:
        raise VLMSchemaError(
            f"Sydney synkinesis must be a number in [0, 3], got {summary!r}"
        )
    if not _is_multiple_of(float(summary), 1):
        raise VLMSchemaError(
            f"Sydney synkinesis must use integer 0/1/2/3 steps, got {summary!r}"
        )
    if synk_item is not None and not item_missing:
        if float(summary) != float(item_value):
            raise VLMSchemaError(
                "Sydney top-level synkinesis "
                f"({summary!r}) disagrees with item syd.synkinesis ({item_value!r})"
            )
    if "syd.movement_total" in items_by_id:
        raise VLMSchemaError(
            "Sydney output must not contain syd.movement_total: the 0-15 movement "
            "sum is derived by the rule engine, and must stay separate from "
            "synkinesis (never a 0-18 mixed total)"
        )


# --------------------------------------------------------------------------- #
# public normalize / validate
# --------------------------------------------------------------------------- #
def validate_vlm_output(
    payload: Any,
    scale: str | None = None,
    *,
    require_all_items: bool = True,
) -> Mapping[str, Any]:
    """Validate one VLM output payload against the contract.

    Parameters
    ----------
    payload:
        Parsed JSON dict returned by a VLM (or the mock).
    scale:
        Expected scale. When given it must match ``payload["scale"]``.
    require_all_items:
        When True (default) every observational item of the scale must be
        present exactly once; otherwise only the present items are checked.

    Returns
    -------
    The unchanged payload (for convenient chaining).

    Raises
    ------
    :class:`VLMSchemaError` with a precise message naming the offending item.
    """
    if not isinstance(payload, Mapping):
        raise VLMSchemaError(
            f"VLM output must be a JSON object, got {type(payload).__name__}"
        )
    payload_scale = canonical_scale(payload.get("scale"))
    if scale is not None:
        expected_scale = canonical_scale(scale)
        if payload_scale != expected_scale:
            raise VLMSchemaError(
                f"payload scale {payload_scale!r} does not match requested "
                f"scale {expected_scale!r}"
            )

    items = payload.get("items")
    if not isinstance(items, list):
        raise VLMSchemaError("'items' must be a list of item objects")
    if not items:
        raise VLMSchemaError("'items' must not be empty")

    seen: dict[str, Mapping[str, Any]] = {}
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise VLMSchemaError(f"items[{index}] must be an object, got {type(item).__name__}")
        _validate_item(item, payload_scale, index)
        item_id = item["item_id"]
        if item_id in seen:
            raise VLMSchemaError(f"duplicate item_id {item_id!r} in items")
        seen[item_id] = item

    if require_all_items:
        absent = [item_id for item_id in VLM_ITEM_IDS[payload_scale] if item_id not in seen]
        if absent:
            raise VLMSchemaError(
                f"{payload_scale} output is incomplete; missing item_id(s): {absent}. "
                "Missing/unobservable items must be emitted with missing=true, "
                "value=null and evidence_times=[]"
            )

    notes = payload.get("notes", "")
    if not isinstance(notes, str):
        raise VLMSchemaError("'notes' must be a string")

    if payload_scale == "Sydney":
        _validate_sydney_summary(payload, seen)
    return payload


def normalize_vlm_output(payload: Any, scale: str | None = None) -> dict[str, Any]:
    """Return a complete, contract-shaped copy of *payload*.

    The normalizer is deliberately forgiving where a model can recover:

    - absent items are emitted as ``missing=true`` with a note instead of
      failing the whole response (FR-12: missing data only affects that item);
    - derived-total or cross-scale item ids are dropped and noted;
    - ``missing=true`` forces ``value=null`` / ``evidence_times=[]``;
    - ``value=null`` implies ``missing=true``;
    - Sydney's top-level ``synkinesis`` falls back to ``syd.synkinesis``.

    The result is then checked by :func:`validate_vlm_output`, which is strict
    about ranges / evidence / rationale for scored items.
    """
    if not isinstance(payload, Mapping):
        raise VLMSchemaError(
            f"VLM output must be a JSON object, got {type(payload).__name__}"
        )
    payload_scale = canonical_scale(scale if scale is not None else payload.get("scale"))
    if scale is not None and payload.get("scale") is not None:
        if canonical_scale(payload["scale"]) != payload_scale:
            raise VLMSchemaError(
                f"payload scale {payload.get('scale')!r} does not match requested "
                f"scale {payload_scale!r}"
            )

    expected = VLM_ITEM_IDS[payload_scale]
    provided: dict[str, Mapping[str, Any]] = {}
    dropped: list[str] = []
    raw_items = payload.get("items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        raise VLMSchemaError("'items' must be a list of item objects")
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise VLMSchemaError(
                f"items entries must be objects, got {type(raw).__name__}: {raw!r}"
            )
        item_id = raw.get("item_id")
        if not isinstance(item_id, str):
            dropped.append(repr(item_id))
            continue
        if item_id in DERIVED_ITEM_IDS or item_id not in expected:
            dropped.append(item_id)
            continue
        provided[item_id] = raw

    normalized_items: list[dict[str, Any]] = []
    filled: list[str] = []
    for item_id in expected:
        raw = provided.get(item_id)
        if raw is None:
            filled.append(item_id)
            normalized_items.append(
                {
                    "item_id": item_id,
                    "value": None,
                    "confidence": "low",
                    "rationale": "item not returned by the model; flagged missing",
                    "evidence_times": [],
                    "missing": True,
                }
            )
            continue

        confidence = raw.get("confidence")
        if confidence not in CONFIDENCE_SET:
            confidence = "low"
        rationale = raw.get("rationale")
        if not isinstance(rationale, str):
            rationale = ""
        evidence = raw.get("evidence_times")
        try:
            evidence_times = _normalise_evidence_times(evidence, item_id=item_id)
        except VLMSchemaError:
            evidence_times = []
        value = raw.get("value")
        missing = bool(raw.get("missing", value is None))
        if value is None:
            missing = True
        if missing:
            value = None
            evidence_times = []
        normalized_items.append(
            {
                "item_id": item_id,
                "value": value,
                "confidence": confidence,
                "rationale": rationale,
                "evidence_times": evidence_times,
                "missing": missing,
            }
        )

    notes = payload.get("notes")
    note_parts = [notes] if isinstance(notes, str) and notes.strip() else []
    if filled:
        note_parts.append(f"normalizer: absent item(s) marked missing: {filled}")
    if dropped:
        note_parts.append(f"normalizer: dropped non-VLM item id(s): {dropped}")

    normalized: dict[str, Any] = {
        "scale": payload_scale,
        "items": normalized_items,
        "notes": "; ".join(note_parts),
    }

    if payload_scale == "Sydney":
        item = next(
            (entry for entry in normalized_items if entry["item_id"] == "syd.synkinesis"),
            None,
        )
        synk: float | None = None
        if item is not None and not item["missing"] and _is_number(item["value"]):
            synk = item["value"]
        elif _is_number(payload.get("synkinesis")):
            candidate = float(payload["synkinesis"])
            if 0 <= candidate <= 3 and _is_multiple_of(candidate, 1):
                synk = payload["synkinesis"]
        normalized["synkinesis"] = synk
    return normalized


# --------------------------------------------------------------------------- #
# convenience adapter to the shared data contract
# --------------------------------------------------------------------------- #
def _scale_confidence(items: list[ItemScore]) -> str:
    """Conservative scale-level confidence derived from item confidences.

    Provisional heuristic only -- T6 / the rule engine remains authoritative.
    """
    if not items:
        return "low"
    if any(item.missing for item in items):
        return "low"
    if all(item.confidence == "high" for item in items):
        return "high"
    return "moderate"


def to_scale_score(payload: Mapping[str, Any], *, validate: bool = True) -> ScaleScore:
    """Convert a VLM output payload into :class:`fp.core.models.ScaleScore`.

    ``total`` is filled only for HB (``hb.grade`` is a clinical judgement, not
    arithmetic). Sunnybrook ``sb.composite`` and Sydney ``syd.movement_total``
    are left as ``None`` so the deterministic rule engine (T6) fills them; the
    Sydney ``synkinesis_total`` is carried separately (0-3).
    """
    if validate:
        validate_vlm_output(payload)
    scale = canonical_scale(payload.get("scale"))
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise VLMSchemaError("'items' must be a list of item objects")
    by_id = {
        item["item_id"]: item
        for item in raw_items
        if isinstance(item, Mapping) and isinstance(item.get("item_id"), str)
    }

    items: list[ItemScore] = []
    for item_id in VLM_ITEM_IDS[scale]:
        raw = by_id.get(item_id, {})
        confidence = raw.get("confidence", "moderate")
        items.append(
            ItemScore(
                item_id=item_id,
                value=raw.get("value"),
                confidence=confidence if confidence in CONFIDENCE_SET else "low",
                rationale=str(raw.get("rationale", "")),
                evidence_ids=list(raw.get("evidence_ids") or []),
                missing=bool(raw.get("missing", raw.get("value") is None)),
            )
        )

    total: float | None = None
    if scale == "HB":
        grade = next(item for item in items if item.item_id == "hb.grade")
        total = None if grade.missing else grade.value

    synkinesis_total: float | None = None
    if scale == "Sydney":
        raw_synk = payload.get("synkinesis")
        synkinesis_total = float(raw_synk) if _is_number(raw_synk) else None

    return ScaleScore(
        scale=scale,
        total=total,
        items=items,
        confidence=_scale_confidence(items),
        notes=str(payload.get("notes", "")),
        synkinesis_total=synkinesis_total,
    )
