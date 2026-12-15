"""Per-expression analysis: one approved clip -> one ``ExpressionAnalysis``.

This is the ``analyze`` stage of the staged facial-palsy agent (T14).  The review
gate has already approved the candidate list; for every approved candidate a
single analyzer call turns the clip (keyframes + action skill + reference +
synthetic examples) into one structured :class:`ExpressionAnalysis`.

Public API
----------
``ExpressionAnalyzer``
    Minimal protocol implemented by every analyzer (mock or VLM).
``MockAnalyzer``
    Deterministic, network-free fixture used by tests and the offline mock run.
``OpenAICompatAnalyzer``
    Posts to a self-hosted OpenAI-compatible vLLM endpoint
    (``{base_url}/chat/completions``, Qwen4) with a strict JSON contract and one
    examples/reference retry when output is invalid or confidence is low.
``analyze_candidates``
    Runs the analyzers concurrently with ``ThreadPoolExecutor`` and returns one
    analysis per approved/edited candidate, in input order, never aborting the
    batch on one failed clip.

Design rules enforced here
--------------------------
* Only ``review_status`` in ``approved`` or ``edited`` candidates are analysed;
  ``pending`` and ``rejected`` candidates are refused (the human gate is hard).
* Strict JSON parsing and validation: structural mistakes / out-of-range scores
  are errors, not silently coerced values.
* No arithmetic: this stage never emits scale totals, composites or HB grades.
* Fail soft per clip: a failed clip becomes ``status="failed"`` with a note and
  empty ``regional_scores``; the other clips keep going.  Since the shared
  ``ExpressionAnalysis`` dataclass has no ``notes`` field, per-clip notes are
  carried in ``uncertainties`` (and the error text in ``raw``).
* All user-facing text, comments and docstrings are English.
"""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import re
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from fp.core.labels import LABELS, is_valid_label

from .config import AgentConfig
from .models import ActionCandidate, ExpressionAnalysis

__all__ = [
    "ANALYSIS_PROMPT_VERSION",
    "ANALYZABLE_REVIEW_STATUSES",
    "REQUIRED_EXPRESSION_KEYS",
    "REQUIRED_REST_KEYS",
    "SUPPORTED_ACTIONS",
    "AnalysisError",
    "AnalysisInputError",
    "AnalysisParseError",
    "AnalysisRequestError",
    "AnalysisValidationError",
    "ExpressionAnalyzer",
    "MockAnalyzer",
    "OpenAICompatAnalyzer",
    "analyze_candidates",
    "create_analyzer",
    "failed_analysis",
    "load_action_skill",
    "load_examples",
    "load_reference_excerpt",
    "normalize_analysis",
    "parse_analysis_json",
    "validate_evidence_frames",
    "validate_regional_scores",
]

#: Bump when the analysis message wording / contract changes (recorded per run).
ANALYSIS_PROMPT_VERSION = "v3"

#: Review states that may be analysed.  The human gate already converted
#: ``pending`` -> ``approved`` on approval; ``edited`` keeps the clinician's
#: corrected label/boundaries.  Everything else is refused.
ANALYZABLE_REVIEW_STATUSES: tuple[str, ...] = ("approved", "edited")

#: Core ``regional_scores`` keys for an expression action (see
#: ``agent/skills/expression_analysis/SKILL.md`` section 3).
REQUIRED_EXPRESSION_KEYS: tuple[str, ...] = (
    "movement_0_5",
    "asymmetry_0_1",
    "synkinesis_0_3",
)

#: ``regional_scores`` keys for ``action == "rest"`` (no movement/synkinesis).
REQUIRED_REST_KEYS: tuple[str, ...] = (
    "rest_eye_0_2",
    "rest_cheek_0_2",
    "rest_mouth_0_2",
    "asymmetry_0_1",
)

#: All canonical examination states handled by this stage.
SUPPORTED_ACTIONS: tuple[str, ...] = tuple(LABELS)

#: Allowed ``ExpressionAnalysis.status`` values.
STATUS_VALUES: tuple[str, ...] = ("ok", "low_confidence", "failed")

#: Allowed ``ExpressionAnalysis.confidence`` values.
CONFIDENCE_VALUES: tuple[str, ...] = ("high", "moderate", "low")

#: Allowed ``ExpressionAnalysis.affected_side`` values.
AFFECTED_SIDE_VALUES: tuple[str, ...] = ("left", "right", "bilateral", "none", "unknown")

#: Allowed evidence frame phases.
EVIDENCE_PHASES: tuple[str, ...] = ("rest", "onset", "peak", "offset", "synkinesis")

#: Integer regional-score keys -> inclusive ``(min, max)`` range.
_INTEGER_SCORE_KEYS: dict[str, tuple[int, int]] = {
    "movement_0_5": (1, 5),
    "synkinesis_0_3": (0, 3),
    "rest_eye_0_2": (0, 2),
    "rest_cheek_0_2": (0, 2),
    "rest_mouth_0_2": (0, 2),
}

#: Floating regional-score keys -> inclusive ``(min, max)`` range.
_FLOAT_SCORE_KEYS: dict[str, tuple[float, float]] = {
    "asymmetry_0_1": (0.0, 1.0),
}

#: Keys the model is forbidden to emit from this stage: totals, composites and
#: global grades belong to the deterministic rule engine (``fp.scales``).
_FORBIDDEN_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "total",
        "score",
        "composite",
        "grade",
        "sum",
        "hb.grade",
        "sb.composite",
        "syd.movement_total",
        "movement_total",
        "synkinesis_total",
        "sunnybrook_composite",
        "sydney_total",
    }
)

#: Top-level keys allowed in a model analysis object (``ExpressionAnalysis``
#: schema has ``additionalProperties: false``).
_ANALYSIS_FIELDS: frozenset[str] = frozenset(
    {
        "action",
        "clip_path",
        "status",
        "affected_side",
        "observations",
        "regional_scores",
        "confidence",
        "evidence_frames",
        "uncertainties",
        "model",
        "prompt_version",
        "raw",
    }
)

#: Feature substrings used by :class:`MockAnalyzer` to derive plausible scores.
_MOVEMENT_TOKENS: tuple[str, ...] = (
    "motion",
    "energy",
    "excursion",
    "elevation",
    "closure",
    "inflation",
    "protrusion",
    "raise",
    "depress",
    "pucker",
    "wrinkle",
    "band",
    "blink",
    "lift",
    "smile",
)

#: Repository root: ``src/fp/agent/analyze.py`` -> repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Image suffix -> MIME type used when embedding keyframes as data URIs.
_MIME_BY_SUFFIX: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

#: Regex for a single fenced markdown code block (tolerated around JSON).
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(?P<body>.*?)\n?```$", re.DOTALL)


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class AnalysisError(ValueError):
    """Base class for recoverable per-clip analysis errors."""


class AnalysisInputError(AnalysisError):
    """A local input is missing or invalid (skill file, action label, ...)."""


class AnalysisParseError(AnalysisError):
    """The model response is not a single JSON object."""


class AnalysisValidationError(AnalysisError):
    """The model JSON does not satisfy the ``ExpressionAnalysis`` contract."""


class AnalysisRequestError(AnalysisError):
    """The OpenAI-compatible endpoint could not be reached or replied badly."""


# --------------------------------------------------------------------------- #
# repository knowledge base loaders
# --------------------------------------------------------------------------- #
def repo_root() -> Path:
    """Return the repository root that contains ``agent/`` and ``src/``."""
    return _REPO_ROOT


def default_skills_dir() -> Path:
    """Return the directory holding the per-action skills (``actions/*.md``)."""
    return _REPO_ROOT / "agent" / "skills" / "actions"


def default_examples_dir() -> Path:
    """Return the directory holding the synthetic calibration examples."""
    return _REPO_ROOT / "agent" / "examples"


def default_reference_dir() -> Path:
    """Return the directory holding the agent reference documents."""
    return _REPO_ROOT / "agent" / "reference"


def _general_expression_skill_path(actions_dir: Path) -> Path:
    """Return the general expression-analysis skill (fallback for ``rest``)."""
    return actions_dir.parent / "expression_analysis" / "SKILL.md"


@lru_cache(maxsize=64)
def _read_text_cached(path: str) -> str:
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    text = file.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"file is empty: {path}")
    return text


def load_action_skill(action: str, skills_dir: str | Path | None = None) -> str:
    """Return the markdown skill driving the analysis of one action.

    The per-action skill lives at ``agent/skills/actions/<action>.md``.  There is
    intentionally no ``rest.md`` in the knowledge base, so ``rest`` falls back to
    the general ``agent/skills/expression_analysis/SKILL.md`` (which contains the
    rest special case).  Missing/empty files raise :class:`AnalysisInputError`
    rather than silently analysing without instructions.
    """
    if not isinstance(action, str) or not is_valid_label(action):
        raise AnalysisInputError(f"unknown action label: {action!r}")
    directory = Path(skills_dir) if skills_dir is not None else default_skills_dir()
    primary = directory / f"{action}.md"
    if primary.is_file():
        try:
            return _read_text_cached(str(primary))
        except (OSError, ValueError) as exc:
            raise AnalysisInputError(f"cannot read action skill {primary}: {exc}") from exc
    if action == "rest":
        general = _general_expression_skill_path(directory)
        if general.is_file():
            try:
                return _read_text_cached(str(general))
            except (OSError, ValueError) as exc:
                raise AnalysisInputError(
                    f"cannot read general expression skill {general}: {exc}"
                ) from exc
        raise AnalysisInputError(
            f"no rest skill found: {primary} and fallback {general} are both missing"
        )
    raise AnalysisInputError(f"action skill file not found: {primary}")


@lru_cache(maxsize=32)
def _load_examples_cached(action: str, directory: str) -> tuple[dict[str, Any], ...]:
    root = Path(directory)
    if not root.is_dir():
        return ()
    found: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue  # a broken illustrative file must never abort a run
        if not isinstance(payload, Mapping):
            continue
        analysis = payload.get("analysis")
        if not isinstance(analysis, Mapping):
            continue
        if analysis.get("action") == action:
            found.append(dict(payload))
    return tuple(found)


def load_examples(
    action: str, examples_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return the synthetic examples relevant to *action*.

    Each item is the raw example envelope (``example_type`` / ``disclaimer`` /
    ``expected_interpretation`` / ``analysis``).  Examples are illustrative only
    and must never be copied into a patient's analysis.  A missing directory or
    malformed file yields an empty list: calibration context is best effort and
    must not block analysis.
    """
    if not isinstance(action, str) or not is_valid_label(action):
        raise AnalysisInputError(f"unknown action label: {action!r}")
    directory = Path(examples_dir) if examples_dir is not None else default_examples_dir()
    return [dict(example) for example in _load_examples_cached(action, str(directory))]


@lru_cache(maxsize=8)
def _reference_excerpt_cached(directory: str, max_chars: int) -> str:
    root = Path(directory)
    parts: list[str] = []
    for name in ("action_definitions.md", "scales.md"):
        path = root / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            parts.append(f"<!-- {name} -->\n{text}")
    if not parts:
        return "(reference files unavailable: expected action_definitions.md and scales.md)"
    combined = "\n\n".join(parts)
    if len(combined) > max_chars:
        combined = combined[:max_chars].rstrip() + "\n\n[...reference truncated...]"
    return combined


def load_reference_excerpt(
    reference_dir: str | Path | None = None, *, max_chars: int = 24000
) -> str:
    """Return the action definitions + scale reference used in the system prompt.

    These two reference files are the operational definitions, score ranges and
    action -> scale item mapping the analyst must respect.  ``max_chars`` bounds
    the prompt size; a missing reference directory returns a short marker instead
    of raising so a degraded run can still analyse clips.
    """
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}")
    directory = (
        Path(reference_dir) if reference_dir is not None else default_reference_dir()
    )
    return _reference_excerpt_cached(str(directory), int(max_chars))


# --------------------------------------------------------------------------- #
# JSON parsing
# --------------------------------------------------------------------------- #
def _strip_code_fence(text: str) -> str:
    match = _CODE_FENCE_RE.match(text)
    return match.group("body").strip() if match else text


def parse_analysis_json(content: Any) -> dict[str, Any]:
    """Parse a model reply into a JSON object (strict, fence-tolerant).

    A reply must be a single JSON object; surrounding prose is rejected (the
    prompt asks for JSON only) but a single markdown ``json`` fence is tolerated
    because chat models commonly add one.  Raises :class:`AnalysisParseError`
    for empty, non-string, non-JSON or non-object content.
    """
    if not isinstance(content, str):
        raise AnalysisParseError(
            f"model content must be a string, got {type(content).__name__}"
        )
    text = content.strip()
    if not text:
        raise AnalysisParseError("model content is empty")
    candidates = [text]
    unfenced = _strip_code_fence(text)
    if unfenced != text:
        candidates.append(unfenced)
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            raise AnalysisParseError(
                "model output must be a JSON object, got "
                f"{type(payload).__name__} (see reference/schemas.md schema 4)"
            )
        return payload
    snippet = text[:240].replace("\n", " ")
    raise AnalysisParseError(f"model output is not valid JSON: {snippet!r}")


# --------------------------------------------------------------------------- #
# validation / normalization
# --------------------------------------------------------------------------- #
def _as_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisValidationError(
            f"{field} must be a number, got {type(value).__name__}: {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise AnalysisValidationError(f"{field} must be finite, got {value!r}")
    return number


def _as_int_in_range(value: Any, field: str, low: int, high: int) -> int:
    number = _as_number(value, field)
    if number != int(number):
        raise AnalysisValidationError(
            f"{field} must be an integer in [{low}, {high}], got {value!r}"
        )
    integer = int(number)
    if not low <= integer <= high:
        raise AnalysisValidationError(
            f"{field} must be in [{low}, {high}], got {integer}"
        )
    return integer


def _string_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise AnalysisValidationError(f"{field} must be a list of strings")
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise AnalysisValidationError(
                f"{field}[{index}] must be a string, got {type(item).__name__}"
            )
        text = item.strip()
        if not text:
            raise AnalysisValidationError(f"{field}[{index}] must not be empty")
        items.append(text)
    return items


def _is_forbidden_score_key(key: str) -> bool:
    lowered = key.lower()
    return (
        lowered in _FORBIDDEN_SCORE_KEYS
        or lowered.endswith("_total")
        or lowered.endswith("_composite")
        or lowered.endswith("_grade")
    )


def required_score_keys(action: str) -> tuple[str, ...]:
    """Return the ``regional_scores`` keys required for *action*."""
    if not isinstance(action, str) or not is_valid_label(action):
        raise AnalysisInputError(f"unknown action label: {action!r}")
    return REQUIRED_REST_KEYS if action == "rest" else REQUIRED_EXPRESSION_KEYS


def validate_regional_scores(
    scores: Any, action: str, *, status: str = "ok"
) -> dict[str, float | int]:
    """Validate and normalize one ``regional_scores`` mapping.

    Rules (``agent/reference/schemas.md`` section 4 + the expression-analysis
    skill):
    * ``movement_0_5`` / ``synkinesis_0_3`` / ``rest_*_0_2`` are integers in range;
    * ``asymmetry_0_1`` (and any action-specific ``*_0_1`` extra) is in 0-1;
    * ``blink_count`` is an integer in 0-10;
    * unknown action-specific extras must be finite numbers and are kept;
    * a ``failed`` analysis must have no scores; ``ok`` / ``low_confidence`` must
      carry the required core keys for the action;
    * model-supplied totals/composites/grades are rejected (rule engine only).

    Raises :class:`AnalysisValidationError` instead of coercing invalid values.
    """
    if status not in STATUS_VALUES:
        raise AnalysisValidationError(
            f"status must be one of {STATUS_VALUES}, got {status!r}"
        )
    if action not in SUPPORTED_ACTIONS:
        raise AnalysisInputError(f"unknown action label: {action!r}")
    if scores is None:
        scores = {}
    if not isinstance(scores, Mapping):
        raise AnalysisValidationError(
            f"regional_scores must be an object, got {type(scores).__name__}"
        )

    normalized: dict[str, float | int] = {}
    for key, value in scores.items():
        if not isinstance(key, str) or not key.strip():
            raise AnalysisValidationError(
                "regional_scores keys must be non-empty strings"
            )
        if _is_forbidden_score_key(key):
            raise AnalysisValidationError(
                f"regional_scores[{key!r}] is a scale total/composite/grade; "
                "totals are computed by the deterministic rule engine, not here"
            )
        field = f"regional_scores[{key!r}]"
        if key in _INTEGER_SCORE_KEYS:
            low, high = _INTEGER_SCORE_KEYS[key]
            normalized[key] = _as_int_in_range(value, field, low, high)
        elif key in _FLOAT_SCORE_KEYS:
            low_f, high_f = _FLOAT_SCORE_KEYS[key]
            number = _as_number(value, field)
            if not low_f <= number <= high_f:
                raise AnalysisValidationError(
                    f"{field} must be in [{low_f}, {high_f}], got {number}"
                )
            normalized[key] = number
        elif key == "blink_count":
            normalized[key] = _as_int_in_range(value, field, 0, 10)
        elif key.endswith("_0_1"):
            number = _as_number(value, field)
            if not 0.0 <= number <= 1.0:
                raise AnalysisValidationError(
                    f"{field} must be in [0, 1], got {number}"
                )
            normalized[key] = number
        else:
            # Unknown action-specific extra: keep as a finite number (aggregation
            # ignores what it does not know), but never a string/boolean.
            number = _as_number(value, field)
            normalized[key] = number

    if status == "failed":
        if normalized:
            raise AnalysisValidationError(
                "a failed analysis must have empty regional_scores, got keys "
                f"{sorted(normalized)}"
            )
        return {}

    required = required_score_keys(action)
    missing = [key for key in required if key not in normalized]
    if missing:
        raise AnalysisValidationError(
            f"regional_scores for action {action!r} is missing required key(s): "
            f"{missing} (expected {list(required)})"
        )
    return normalized


def validate_evidence_frames(frames: Any) -> list[dict[str, Any]]:
    """Validate and normalize ``evidence_frames`` into the schema shape."""
    if frames is None:
        return []
    if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence):
        raise AnalysisValidationError("evidence_frames must be a list of objects")
    normalized: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise AnalysisValidationError(
                f"evidence_frames[{index}] must be an object, got "
                f"{type(frame).__name__}"
            )
        time_sec = _as_number(frame.get("time_sec"), f"evidence_frames[{index}].time_sec")
        if time_sec < 0:
            raise AnalysisValidationError(
                f"evidence_frames[{index}].time_sec must be >= 0, got {time_sec}"
            )
        path = frame.get("path")
        if not isinstance(path, str) or not path.strip():
            raise AnalysisValidationError(
                f"evidence_frames[{index}].path must be a non-empty string"
            )
        phase = frame.get("phase")
        if phase not in EVIDENCE_PHASES:
            raise AnalysisValidationError(
                f"evidence_frames[{index}].phase must be one of "
                f"{list(EVIDENCE_PHASES)}, got {phase!r}"
            )
        normalized.append(
            {"time_sec": float(time_sec), "path": path.strip(), "phase": phase}
        )
    return normalized


def normalize_analysis(
    payload: Any,
    candidate: ActionCandidate,
    *,
    model: str = "",
    prompt_version: str = "",
) -> ExpressionAnalysis:
    """Validate model JSON and convert it into one ``ExpressionAnalysis``.

    Structural contract first (unknown top-level keys, invalid enums, bad score
    types/ranges and scale totals are rejected).  A disagreement between the
    reviewed candidate label and the model's ``action`` is resolved in favour of
    the reviewed label and recorded as an uncertainty (the human gate wins).
    """
    if not isinstance(candidate, ActionCandidate):
        raise AnalysisInputError(
            f"candidate must be an ActionCandidate, got {type(candidate).__name__}"
        )
    if not isinstance(payload, Mapping):
        raise AnalysisValidationError(
            f"analysis payload must be an object, got {type(payload).__name__}"
        )
    unknown_fields = sorted(set(payload) - _ANALYSIS_FIELDS)
    if unknown_fields:
        raise AnalysisValidationError(
            f"unknown ExpressionAnalysis field(s): {unknown_fields} "
            f"(allowed: {sorted(_ANALYSIS_FIELDS)})"
        )

    notes: list[str] = []

    raw_action = payload.get("action", candidate.action)
    if not isinstance(raw_action, str) or not is_valid_label(raw_action):
        raise AnalysisValidationError(f"invalid action label in payload: {raw_action!r}")
    if raw_action != candidate.action:
        notes.append(
            f"Model reported action {raw_action!r}; kept the reviewed candidate "
            f"label {candidate.action!r}."
        )

    clip_path = payload.get("clip_path", candidate.clip_path)
    if clip_path is None:
        clip_path = candidate.clip_path or ""
    if not isinstance(clip_path, str) or not clip_path.strip():
        raise AnalysisValidationError(
            "clip_path must be a non-empty string (or candidate.clip_path must be set)"
        )

    status = payload.get("status", "ok")
    if status not in STATUS_VALUES:
        raise AnalysisValidationError(
            f"status must be one of {list(STATUS_VALUES)}, got {status!r}"
        )

    confidence = payload.get("confidence", "moderate")
    if confidence not in CONFIDENCE_VALUES:
        raise AnalysisValidationError(
            f"confidence must be one of {list(CONFIDENCE_VALUES)}, got {confidence!r}"
        )

    affected_side = payload.get("affected_side", "unknown")
    if affected_side not in AFFECTED_SIDE_VALUES:
        raise AnalysisValidationError(
            f"affected_side must be one of {list(AFFECTED_SIDE_VALUES)}, "
            f"got {affected_side!r}"
        )

    regional_scores = validate_regional_scores(
        payload.get("regional_scores", {}), candidate.action, status=status
    )
    evidence_frames = validate_evidence_frames(payload.get("evidence_frames"))
    observations = _string_list(payload.get("observations"), "observations")
    uncertainties = _string_list(payload.get("uncertainties"), "uncertainties")

    if status != "failed":
        if not observations:
            raise AnalysisValidationError(
                f"status={status!r} requires at least one observation "
                "(feature + side + action)"
            )
        if not evidence_frames:
            raise AnalysisValidationError(
                f"status={status!r} requires at least one evidence frame "
                "(time_sec, path, phase)"
            )
    elif confidence != "low":
        notes.append(
            f"A failed clip reported confidence={confidence!r}; treated as 'low'."
        )
        confidence = "low"

    resolved_model = model
    payload_model = payload.get("model")
    if isinstance(payload_model, str) and payload_model.strip():
        if resolved_model and payload_model != resolved_model:
            notes.append(
                f"Model response named model {payload_model!r}; recorded the "
                f"configured model {resolved_model!r}."
            )
        elif not resolved_model:
            resolved_model = payload_model

    resolved_prompt_version = prompt_version
    payload_version = payload.get("prompt_version")
    if isinstance(payload_version, str) and payload_version.strip():
        if resolved_prompt_version and payload_version != resolved_prompt_version:
            notes.append(
                f"Model response named prompt version {payload_version!r}; "
                f"recorded {resolved_prompt_version!r}."
            )
        elif not resolved_prompt_version:
            resolved_prompt_version = payload_version

    analysis = ExpressionAnalysis(
        action=candidate.action,
        clip_path=clip_path.strip(),
        status=status,
        affected_side=affected_side,
        observations=observations,
        regional_scores=regional_scores,
        confidence=confidence,
        evidence_frames=evidence_frames,
        uncertainties=uncertainties + notes,
        model=resolved_model,
        prompt_version=resolved_prompt_version,
        raw=dict(payload),
    )
    return analysis


def failed_analysis(
    candidate: ActionCandidate, note: str, *, model: str = ""
) -> ExpressionAnalysis:
    """Build the per-clip failure record used when a clip cannot be analysed.

    One failed clip never aborts the batch: the analysis carries
    ``status="failed"``, empty ``regional_scores`` and the reason in
    ``uncertainties`` / ``raw`` so the report can mark the item missing.
    """
    message = str(note).strip() or "analysis failed for an unspecified reason"
    return ExpressionAnalysis(
        action=candidate.action,
        clip_path=candidate.clip_path or "",
        status="failed",
        affected_side="unknown",
        observations=[],
        regional_scores={},
        confidence="low",
        evidence_frames=[],
        uncertainties=[message],
        model=model,
        prompt_version="",
        raw={"error": message},
    )


# --------------------------------------------------------------------------- #
# analyzer protocol
# --------------------------------------------------------------------------- #
@runtime_checkable
class ExpressionAnalyzer(Protocol):
    """One clip -> one ``ExpressionAnalysis`` (mock or VLM implementation)."""

    def analyze(
        self,
        candidate: ActionCandidate,
        skill_text: str,
        examples: Sequence[Mapping[str, Any]] = (),
    ) -> ExpressionAnalysis:
        """Analyse one reviewed candidate clip and return its analysis."""
        ...


# --------------------------------------------------------------------------- #
# mock analyzer (deterministic, offline)
# --------------------------------------------------------------------------- #
def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _numeric_features(feature_summary: Any) -> dict[str, float]:
    features: dict[str, float] = {}
    if not isinstance(feature_summary, Mapping):
        return features
    for key, value in feature_summary.items():
        if not isinstance(key, str) or not key.strip():
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            features[key] = number
    return features


def _paired_side_means(features: Mapping[str, float]) -> tuple[float | None, float | None]:
    left = [abs(value) for key, value in features.items() if "_left" in key.lower()]
    right = [abs(value) for key, value in features.items() if "_right" in key.lower()]
    left_mean = sum(left) / len(left) if left else None
    right_mean = sum(right) / len(right) if right else None
    return left_mean, right_mean


def _mock_asymmetry(features: Mapping[str, float]) -> float:
    explicit = [
        abs(value)
        for key, value in features.items()
        if "asymmetry" in key.lower()
    ]
    if explicit:
        return _clamp(sum(explicit) / len(explicit), 0.0, 1.0)
    left_mean, right_mean = _paired_side_means(features)
    if left_mean is None or right_mean is None:
        return 0.0
    denominator = max(left_mean, right_mean, 1e-6)
    return _clamp(abs(left_mean - right_mean) / denominator, 0.0, 1.0)


def _mock_affected_side(features: Mapping[str, float], asymmetry: float) -> str:
    if asymmetry < 0.08:
        return "none"
    left_mean, right_mean = _paired_side_means(features)
    if left_mean is None or right_mean is None:
        return "unknown"
    if abs(left_mean - right_mean) < 1e-9:
        return "bilateral"
    return "left" if left_mean < right_mean else "right"


def _mock_movement_quality(
    features: Mapping[str, float], candidate: ActionCandidate
) -> float | None:
    signals = [
        abs(value)
        for key, value in features.items()
        if any(token in key.lower() for token in _MOVEMENT_TOKENS)
    ]
    if signals:
        return _clamp(sum(signals) / len(signals), 0.0, 1.0)
    try:
        confidence = float(candidate.confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence > 0:
        return _clamp(confidence, 0.0, 1.0)
    return None


def _mock_synkinesis(features: Mapping[str, float]) -> int:
    signals = [
        abs(value) for key, value in features.items() if "synk" in key.lower()
    ]
    if not signals:
        return 0
    mean = sum(signals) / len(signals)
    return int(_clamp(round(3.0 * mean), 0, 3))


def _mock_confidence(features: Mapping[str, float], asymmetry: float) -> str:
    if len(features) >= 6 and asymmetry < 0.25:
        return "high"
    return "moderate"


def _mock_evidence_frames(candidate: ActionCandidate) -> list[dict[str, Any]]:
    """Build plausible onset/peak/offset evidence from the candidate fields."""
    start = float(candidate.start_sec)
    end = float(candidate.end_sec)
    if end < start:
        start, end = end, start
    midpoint = round((start + end) / 2.0, 3)
    keyframes = [
        str(path).strip()
        for path in candidate.keyframes
        if isinstance(path, str) and str(path).strip()
    ]
    fallback = candidate.clip_path or f"frames/{candidate.candidate_id}/peak.jpg"
    if candidate.action == "rest":
        path = keyframes[0] if keyframes else fallback
        return [{"time_sec": midpoint, "path": path, "phase": "rest"}]
    if not keyframes:
        return [{"time_sec": midpoint, "path": fallback, "phase": "peak"}]
    if len(keyframes) == 1:
        return [{"time_sec": midpoint, "path": keyframes[0], "phase": "peak"}]
    frames = [
        {"time_sec": round(start + 0.2, 3), "path": keyframes[0], "phase": "onset"},
        {"time_sec": midpoint, "path": keyframes[1], "phase": "peak"},
    ]
    if len(keyframes) >= 3:
        frames.append(
            {"time_sec": round(max(start, end - 0.2), 3), "path": keyframes[2],
             "phase": "offset"}
        )
    return frames


class MockAnalyzer:
    """Deterministic offline analyzer used by tests and the ``--mock`` run.

    It never calls a model: plausible observations and strictly in-range
    ``regional_scores`` are derived from the reviewed action plus the coarse
    ``candidate.feature_summary`` numbers.  Every observation is explicitly
    labelled synthetic and the output is *not* a clinical interpretation; it only
    exercises the pipeline contract.
    """

    model = "mock-analyzer"

    def __init__(self) -> None:
        self.model = "mock-analyzer"
        self.prompt_version = ANALYSIS_PROMPT_VERSION

    def analyze(
        self,
        candidate: ActionCandidate,
        skill_text: str = "",
        examples: Sequence[Mapping[str, Any]] = (),
    ) -> ExpressionAnalysis:
        if not isinstance(candidate, ActionCandidate):
            raise AnalysisInputError(
                f"candidate must be an ActionCandidate, got {type(candidate).__name__}"
            )
        action = candidate.action
        if not is_valid_label(action):
            raise AnalysisInputError(f"unknown action label: {action!r}")

        features = _numeric_features(candidate.feature_summary)
        asymmetry = round(_mock_asymmetry(features), 3)
        affected_side = _mock_affected_side(features, asymmetry)
        synkinesis = _mock_synkinesis(features)
        confidence = _mock_confidence(features, asymmetry)
        evidence_frames = _mock_evidence_frames(candidate)
        display = action.replace("_", " ")

        if action == "rest":
            rest_eye = 0 if asymmetry < 0.15 else 1
            rest_cheek = 2 if asymmetry >= 0.5 else (1 if asymmetry >= 0.2 else 0)
            rest_mouth = 0 if asymmetry < 0.2 else 1
            regional_scores: dict[str, float | int] = {
                "rest_eye_0_2": rest_eye,
                "rest_cheek_0_2": rest_cheek,
                "rest_mouth_0_2": rest_mouth,
                "asymmetry_0_1": asymmetry,
            }
            observations = [
                "Synthetic mock observation: rest asymmetry estimated from "
                "coarse feature values; not a clinical assessment.",
                f"Synthetic mock observation: rest side estimate {affected_side!r} "
                f"with asymmetry {asymmetry:.2f}.",
            ]
        else:
            # Keep the mock fixture clinically plausible: normal symmetry -> full
            # movement; a clearly asymmetric/one-sided candidate -> reduced.
            # This is still a synthetic fixture, never a clinical inference.
            if asymmetry >= 0.5:
                movement = 2
            elif asymmetry >= 0.25:
                movement = 4
            else:
                movement = 5
            regional_scores = {
                "movement_0_5": movement,
                "asymmetry_0_1": asymmetry,
                "synkinesis_0_3": synkinesis,
            }
            observations = [
                f"Synthetic mock observation: {display} target movement scored "
                f"{movement}/5 from {len(features)} feature summary value(s); "
                "fixture only, not a clinical assessment.",
                f"Synthetic mock observation: estimated side {affected_side!r}, "
                f"asymmetry {asymmetry:.2f}, synkinesis {synkinesis}/3.",
            ]

        return ExpressionAnalysis(
            action=action,
            clip_path=candidate.clip_path
            or f"clips/{action}_{candidate.candidate_id}.mp4",
            status="ok",
            affected_side=affected_side,
            observations=observations,
            regional_scores=regional_scores,
            confidence=confidence,
            evidence_frames=evidence_frames,
            uncertainties=[],
            model=self.model,
            prompt_version=f"actions/{action}@{self.prompt_version}",
            raw={
                "mock": True,
                "synthetic": True,
                "feature_keys": sorted(features),
                "skill_loaded": bool(skill_text and skill_text.strip()),
                "examples": len(examples),
            },
        )


# --------------------------------------------------------------------------- #
# OpenAI-compatible (vLLM) analyzer
# --------------------------------------------------------------------------- #
def _image_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def _guess_mime(path: Path) -> str:
    suffix_mime = _MIME_BY_SUFFIX.get(path.suffix.lower())
    if suffix_mime:
        return suffix_mime
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "image/jpeg"


def _extract_message_content(body: Any, url: str) -> str:
    """Pull ``choices[0].message.content`` out of an OpenAI-compatible body."""
    if not isinstance(body, Mapping):
        raise AnalysisRequestError(
            f"endpoint {url} returned a non-object JSON body: {type(body).__name__}"
        )
    choices = body.get("choices")
    if (
        not isinstance(choices, Sequence)
        or isinstance(choices, (str, bytes))
        or not choices
    ):
        raise AnalysisRequestError(
            f"endpoint {url} response has no 'choices' "
            f"(keys: {sorted(body.keys())})"
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise AnalysisRequestError(f"endpoint {url} returned a malformed choice entry")
    message = first.get("message")
    content: Any = (
        message.get("content") if isinstance(message, Mapping) else first.get("text")
    )
    if isinstance(content, str):
        if not content.strip():
            raise AnalysisRequestError(f"endpoint {url} returned empty message content")
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts = [
            part["text"]
            for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        ]
        joined = "\n".join(parts)
        if joined.strip():
            return joined
        raise AnalysisRequestError(
            f"endpoint {url} returned message content without text parts"
        )
    raise AnalysisRequestError(
        f"endpoint {url} message content is missing or unsupported "
        f"(type: {type(content).__name__})"
    )


class OpenAICompatAnalyzer:
    """vLLM OpenAI-compatible per-clip analyzer (Qwen4-35B-A3B).

    Parameters
    ----------
    config:
        Run configuration; ``vlm_base_url`` / ``vlm_model`` / ``vlm_api_key``
        are used as defaults.
    base_url, model, api_key:
        Explicit overrides (base URL includes the API version, e.g.
        ``http://localhost:8000/v1``).
    timeout_sec, temperature, max_tokens, seed:
        Request settings.  ``temperature`` is pinned to 0 by default so repeated
        analyses are reproducible.
    transport:
        Optional ``httpx.BaseTransport``; tests inject ``httpx.MockTransport``
        so no real network request is ever made.
    skills_dir, examples_dir, reference_dir:
        Override the knowledge-base locations (tests / custom deployments).
    image_base_dir:
        Directory used to resolve relative keyframe paths (normally the video's
        output directory).
    max_images:
        Maximum number of keyframes attached to one request.
    retry_on_low_confidence:
        When true (default) a low-confidence first pass is retried once with the
        examples/reference, as required by the expression-analysis skill.

    Failure behaviour: a clip-level failure (timeout, HTTP error, invalid JSON or
    schema-invalid output after the retry) is returned as
    ``ExpressionAnalysis(status="failed")`` with the reason in ``uncertainties``;
    it is never raised to the caller.  ``analyze_candidates`` additionally guards
    against unexpected analyzer errors.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int = 0,
        max_images: int = 6,
        transport: Any = None,
        skills_dir: str | Path | None = None,
        examples_dir: str | Path | None = None,
        reference_dir: str | Path | None = None,
        image_base_dir: str | Path | None = None,
        retry_on_low_confidence: bool = True,
        include_video: bool = False,
        video_fps: float = 8.0,
        reasoning_effort: str | None = None,
    ) -> None:
        config = config or AgentConfig(vlm_mode="openai_compat")
        resolved_base = base_url if base_url is not None else config.vlm_base_url
        resolved_model = model if model is not None else config.vlm_model
        resolved_key = api_key if api_key is not None else config.vlm_api_key
        if not isinstance(resolved_base, str) or not resolved_base.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                f"base_url must be an http(s) URL, got {resolved_base!r} "
                "(e.g. http://localhost:8000/v1)"
            )
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError(f"model must be a non-empty string, got {resolved_model!r}")
        if max_images < 0:
            raise ValueError("max_images must be >= 0")

        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - httpx is a declared dep
            raise RuntimeError(
                "httpx is required for OpenAICompatAnalyzer; install it with "
                "`pip install httpx`"
            ) from exc

        self._httpx = httpx
        self.base_url = resolved_base.rstrip("/")
        self.model = resolved_model.strip()
        self.api_key = resolved_key or ""
        self.timeout_sec = float(timeout_sec)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.seed = int(seed)
        self.max_images = int(max_images)
        self.retry_on_low_confidence = bool(retry_on_low_confidence)
        self.include_video = bool(include_video)
        self.video_fps = float(video_fps)
        self.reasoning_effort = reasoning_effort
        #: Per-call API accounting; useful for token/time reports.
        self.call_log: list[dict[str, Any]] = []
        self._log_lock = threading.Lock()
        self._thread_state = threading.local()
        self.skills_dir = Path(skills_dir) if skills_dir is not None else None
        self.examples_dir = Path(examples_dir) if examples_dir is not None else None
        self.reference_dir = Path(reference_dir) if reference_dir is not None else None
        self.image_base_dir = (
            Path(image_base_dir) if image_base_dir is not None else None
        )
        self.prompt_version = ANALYSIS_PROMPT_VERSION
        self._closed = False
        self._http = httpx.Client(timeout=self.timeout_sec, transport=transport)

    # -- lifecycle --------------------------------------------------------- #
    @property
    def chat_completions_url(self) -> str:
        """Full URL of the OpenAI-compatible chat-completions endpoint."""
        return f"{self.base_url}/chat/completions"

    def close(self) -> None:
        """Close the underlying HTTP client (idempotent)."""
        if not self._closed:
            self._http.close()
            self._closed = True

    def __enter__(self) -> "OpenAICompatAnalyzer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- public API -------------------------------------------------------- #
    def analyze(
        self,
        candidate: ActionCandidate,
        skill_text: str,
        examples: Sequence[Mapping[str, Any]] = (),
    ) -> ExpressionAnalysis:
        """Analyse one reviewed clip (one retry with examples/reference).

        Never raises for a clip-level problem: the failure is returned as
        ``status="failed"`` with a note so the surrounding batch keeps going.
        """
        try:
            return self._analyze_with_retry(candidate, skill_text, examples)
        except AnalysisError as exc:
            return failed_analysis(candidate, f"Analysis failed: {exc}", model=self.model)
        except OSError as exc:
            return failed_analysis(
                candidate,
                f"Analysis failed: local I/O error: {type(exc).__name__}: {exc}",
                model=self.model,
            )

    # -- internals --------------------------------------------------------- #
    def _analyze_with_retry(
        self,
        candidate: ActionCandidate,
        skill_text: str,
        examples: Sequence[Mapping[str, Any]],
    ) -> ExpressionAnalysis:
        if not isinstance(candidate, ActionCandidate):
            raise AnalysisInputError(
                f"candidate must be an ActionCandidate, got {type(candidate).__name__}"
            )
        action = candidate.action
        if not is_valid_label(action):
            raise AnalysisInputError(f"unknown action label: {action!r}")
        if not isinstance(skill_text, str) or not skill_text.strip():
            raise AnalysisInputError(
                f"action skill text for {action!r} is empty; refusing to analyse "
                "without instructions"
            )

        reference = load_reference_excerpt(self.reference_dir)
        image_parts, image_notes = self._image_parts(candidate)
        prompt_version = self._prompt_version(action)

        first: ExpressionAnalysis | None = None
        first_error: AnalysisError | None = None
        first_messages = self._build_messages(
            candidate, skill_text, examples, reference, image_parts=image_parts
        )
        try:
            first = self._run_once(candidate, first_messages, prompt_version)
        except AnalysisError as exc:
            first_error = exc

        if first is not None and first.confidence != "low":
            return self._apply_image_notes(first, image_notes)

        if first_error is not None:
            retry_reason = (
                "The first pass failed: "
                f"{type(first_error).__name__}: {first_error}. "
                "Correct the JSON contract violation and re-examine the clip."
            )
        else:
            retry_reason = (
                "The first pass reported low confidence. Re-examine the clip "
                "against the synthetic examples and reference: which observation "
                "is missing or contradictory? If the evidence is still insufficient, "
                "keep the best-supported scores and set status=\"low_confidence\"."
            )

        retry_messages = self._build_messages(
            candidate,
            skill_text,
            examples,
            reference,
            image_parts=image_parts,
            retry=True,
            retry_reason=retry_reason,
        )
        try:
            second = self._run_once(candidate, retry_messages, prompt_version)
        except AnalysisError as exc:
            if first is not None:
                # Keep the best-supported first pass, but never report an
                # empty-scores "failed" analysis as "low_confidence" (the
                # low-confidence contract requires provisional scores).
                if first.status != "failed":
                    first.status = "low_confidence"
                first.uncertainties.append(
                    "Retry with examples/reference failed: "
                    f"{type(exc).__name__}: {exc}. Scores are provisional."
                )
                return self._apply_image_notes(first, image_notes)
            raise AnalysisError(
                f"{action}: first pass and one retry with examples/reference both "
                f"failed; last error: {type(exc).__name__}: {exc}"
            ) from exc

        if second.confidence == "low":
            second.status = "low_confidence"
            second.uncertainties.append(
                "Confidence remained low after one retry with examples/reference; "
                "the scores are provisional and need reviewer confirmation."
            )
        return self._apply_image_notes(second, image_notes)

    def _run_once(
        self,
        candidate: ActionCandidate,
        messages: list[dict[str, Any]],
        prompt_version: str,
    ) -> ExpressionAnalysis:
        self._thread_state.candidate_id = candidate.candidate_id
        self._thread_state.action = candidate.action
        content = self._post(messages)
        payload = parse_analysis_json(content)
        return normalize_analysis(
            payload,
            candidate,
            model=self.model,
            prompt_version=prompt_version,
        )

    def _prompt_version(self, action: str) -> str:
        return f"actions/{action}@{ANALYSIS_PROMPT_VERSION}"

    def _apply_image_notes(
        self, analysis: ExpressionAnalysis, notes: Sequence[str]
    ) -> ExpressionAnalysis:
        for note in notes:
            if note not in analysis.uncertainties:
                analysis.uncertainties.append(note)
        return analysis

    # -- message building -------------------------------------------------- #
    def _system_prompt(self, skill_text: str, reference: str) -> str:
        return (
            "You are the per-expression analysis stage of a facial-palsy grading "
            "agent. You analyse exactly one reviewed clip and return exactly one "
            "ExpressionAnalysis JSON object for a clinician to review.\n\n"
            "Hard rules:\n"
            "- This is not a diagnosis: describe observable facial movement only.\n"
            "- Never output scale totals, composites or House-Brackmann grades; the "
            "deterministic rule engine computes them.\n"
            "- For this run, report left/right as **image-left / image-right** "
            "(viewer's perspective); do NOT silently assume anatomical laterality. "
            "Add 'laterality is image-side; camera mirroring not verified' to "
            "uncertainties.\n"
            f"- A short video clip (fps={self.video_fps:g}) is attached when "
            "available, plus onset/peak/offset keyframes. Use the VIDEO for "
            "onset/offset, hold, "
            "return to rest, and synkinesis; use the keyframes as evidence "
            "anchors.\n"
            "- Synkinesis: inspect the target movement and up to 3 s after it "
            "ends for small involuntary movements (eye narrowing, brow, mouth, "
            "chin, neck). A static keyframe is not enough; report timing and "
            "the non-target region. Do not invent synkinesis from landmark "
            "noise or camera shake.\n"
            "- Cite at least one evidence frame per scored item (time_sec, path, "
            "phase).\n"
            "- PRECISION-FIRST: only `movement_0_5=5` is normal. `4` is mild but "
            "definite abnormality; a clinician who would say 'normal, just natural "
            "asymmetry' means 5, not 4. Default to normal when the finding is "
            "subtle, single-frame, or explainable by glasses/lighting/head pose.\n"
            "- Clinical significance gate: would a facial-nerve expert call it "
            "pathological? If not, score 5 / asymmetry <=0.2 / synkinesis 0. "
            "Never use 4 as a soft 'normal-ish' score.\n"
            "- Synkinesis is unilateral, involuntary and ipsilateral to the "
            "affected side; bilateral effort or contralateral movement is 0. "
            "Severe synkinesis makes the expression look painful/strained.\n"
            "- Distinguish attempted-but-reduced from not-performed and "
            "not-captured; never score a missing region as normal.\n"
            "- Return ONLY the JSON object, with no prose and no markdown fence.\n\n"
            "# Action skill\n\n"
            f"{skill_text.strip()}\n\n"
            "# Reference\n\n"
            f"{reference.strip()}\n"
        )

    def _output_contract(self, action: str) -> str:
        if action == "rest":
            score_keys = (
                "rest_eye_0_2 (integer 0-2), rest_cheek_0_2 (integer 0-2), "
                "rest_mouth_0_2 (integer 0-2), asymmetry_0_1 (number 0-1)"
            )
        else:
            score_keys = (
                "movement_0_5 (integer 1-5, higher is better), "
                "asymmetry_0_1 (number 0-1, higher is worse), "
                "synkinesis_0_3 (integer 0-3), plus only the action-specific "
                "keys defined in the action skill"
            )
        return (
            "Return one JSON object with exactly these keys: action, clip_path, "
            "status (\"ok\" | \"low_confidence\" | \"failed\"), affected_side "
            "(\"left\" | \"right\" | \"bilateral\" | \"none\" | \"unknown\"), "
            "observations (list of strings: feature + side + action), "
            f"regional_scores ({{{score_keys}}}), confidence (\"high\" | "
            "\"moderate\" | \"low\"), evidence_frames (list of "
            "{time_sec, path, phase}), uncertainties (list of strings), model, "
            "prompt_version. If the clip is unreadable, has no face, or the action "
            "is not observable, set status=\"failed\" and regional_scores={}."
        )

    def _build_messages(
        self,
        candidate: ActionCandidate,
        skill_text: str,
        examples: Sequence[Mapping[str, Any]],
        reference: str,
        *,
        image_parts: Sequence[dict[str, Any]] | None = None,
        retry: bool = False,
        retry_reason: str = "",
    ) -> list[dict[str, Any]]:
        user_text = self._render_user_text(
            candidate,
            examples,
            reference,
            retry=retry,
            retry_reason=retry_reason,
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        content.extend(self._video_parts(candidate))
        content.extend(image_parts or ())
        return [
            {"role": "system", "content": self._system_prompt(skill_text, reference)},
            {"role": "user", "content": content},
        ]

    def _render_user_text(
        self,
        candidate: ActionCandidate,
        examples: Sequence[Mapping[str, Any]],
        reference: str,
        *,
        retry: bool,
        retry_reason: str,
    ) -> str:
        try:
            candidate_json = json.dumps(
                candidate.to_dict(), ensure_ascii=False, indent=2, default=str
            )
        except TypeError as exc:  # pragma: no cover - defensive
            raise AnalysisInputError(
                f"candidate {candidate.candidate_id!r} is not JSON-serialisable: {exc}"
            ) from exc
        sections = [
            "Analyse exactly one reviewed clip and return only the "
            "ExpressionAnalysis JSON object from the output contract.",
            "## Reviewed candidate (JSON)\n```json\n" + candidate_json + "\n```",
            "## Required output contract\n" + self._output_contract(candidate.action),
        ]
        if examples:
            try:
                examples_json = json.dumps(
                    list(examples)[:4],
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            except TypeError:  # pragma: no cover - examples are JSON by contract
                examples_json = "[]"
            sections.append(
                "## Synthetic calibration examples (illustrative only; never copy "
                "scores or sides)\n```json\n" + examples_json + "\n```"
            )
        if retry:
            sections.append(
                "## Retry instruction\n"
                + retry_reason.strip()
                + " Re-read the synthetic examples and the reference section "
                "below; ask yourself which observation is missing or "
                "contradictory, then return the corrected JSON object only."
            )
            sections.append("## Reference (retry)\n" + reference.strip())
        return "\n\n".join(sections)

    # -- media encoding ---------------------------------------------------- #
    def _video_parts(self, candidate: ActionCandidate) -> list[dict[str, Any]]:
        """Attach the reviewed clip as a video part when enabled.

        Video is essential for synkinesis (small, time-locked movements) and for
        distinguishing onset/offset; the keyframes remain the evidence anchors.
        """
        if not self.include_video or not candidate.clip_path:
            return []
        path = self._resolve_image_path(str(candidate.clip_path))
        if path is None or not path.is_file():
            return []
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            return []
        if not raw_bytes:
            return []
        mime = mimetypes.guess_type(path.name)[0] or "video/mp4"
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return [
            {
                "type": "video_url",
                "video_url": {"url": f"data:{mime};base64,{encoded}"},
                "fps": self.video_fps,
            }
        ]

    def _resolve_image_path(self, raw: str) -> Path | None:
        path = Path(raw)
        if path.is_file():
            return path
        if not path.is_absolute() and self.image_base_dir is not None:
            candidate = self.image_base_dir / path
            if candidate.is_file():
                return candidate
        return None

    def _image_parts(
        self, candidate: ActionCandidate
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Encode keyframes as data URIs / URLs; return (parts, uncertainty notes)."""
        parts: list[dict[str, Any]] = []
        notes: list[str] = []
        keyframes = list(candidate.keyframes or [])[: self.max_images]
        for entry in keyframes:
            if not isinstance(entry, str) or not entry.strip():
                continue
            text = entry.strip()
            if text.startswith(("http://", "https://", "data:")):
                parts.append(_image_part(text))
                continue
            path = self._resolve_image_path(text)
            if path is None:
                notes.append(f"Keyframe image not found; skipped: {text}")
                continue
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                notes.append(f"Keyframe image unreadable; skipped: {text} ({exc})")
                continue
            if not raw_bytes:
                notes.append(f"Keyframe image is empty; skipped: {text}")
                continue
            mime = _guess_mime(path)
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            parts.append(_image_part(f"data:{mime};base64,{encoded}"))
        if not parts:
            notes.append(
                "No keyframe images were attached; the analysis is text-only and "
                "confidence should reflect that."
            )
        return parts, notes

    # -- HTTP layer -------------------------------------------------------- #
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _post(self, messages: list[dict[str, Any]]) -> str:
        url = self.chat_completions_url
        started = time.time()
        try:
            response = self._http.post(
                url, json=self._request_payload(messages), headers=self._headers()
            )
        except self._httpx.TimeoutException as exc:
            raise AnalysisRequestError(
                f"request to {url} timed out after {self.timeout_sec:g}s: {exc}"
            ) from exc
        except self._httpx.HTTPError as exc:
            raise AnalysisRequestError(
                f"request to {url} failed: {type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code >= 400:
            snippet = response.text[:400].replace("\n", " ")
            raise AnalysisRequestError(
                f"HTTP {response.status_code} from {url}: {snippet}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            snippet = response.text[:200].replace("\n", " ")
            raise AnalysisRequestError(
                f"endpoint {url} returned a non-JSON HTTP body: {snippet!r}"
            ) from exc
        content = _extract_message_content(body, url)
        with self._log_lock:
            self.call_log.append(
                {
                    "candidate_id": getattr(self._thread_state, "candidate_id", None),
                    "action": getattr(self._thread_state, "action", None),
                    "response_id": body.get("id"),
                    "usage": body.get("usage"),
                    "elapsed_sec": round(time.time() - started, 3),
                }
            )
        return content


# --------------------------------------------------------------------------- #
# analyzer factory
# --------------------------------------------------------------------------- #
def create_analyzer(config: AgentConfig, **overrides: Any) -> ExpressionAnalyzer:
    """Build the analyzer selected by ``config.vlm_mode``.

    ``mock`` -> :class:`MockAnalyzer`; ``openai_compat`` ->
    :class:`OpenAICompatAnalyzer`.  ``overrides`` are forwarded to the selected
    implementation (e.g. ``transport`` for a fake HTTP transport in tests).
    """
    if not isinstance(config, AgentConfig):
        raise TypeError(f"config must be an AgentConfig, got {type(config).__name__}")
    mode = config.vlm_mode
    if mode == "mock":
        if overrides:
            raise ValueError(
                f"unsupported MockAnalyzer options: {sorted(overrides)}"
            )
        return MockAnalyzer()
    if mode == "openai_compat":
        return OpenAICompatAnalyzer(config, **overrides)
    raise ValueError(
        f"unsupported vlm_mode {mode!r}; expected 'mock' or 'openai_compat'"
    )


# --------------------------------------------------------------------------- #
# batch orchestration
# --------------------------------------------------------------------------- #
def _analyze_one(
    analyzer: ExpressionAnalyzer,
    candidate: ActionCandidate,
    skills_dir: str | Path | None,
    examples_dir: str | Path | None,
) -> ExpressionAnalysis:
    """Load the per-action context and run exactly one analysis."""
    try:
        skill_text = load_action_skill(candidate.action, skills_dir)
    except AnalysisInputError as exc:
        return failed_analysis(
            candidate,
            f"Cannot load the action skill for {candidate.action!r}: {exc}",
            model=getattr(analyzer, "model", ""),
        )
    examples = load_examples(candidate.action, examples_dir)
    return analyzer.analyze(candidate, skill_text, examples)


def analyze_candidates(
    candidates: Sequence[ActionCandidate],
    config: AgentConfig,
    analyzer: ExpressionAnalyzer | None = None,
    *,
    skills_dir: str | Path | None = None,
    examples_dir: str | Path | None = None,
) -> list[ExpressionAnalysis]:
    """Analyse every approved/edited candidate concurrently.

    Parameters
    ----------
    candidates:
        Candidate list from the reviewed manifest.  ``pending`` and
        ``rejected`` candidates are refused (skipped) here; the state machine
        separately enforces the manifest-level approval gate.
    config:
        :class:`AgentConfig`; ``max_workers`` bounds the thread pool and
        ``vlm_mode`` selects the default analyzer when *analyzer* is omitted.
    analyzer:
        Optional explicit analyzer (tests, mock run, custom backend).  When
        omitted the analyzer is created from *config* and closed afterwards.
    skills_dir, examples_dir:
        Optional knowledge-base overrides forwarded to the loaders.

    Returns
    -------
    list[ExpressionAnalysis]
        Exactly one analysis per approved/edited candidate, in the same order as
        the filtered input, regardless of completion order.  A single failed clip
        never aborts the batch: it is returned with ``status="failed"`` and the
        reason in ``uncertainties``.
    """
    if not isinstance(config, AgentConfig):
        raise TypeError(f"config must be an AgentConfig, got {type(config).__name__}")
    all_candidates = list(candidates or [])
    analyzable = [
        candidate
        for candidate in all_candidates
        if candidate.review_status in ANALYZABLE_REVIEW_STATUSES
    ]
    if not analyzable:
        return []

    active = analyzer if analyzer is not None else create_analyzer(config)
    created_internally = analyzer is None
    workers = max(1, min(int(config.max_workers), len(analyzable)))
    results: list[ExpressionAnalysis | None] = [None] * len(analyzable)
    try:
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="fp-analyze"
        ) as pool:
            futures = {
                pool.submit(_analyze_one, active, candidate, skills_dir, examples_dir): index
                for index, candidate in enumerate(analyzable)
            }
            for future in as_completed(futures):
                index = futures[future]
                candidate = analyzable[index]
                try:
                    results[index] = future.result()
                except Exception as exc:  # noqa: BLE001 - per-clip isolation
                    results[index] = failed_analysis(
                        candidate,
                        "Unhandled analyzer error: "
                        f"{type(exc).__name__}: {exc}",
                        model=getattr(active, "model", ""),
                    )
    finally:
        if created_internally:
            close = getattr(active, "close", None)
            if callable(close):
                close()

    return [
        result
        if result is not None
        else failed_analysis(analyzable[index], "Analyzer produced no result.")
        for index, result in enumerate(results)
    ]
