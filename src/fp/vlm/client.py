"""VLM clients used by the scoring pipeline (T5).

Two interchangeable implementations of the :class:`VLMClient` protocol:

``MockVLMClient``
    Deterministic, network-free fixture. Returns schema-valid per-item JSON for
    HB / Sunnybrook / Sydney and covers normal / abnormal / severe / missing
    cases. Used for the mock-mode smoke test and as a test double.

``OpenAICompatVLMClient``
    Talks to a self-hosted vLLM server through the OpenAI-compatible
    ``POST {base_url}/chat/completions`` endpoint (default model
    ``Qwen/Qwen4-35B-A3B``). Sends the scale prompt (``prompts/*.md``) as the
    system message plus the keyframes (base64 data URI or HTTP URL) and the
    measurements / segment context. Handles timeouts, transient HTTP failures
    and malformed JSON with bounded retries and explicit errors.

Neither class computes scale totals: per D4 / FR-11 the deterministic rule
engine (T6) owns all arithmetic.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import httpx

from fp.core.config import AppConfig
from fp.core.jsonio import to_jsonable

from .errors import (
    VLMError,
    VLMInputError,
    VLMResponseError,
    VLMSchemaError,
    VLMTimeoutError,
)
from .prompts import PROMPT_VERSION, load_prompt
from .schema import (
    canonical_scale,
    normalize_vlm_output,
    parse_vlm_json,
    validate_vlm_output,
    vlm_item_ids,
)

__all__ = [
    "DEFAULT_MODEL",
    "VLMClient",
    "MockVLMClient",
    "OpenAICompatVLMClient",
    "create_vlm_client",
]

#: Default model served by the self-hosted vLLM instance (docs/04 section 3).
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"


@runtime_checkable
class VLMClient(Protocol):
    """Minimal interface every VLM adapter implements (FR-09)."""

    model_id: str
    prompt_version: str

    def score(
        self, scale: str, case_context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Score one scale and return schema-valid per-item JSON."""
        ...


# --------------------------------------------------------------------------- #
# mock client
# --------------------------------------------------------------------------- #
#: Deterministic per-scale fixtures. ``None`` means the item is missing.
_MOCK_SCORES: dict[str, dict[str, dict[str, float | None]]] = {
    "HB": {
        "normal": {
            "hb.grade": 1,
            "hb.rest_symmetry": 0,
            "hb.voluntary_motion": 0,
            "hb.synkinesis": 0,
        },
        "abnormal": {
            "hb.grade": 3,
            "hb.rest_symmetry": 1,
            "hb.voluntary_motion": 2,
            "hb.synkinesis": 1,
        },
        "severe": {
            "hb.grade": 6,
            "hb.rest_symmetry": 3,
            "hb.voluntary_motion": 3,
            "hb.synkinesis": 0,
        },
        "missing": {
            "hb.grade": 2,
            "hb.rest_symmetry": 1,
            "hb.voluntary_motion": None,
            "hb.synkinesis": None,
        },
    },
    "Sunnybrook": {
        "normal": {
            "sb.rest_eye": 0,
            "sb.rest_cheek": 0,
            "sb.rest_mouth": 0,
            "sb.vol_forehead": 5,
            "sb.vol_eye_closure": 5,
            "sb.vol_smile": 5,
            "sb.vol_snarl": 5,
            "sb.vol_lip_pucker": 5,
            "sb.synk_forehead": 0,
            "sb.synk_eye_closure": 0,
            "sb.synk_smile": 0,
            "sb.synk_snarl": 0,
            "sb.synk_lip_pucker": 0,
        },
        "abnormal": {
            "sb.rest_eye": 0,
            "sb.rest_cheek": 1,
            "sb.rest_mouth": 1,
            "sb.vol_forehead": 4,
            "sb.vol_eye_closure": 4,
            "sb.vol_smile": 3,
            "sb.vol_snarl": 4,
            "sb.vol_lip_pucker": 4,
            "sb.synk_forehead": 1,
            "sb.synk_eye_closure": 0,
            "sb.synk_smile": 1,
            "sb.synk_snarl": 0,
            "sb.synk_lip_pucker": 0,
        },
        "severe": {
            "sb.rest_eye": 1,
            "sb.rest_cheek": 2,
            "sb.rest_mouth": 1,
            "sb.vol_forehead": 1,
            "sb.vol_eye_closure": 1,
            "sb.vol_smile": 1,
            "sb.vol_snarl": 1,
            "sb.vol_lip_pucker": 1,
            "sb.synk_forehead": 0,
            "sb.synk_eye_closure": 0,
            "sb.synk_smile": 0,
            "sb.synk_snarl": 0,
            "sb.synk_lip_pucker": 0,
        },
        "missing": {
            "sb.rest_eye": 0,
            "sb.rest_cheek": 1,
            "sb.rest_mouth": 1,
            "sb.vol_forehead": 4,
            "sb.vol_eye_closure": 4,
            "sb.vol_smile": 3,
            "sb.vol_snarl": 4,
            "sb.vol_lip_pucker": None,
            "sb.synk_forehead": 1,
            "sb.synk_eye_closure": 0,
            "sb.synk_smile": 1,
            "sb.synk_snarl": None,
            "sb.synk_lip_pucker": 0,
        },
    },
    "Sydney": {
        "normal": {
            "syd.temporal": 3,
            "syd.zygomatic": 3,
            "syd.buccal": 3,
            "syd.marginal_mandibular": 3,
            "syd.cervical": 3,
            "syd.synkinesis": 0,
        },
        "abnormal": {
            "syd.temporal": 3,
            "syd.zygomatic": 2,
            "syd.buccal": 2,
            "syd.marginal_mandibular": 2,
            "syd.cervical": 2,
            "syd.synkinesis": 1,
        },
        "severe": {
            "syd.temporal": 0,
            "syd.zygomatic": 0,
            "syd.buccal": 0,
            "syd.marginal_mandibular": 0,
            "syd.cervical": 0,
            "syd.synkinesis": 0,
        },
        "missing": {
            "syd.temporal": 2,
            "syd.zygomatic": None,
            "syd.buccal": 2,
            "syd.marginal_mandibular": None,
            "syd.cervical": 3,
            "syd.synkinesis": None,
        },
    },
}

#: Scenarios exposed by the mock; "severe" covers HB IV-VI inclusion (B5).
MOCK_SCENARIOS: tuple[str, ...] = ("normal", "abnormal", "severe", "missing")

#: item id -> state labels whose segments provide the evidence timing.
_ITEM_LABELS: dict[str, tuple[str, ...]] = {
    "hb.rest_symmetry": ("rest",),
    "hb.voluntary_motion": (
        "raise_eyebrows",
        "forced_eye_closure",
        "big_smile",
        "puff_cheeks",
        "lip_pucker",
    ),
    "hb.synkinesis": ("repeated_blinking", "big_smile", "lip_pucker"),
    "sb.rest_eye": ("rest",),
    "sb.rest_cheek": ("rest",),
    "sb.rest_mouth": ("rest",),
    "sb.vol_forehead": ("raise_eyebrows",),
    "sb.vol_eye_closure": ("gentle_eye_closure", "forced_eye_closure"),
    "sb.vol_smile": ("big_smile",),
    "sb.vol_snarl": ("raise_upper_lip", "nose_wrinkle"),
    "sb.vol_lip_pucker": ("lip_pucker",),
    "sb.synk_forehead": ("raise_eyebrows",),
    "sb.synk_eye_closure": ("gentle_eye_closure", "forced_eye_closure"),
    "sb.synk_smile": ("big_smile",),
    "sb.synk_snarl": ("raise_upper_lip", "nose_wrinkle"),
    "sb.synk_lip_pucker": ("lip_pucker",),
    "syd.temporal": ("raise_eyebrows",),
    "syd.zygomatic": ("gentle_eye_closure", "forced_eye_closure"),
    "syd.buccal": ("big_smile", "puff_cheeks", "nose_wrinkle"),
    "syd.marginal_mandibular": ("depress_lower_lip",),
    "syd.cervical": ("platysma",),
    "syd.synkinesis": ("repeated_blinking", "lip_pucker"),
}

#: Used when the caller supplies no segments at all (deterministic fallback).
_DEFAULT_EVIDENCE: list[list[float]] = [[0.0, 1.0]]


def _segment_label(segment: Any) -> str | None:
    if isinstance(segment, Mapping):
        label = segment.get("label")
    else:
        label = getattr(segment, "label", None)
    return label if isinstance(label, str) else None


def _segment_bounds(segment: Any) -> tuple[float, float] | None:
    if isinstance(segment, Mapping):
        start, end = segment.get("start_sec"), segment.get("end_sec")
    else:
        start, end = getattr(segment, "start_sec", None), getattr(segment, "end_sec", None)
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return float(start), float(end)
    return None


def _segments_by_label(case_context: Mapping[str, Any]) -> dict[str, list[list[float]]]:
    index: dict[str, list[list[float]]] = {}
    segments = case_context.get("segments") or []
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        return index
    for segment in segments:
        label = _segment_label(segment)
        bounds = _segment_bounds(segment)
        if label is None or bounds is None:
            continue
        index.setdefault(label, []).append([bounds[0], bounds[1]])
    return index


def _mock_evidence(item_id: str, index: dict[str, list[list[float]]]) -> list[list[float]]:
    for label in _ITEM_LABELS.get(item_id, ()):
        times = index.get(label)
        if times:
            return [list(times[0])]
    if index:
        first = next(iter(index.values()))[0]
        return [list(first)]
    return [list(_DEFAULT_EVIDENCE[0])]


class MockVLMClient:
    """Network-free deterministic VLM fixture (schema-valid per-item JSON).

    Parameters
    ----------
    default_scenario:
        One of ``normal`` / ``abnormal`` / ``severe`` / ``missing``. Can be
        overridden per call with ``case_context["scenario"]``.
    """

    def __init__(self, default_scenario: str = "normal") -> None:
        if default_scenario not in MOCK_SCENARIOS:
            raise ValueError(
                f"unknown mock scenario {default_scenario!r}; expected {MOCK_SCENARIOS}"
            )
        self.default_scenario = default_scenario
        self.model_id = "mock-qwen4-35b-a3b"
        self.prompt_version = PROMPT_VERSION

    # -- scoring ----------------------------------------------------------- #
    def score(
        self, scale: str, case_context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return a deterministic, schema-valid payload for *scale*."""
        resolved_scale = canonical_scale(scale)
        context: Mapping[str, Any] = case_context or {}
        scenario = context.get("scenario", self.default_scenario)
        if scenario not in MOCK_SCENARIOS:
            raise VLMInputError(
                f"unknown mock scenario {scenario!r}; expected {MOCK_SCENARIOS}"
            )
        scores = _MOCK_SCORES[resolved_scale][scenario]
        expected_ids = vlm_item_ids(resolved_scale)
        index = _segments_by_label(context)
        confidence = "high" if scenario == "normal" else "moderate"
        items: list[dict[str, Any]] = []
        for item_id in expected_ids:
            value = scores.get(item_id)
            missing = value is None
            item_confidence = "low" if missing else confidence
            items.append(
                {
                    "item_id": item_id,
                    "value": value,
                    "confidence": item_confidence,
                    "rationale": (
                        f"Mock {scenario} observation for {item_id}; deterministic "
                        "fixture, not a clinical assessment."
                        if not missing
                        else f"Mock {scenario}: {item_id} not observable in this fixture."
                    ),
                    "evidence_times": [] if missing else _mock_evidence(item_id, index),
                    "missing": missing,
                }
            )
        payload: dict[str, Any] = {
            "scale": resolved_scale,
            "items": items,
            "notes": (
                f"MockVLMClient scenario={scenario}; deterministic fixture for "
                "pipeline smoke tests. Totals are computed by the rule engine."
            ),
        }
        if resolved_scale == "Sydney":
            synk = scores.get("syd.synkinesis")
            payload["synkinesis"] = synk
        validate_vlm_output(payload, resolved_scale)
        return payload


# --------------------------------------------------------------------------- #
# OpenAI-compatible (vLLM) client
# --------------------------------------------------------------------------- #
_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def _guess_mime(path: Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    suffix_mime = _MIME_BY_SUFFIX.get(path.suffix.lower())
    if suffix_mime:
        return suffix_mime
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "image/jpeg"


def _image_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


class OpenAICompatVLMClient:
    """vLLM OpenAI-compatible chat-completions client for Qwen4-35B-A3B.

    Parameters
    ----------
    base_url:
        Server base URL **including** the API version, e.g.
        ``http://localhost:8000/v1``. Requests go to
        ``{base_url.rstrip('/')}/chat/completions``.
    model:
        Model name served by vLLM (default ``Qwen/Qwen4-35B-A3B``).
    api_key:
        Sent as ``Authorization: Bearer <key>`` when non-empty (vLLM often uses
        ``EMPTY``).
    timeout_sec / max_retries / retry_backoff_sec:
        Per-request timeout; retries apply to timeouts, transport errors,
        HTTP 429/5xx, malformed JSON and schema violations. ``max_retries=2``
        means at most 3 HTTP attempts.
    transport:
        Optional ``httpx.BaseTransport``; tests inject ``httpx.MockTransport``
        so no real network request is ever made.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000/v1",
        model: str = DEFAULT_MODEL,
        api_key: str = "EMPTY",
        timeout_sec: float = 60.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        prompt_dir: str | Path | None = None,
        temperature: float = 0.0,
        seed: int = 0,
        max_tokens: int = 2048,
        max_images: int = 16,
        response_format_json: bool = False,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"base_url must be an http(s) URL, got {base_url!r} "
                "(e.g. http://localhost:8000/v1)"
            )
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.model_id = model
        self.api_key = api_key
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.prompt_dir = Path(prompt_dir) if prompt_dir is not None else None
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.max_tokens = int(max_tokens)
        self.max_images = int(max_images)
        self.response_format_json = bool(response_format_json)
        self.prompt_version = PROMPT_VERSION
        self._http = httpx.Client(
            timeout=self.timeout_sec,
            transport=transport,
            headers={"Content-Type": "application/json"},
        )

    # -- lifecycle --------------------------------------------------------- #
    @property
    def chat_completions_url(self) -> str:
        """Full URL of the chat-completions endpoint."""
        return f"{self.base_url}/chat/completions"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OpenAICompatVLMClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- public API -------------------------------------------------------- #
    def score(
        self, scale: str, case_context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Score one scale against a self-hosted vLLM endpoint.

        Raises
        ------
        VLMTimeoutError
            All attempts timed out.
        VLMResponseError
            HTTP error, malformed JSON, or schema-invalid output after retries.
        VLMInputError
            Invalid scale or unreadable local keyframe file.
        """
        resolved_scale = canonical_scale(scale)
        context: Mapping[str, Any] = case_context or {}
        prompt = load_prompt(resolved_scale, self.prompt_dir)
        messages = self._build_messages(resolved_scale, context, prompt)
        request_payload = self._build_request_payload(messages)

        attempts = 0
        last_error: VLMError | None = None
        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            try:
                content = self._request_completion(request_payload)
                parsed = parse_vlm_json(content)
                normalized = normalize_vlm_output(parsed, resolved_scale)
                validate_vlm_output(normalized, resolved_scale)
                return normalized
            except VLMError as exc:
                last_error = exc
                if not exc.retryable or attempt > self.max_retries:
                    break
                if self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2 ** (attempt - 1)))

        assert last_error is not None  # loop always runs at least once
        if isinstance(last_error, VLMTimeoutError):
            raise VLMTimeoutError(
                f"{resolved_scale}: inference request to {self.chat_completions_url} "
                f"timed out after {attempts} attempt(s) with timeout "
                f"{self.timeout_sec:g}s: {last_error}"
            ) from last_error
        if isinstance(last_error, VLMInputError):
            raise last_error
        if isinstance(last_error, VLMSchemaError):
            raise VLMResponseError(
                f"{resolved_scale}: model output failed schema validation after "
                f"{attempts} attempt(s): {last_error}",
                retryable=False,
            ) from last_error
        raise VLMResponseError(
            f"{resolved_scale}: model call failed after {attempts} attempt(s): "
            f"{last_error}",
            retryable=False,
        ) from last_error

    # -- request building -------------------------------------------------- #
    def _build_messages(
        self, scale: str, context: Mapping[str, Any], prompt: str
    ) -> list[dict[str, Any]]:
        user_text = json.dumps(
            self._render_case_context(scale, context),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Score this facial-nerve examination attempt using the "
                    "requested scale. Return ONLY the JSON object defined in the "
                    "system prompt.\n\nCase context (JSON):\n" + user_text
                ),
            }
        ]
        keyframes = context.get("keyframes")
        if keyframes is None:
            keyframes = context.get("images", context.get("frames"))
        for image_url in self._keyframe_urls(keyframes):
            content.append(_image_part(image_url))
        return [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ]

    def _render_case_context(
        self, scale: str, context: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Build the compact JSON context sent alongside the rubric prompt."""
        rendered: dict[str, Any] = {"scale": scale}
        for key in ("video_id", "attempt_id", "segment_id", "attempt_index"):
            if context.get(key) is not None:
                rendered[key] = context[key]
        clinical = context.get("clinical_context", context.get("clinical"))
        if clinical:
            rendered["clinical_context"] = _safe_jsonable(clinical)
        if context.get("measurements"):
            rendered["measurements"] = _safe_jsonable(context["measurements"])
        if context.get("segments"):
            rendered["segments"] = _safe_jsonable(context["segments"])
        keyframes = context.get("keyframes")
        if keyframes is None:
            keyframes = context.get("images", context.get("frames"))
        if isinstance(keyframes, Sequence) and not isinstance(keyframes, (str, bytes)):
            rendered["keyframes"] = [
                {
                    "index": index,
                    "time_sec": _keyframe_time(entry),
                    "label": _keyframe_label(entry),
                }
                for index, entry in enumerate(keyframes[: self.max_images])
            ]
        if context.get("evidence_note"):
            rendered["evidence_note"] = context["evidence_note"]
        return rendered

    def _build_request_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        if self.response_format_json:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _keyframe_urls(self, keyframes: Any) -> list[str]:
        if keyframes is None:
            return []
        if not isinstance(keyframes, Sequence) or isinstance(keyframes, (str, bytes)):
            raise VLMInputError(
                "case_context['keyframes'] must be a list of file paths, URLs or "
                f"dicts, got {type(keyframes).__name__}"
            )
        urls: list[str] = []
        for entry in keyframes[: self.max_images]:
            urls.append(self._encode_keyframe(entry))
        return urls

    def _encode_keyframe(self, entry: Any) -> str:
        """Return a data URI or HTTP(S) URL for one keyframe descriptor."""
        if isinstance(entry, Mapping):
            url = entry.get("url")
            if isinstance(url, str) and url:
                return url
            data_uri = entry.get("data_uri")
            if isinstance(data_uri, str) and data_uri:
                return data_uri
            encoded = entry.get("base64")
            if isinstance(encoded, str) and encoded:
                mime = entry.get("mime_type") or "image/jpeg"
                if encoded.startswith("data:"):
                    return encoded
                return f"data:{mime};base64,{encoded}"
            path = entry.get("path")
            if path is None:
                path = entry.get("keyframe_path")
            if path is None:
                raise VLMInputError(
                    "keyframe dict must contain one of 'url', 'data_uri', "
                    f"'base64' or 'path', got keys {sorted(entry.keys())}"
                )
            return self._file_to_data_uri(Path(path), entry.get("mime_type"))
        if isinstance(entry, (str, Path)):
            text = str(entry)
            if text.startswith(("http://", "https://", "data:")):
                return text
            return self._file_to_data_uri(Path(text))
        raise VLMInputError(
            "unsupported keyframe descriptor: expected str/Path/dict, got "
            f"{type(entry).__name__}"
        )

    def _file_to_data_uri(self, path: Path, mime_type: str | None = None) -> str:
        if not path.is_file():
            raise VLMInputError(f"keyframe image not found: {path}")
        try:
            raw = path.read_bytes()
        except OSError as exc:  # pragma: no cover - filesystem edge case
            raise VLMInputError(f"cannot read keyframe image {path}: {exc}") from exc
        if not raw:
            raise VLMInputError(f"keyframe image is empty: {path}")
        mime = _guess_mime(path, mime_type)
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    # -- HTTP layer -------------------------------------------------------- #
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_completion(self, request_payload: Mapping[str, Any]) -> str:
        """POST one chat-completions request and return the message content."""
        url = self.chat_completions_url
        try:
            response = self._http.post(url, json=request_payload, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise VLMTimeoutError(
                f"request to {url} timed out after {self.timeout_sec:g}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise VLMResponseError(
                f"request to {url} failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc

        status = response.status_code
        if status >= 400:
            snippet = response.text[:500].replace("\n", " ")
            retryable = status == 429 or status >= 500
            raise VLMResponseError(
                f"HTTP {status} from {url}: {snippet}",
                retryable=retryable,
            )
        try:
            body = response.json()
        except ValueError as exc:
            snippet = response.text[:300].replace("\n", " ")
            raise VLMResponseError(
                f"endpoint {url} returned non-JSON HTTP body: {snippet!r}"
            ) from exc
        return _extract_message_content(body, url)


def _extract_message_content(body: Any, url: str) -> str:
    """Pull ``choices[0].message.content`` out of an OpenAI-compatible body."""
    if not isinstance(body, Mapping):
        raise VLMResponseError(
            f"endpoint {url} returned a non-object JSON body: {type(body).__name__}"
        )
    choices = body.get("choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        raise VLMResponseError(
            f"endpoint {url} response has no 'choices' (keys: {sorted(body.keys())})"
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise VLMResponseError(f"endpoint {url} returned a malformed choice entry")
    message = first.get("message")
    content: Any = message.get("content") if isinstance(message, Mapping) else first.get("text")
    if isinstance(content, str):
        if not content.strip():
            raise VLMResponseError(f"endpoint {url} returned an empty message content")
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        joined = "\n".join(parts)
        if not joined.strip():
            raise VLMResponseError(
                f"endpoint {url} returned message content without text parts"
            )
        return joined
    raise VLMResponseError(
        f"endpoint {url} message content is missing or unsupported "
        f"(type: {type(content).__name__})"
    )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _safe_jsonable(value: Any) -> Any:
    try:
        return to_jsonable(value)
    except TypeError:
        return str(value)


def _keyframe_time(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        value = entry.get("time_sec")
    else:
        value = getattr(entry, "time_sec", None)
    return float(value) if isinstance(value, (int, float)) else None


def _keyframe_label(entry: Any) -> str | None:
    if isinstance(entry, Mapping):
        value = entry.get("label")
    else:
        value = getattr(entry, "label", None)
    return value if isinstance(value, str) else None


def create_vlm_client(config: AppConfig, **overrides: Any) -> VLMClient:
    """Build the client selected by ``config.vlm_mode`` (``mock`` / ``openai_compat``)."""
    mode = config.vlm_mode
    if mode == "mock":
        allowed = {"default_scenario"}
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"unsupported MockVLMClient options: {sorted(unknown)}")
        return MockVLMClient(**overrides)
    if mode in {"openai_compat", "openai-compatible", "vllm"}:
        return OpenAICompatVLMClient(
            base_url=config.vlm_base_url,
            model=config.vlm_model,
            api_key=config.vlm_api_key,
            **overrides,
        )
    raise ValueError(
        f"unsupported vlm_mode {mode!r}; expected 'mock' or 'openai_compat'"
    )
