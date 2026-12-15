"""Semantic LLM mapping of raw ASR segments to canonical commands.

The deterministic ``audio.map_command_to_action`` path is a conservative keyword
fallback.  It splits long ASR segments by punctuation and maps each fragment,
which loses context and mislabels paraphrases (e.g. "give me a smile" split into
"you give me" -> gentle_smile, "a bigger one" merged into another fragment).

This module asks the text LLM to read the **raw ASR segments** and recover the
doctor's intended commands semantically, using an alias table.  It only sends
text (no video), so the cost is a few thousand tokens.  The output is still a
weak prior for the video clipper: visual movement decides labels and boundaries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from .audio import CANONICAL_ACTIONS

__all__ = ["load_asr_segments", "map_audio_segments_llm"]

_MODEL_ACTIONS = frozenset(CANONICAL_ACTIONS)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in response: {text[:300]!r}")
    return json.loads(text[start : end + 1])


def load_asr_segments(path: str | Path) -> list[dict[str, Any]]:
    """Return raw ASR segments from faster-whisper output."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = payload.get("segments", payload) if isinstance(payload, dict) else payload
    if not isinstance(segments, list):
        raise ValueError("ASR payload has no segment list")
    result: list[dict[str, Any]] = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = float(item.get("start_sec", item.get("start", 0.0)) or 0.0)
        end = float(item.get("end_sec", item.get("end", start)) or start)
        result.append({"start_sec": round(start, 3), "end_sec": round(end, 3), "text": text})
    return result


def _validate_commands(
    payload: dict[str, Any],
    segments: list[dict[str, Any]],
    duration_sec: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalise LLM commands and keep only canonical, sane entries."""
    raw_commands = payload.get("commands", [])
    if not isinstance(raw_commands, list):
        raise ValueError("LLM audio map has no commands list")
    limit = float(duration_sec or 0.0)
    commands: list[dict[str, Any]] = []
    unmapped: list[dict[str, Any]] = []
    for item in raw_commands:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "")).strip()
        text = str(item.get("text", "")).strip()
        if action not in _MODEL_ACTIONS:
            unmapped.append({"text": text or str(item), "reason": f"non-canonical action: {action!r}"})
            continue
        try:
            start = float(item.get("start_sec", 0.0))
            end = float(item.get("end_sec", start))
        except (TypeError, ValueError):
            continue
        if end < start:
            start, end = end, start
        if start < 0:
            start = 0.0
        if limit > 0:
            start = min(start, limit)
            end = min(end, limit)
        if end - start < 0.05:
            unmapped.append({"text": text, "reason": "zero-length command"})
            continue
        try:
            confidence = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        commands.append(
            {
                "action": action,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "text": text,
                "confidence": round(max(0.0, min(1.0, confidence)), 3),
                "source": "llm_audio",
                "notes": str(item.get("evidence", "")),  # evidence for auditing
            }
        )
    raw_unmapped = payload.get("unmapped", [])
    if isinstance(raw_unmapped, list):
        for item in raw_unmapped:
            if isinstance(item, dict):
                unmapped.append({"text": str(item.get("text", "")), "reason": str(item.get("reason", ""))})
            elif isinstance(item, str):
                unmapped.append({"text": item, "reason": "unmapped by audio LLM"})
    commands.sort(key=lambda entry: (entry["start_sec"], entry["end_sec"], entry["action"]))
    return commands, unmapped


def map_audio_segments_llm(
    segments: list[dict[str, Any]],
    *,
    prompt_path: str | Path,
    base_url: str,
    model: str,
    api_key: str,
    out_dir: str | Path,
    timeout: float = 180.0,
    duration_sec: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map raw ASR segments with the text LLM; write audit files under out_dir.

    Returns ``(commands, metadata)``.  Raises on HTTP/parse errors; callers
    should fall back to the deterministic rules in that case.
    """
    system_prompt = Path(prompt_path).read_text(encoding="utf-8")
    user_text = (
        "Raw ASR segments (start_sec/end_sec/text):\n"
        + json.dumps(segments, ensure_ascii=False, indent=2)
        + "\n\nMap every doctor command now. Use the alias table and semantic/phonetic context; "
        "do not invent commands that were not spoken."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0,
        "max_tokens": 4000,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
    }
    started = time.time()
    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
    elapsed = round(time.time() - started, 2)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    body = response.json()
    message = body.get("choices", [{}])[0].get("message", {})
    content = message.get("content") or ""
    if not content:
        raise RuntimeError(
            "empty audio-map content; reasoning_content="
            + str(message.get("reasoning_content", ""))[:500]
        )
    parsed = _parse_json(content)
    commands, unmapped = _validate_commands(parsed, segments, duration_sec)
    if not commands:
        raise RuntimeError("audio LLM returned no canonical commands")

    audit_dir = Path(out_dir) / "audio_map"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
    (audit_dir / "audio_commands.llm.json").write_text(
        json.dumps(commands, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {
        "mapper": "llm",
        "prompt_version": Path(prompt_path).name,
        "prompt_sha256": _sha256_text(system_prompt),
        "segments_sha256": _sha256_text(json.dumps(segments, ensure_ascii=False, sort_keys=True)),
        "model": model,
        "elapsed_sec": elapsed,
        "usage": body.get("usage", {}),
        "response_id": body.get("id"),
        "raw_response": body,
        "commands": len(commands),
        "unmapped": unmapped,
        "missing_actions": parsed.get("missing_actions", []),
        "notes": parsed.get("notes", ""),
    }
    (audit_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return commands, metadata
