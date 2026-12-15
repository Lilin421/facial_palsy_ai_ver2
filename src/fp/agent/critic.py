"""Independent critic pass for precision-first review.

The critic sees the clip video (10 fps), keyframes, the first-pass analysis,
normalized MediaPipe evidence and relevant examples.  It returns agree / downgrade
/ recheck / insufficient plus suggested scores.  It is deliberately separate from
the per-expression analyser: the goal is to challenge over-calls, not to repeat
the first pass.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any

import httpx

from .analyze import load_examples
from .models import ActionCandidate, ExpressionAnalysis

CRITIC_SKILL_PATH = Path(__file__).resolve().parents[3] / "agent" / "skills" / "critic" / "SKILL.md"
VERDICTS = ("agree", "downgrade", "recheck", "insufficient")


def _skill_text() -> str:
    try:
        return CRITIC_SKILL_PATH.read_text(encoding="utf-8")
    except OSError:
        return "You are an independent facial-nerve analysis critic."


def _json_parse(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in critic response: {text[:300]!r}")
    return json.loads(text[start : end + 1])


def _data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _resolve(raw: str, base_dir: Path | None) -> Path | None:
    path = Path(raw)
    if path.is_file():
        return path
    if not path.is_absolute() and base_dir is not None and (base_dir / path).is_file():
        return base_dir / path
    return None


def _examples(action: str) -> list[dict[str, Any]]:
    try:
        return load_examples(action)[:4]
    except Exception:  # noqa: BLE001
        return []


def run_critic(
    candidate: ActionCandidate,
    first: ExpressionAnalysis,
    *,
    mediapipe_evidence: dict[str, Any] | None = None,
    base_url: str,
    model: str,
    api_key: str,
    run_dir: Path | None = None,
    video_fps: float = 10.0,
    timeout_sec: float = 300.0,
    max_tokens: int = 2048,
    extra_instruction: str = "",
) -> dict[str, Any]:
    """Call Qwen4 as an independent critic; never raises for a clip failure."""
    prompt = (
        _skill_text().strip()
        + "\n\n# First-pass analysis (challenge it; do not rubber-stamp)\n```json\n"
        + json.dumps(first.to_dict(), ensure_ascii=False, indent=2)
        + "\n```\n\n# Reviewed candidate\n```json\n"
        + json.dumps(candidate.to_dict(), ensure_ascii=False, indent=2)
        + "\n```"
    )
    if mediapipe_evidence:
        prompt += (
            "\n\n# Normalized MediaPipe evidence (supportive only; not a clinical score)\n```json\n"
            + json.dumps(mediapipe_evidence, ensure_ascii=False, indent=2)
            + "\n```"
        )
    examples = _examples(candidate.action)
    if examples:
        prompt += (
            "\n\n# Relevant synthetic examples (calibration only; never copy scores)\n```json\n"
            + json.dumps(examples, ensure_ascii=False, indent=2)
            + "\n```"
        )
    if extra_instruction:
        prompt += "\n\n# Extra instruction for this recheck\n" + extra_instruction.strip()
    prompt += (
        "\n\nReturn ONLY the critic JSON object from the skill. "
        "Use 'downgrade' when the first pass is not clinically significant; "
        "use 'recheck' when you cannot decide from this video; use 'insufficient' "
        "when the clip is unreadable. Be explicit and conservative."
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    video_path = _resolve(str(candidate.clip_path or ""), run_dir)
    if video_path is not None and video_path.is_file():
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": _data_uri(video_path)},
                "fps": video_fps,
            }
        )
    for raw in (candidate.keyframes or [])[:3]:
        path = _resolve(str(raw), run_dir)
        if path is not None and path.is_file():
            content.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _skill_text()},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
    }
    started = time.time()
    try:
        with httpx.Client(timeout=timeout_sec) as client:
            response = client.post(
                base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
        elapsed = round(time.time() - started, 3)
        if response.status_code != 200:
            return {
                "candidate_id": candidate.candidate_id,
                "action": candidate.action,
                "verdict": "insufficient",
                "error": f"HTTP {response.status_code}: {response.text[:500]}",
                "elapsed_sec": elapsed,
            }
        body = response.json()
        message = body.get("choices", [{}])[0].get("message", {})
        parsed = _json_parse(message.get("content") or "")
        verdict = str(parsed.get("verdict", "")).strip().lower()
        if verdict not in VERDICTS:
            verdict = "insufficient"
        parsed["verdict"] = verdict
        parsed["candidate_id"] = candidate.candidate_id
        parsed["action"] = candidate.action
        parsed["response_id"] = body.get("id")
        parsed["usage"] = body.get("usage")
        parsed["elapsed_sec"] = elapsed
        return parsed
    except Exception as exc:  # noqa: BLE001
        return {
            "candidate_id": candidate.candidate_id,
            "action": candidate.action,
            "verdict": "insufficient",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.time() - started, 3),
        }
