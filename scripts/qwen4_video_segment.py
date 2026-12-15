"""Segment a facial-nerve exam video with Qwen4-35B-A3B (Alibaba Model Studio).

This script is intentionally focused on the *segmentation* problem: locate every
visible attempt of the 12 canonical facial actions and export a JSON timeline.
It does not perform clinical scoring.

Setup:
    set DASHSCOPE_API_KEY=...
    python scripts/qwen4_video_segment.py \
      --video data/video/mock_video.mp4 \
      --transcript outputs/agent/mock_video/audio_commands.json \
      --out outputs/agent/qwen4_segment

The API is the OpenAI-compatible Model Studio endpoint.  The video is passed as
a Base64 data URL because the local file is not publicly reachable.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / "agent" / "prompts" / "qwen4_clipping_v2_2_aliases.txt"

ACTIONS = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
]

SYSTEM_PROMPT = """You are a precise temporal action segmenter for a standardised facial-nerve examination video.
Your only job is to locate visible facial-expression attempts in time. Do not diagnose, do not score, do not interpret treatment.

Canonical actions:
rest, raise_eyebrows, gentle_eye_closure, forced_eye_closure, repeated_blinking,
gentle_smile, big_smile, puff_cheeks, nose_wrinkle, raise_upper_lip,
depress_lower_lip, platysma, lip_pucker.

Rules:
1. Watch the whole video, not just the first half. The patient may repeat an action several times.
2. Segment the visible movement attempt: onset -> peak -> return to baseline. Include 0.2 s of padding before/after when possible.
3. Keep every attempt as a separate entry with attempt_index 1,2,... for that action.
4. Severity-adapted: an attempt with small or one-sided movement still counts if the patient visibly tries. Do not require symmetric movement.
5. Distinguish: gentle vs forced eye closure by effort/crow's feet/cheek elevation; gentle vs big smile by teeth/cheek elevation; puff cheeks vs lip pucker; nose wrinkle vs raise upper lip.
6. If an action is not visible, omit it and list it in missing_actions. Never invent an action.
7. Times are seconds from video start, decimals. start_sec < end_sec.
8. Confidence is 0-1. Evidence is a short visible observation, not a diagnosis.

Return ONLY a JSON object:
{
  "segments": [
    {"action": "...", "start_sec": 0.0, "end_sec": 0.0, "attempt_index": 1, "confidence": 0.0, "evidence": "..."}
  ],
  "missing_actions": ["..."],
  "notes": "..."
}
"""


def _load_transcript(path: str | None) -> str:
    if not path:
        return ""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = []
    for item in data if isinstance(data, list) else data.get("segments", []):
        if not isinstance(item, dict):
            continue
        action = item.get("action") or "unmapped"
        start = item.get("start_sec", item.get("start"))
        end = item.get("end_sec", item.get("end"))
        text = item.get("text", "")
        lines.append(f"- {start}-{end}s: {action} | {text}")
    return "\n".join(lines)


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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _call(
    base_url: str,
    model: str,
    key: str,
    video_b64: str,
    transcript: str,
    fps: float,
    timeout: float,
    focus: str = "",
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    user_text = "Segment every visible action attempt in this examination video."
    if focus:
        user_text += "\n\nFOCUS FOR THIS PASS:\n" + focus
    if transcript:
        user_text += (
            "\n\nDoctor's spoken commands (ASR, weak prior; visual evidence wins):\n"
            + transcript
        )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
                        "fps": fps,
                    },
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": 16000,
        # Qwen4 defaults to deep thinking; for a strict JSON segmenter we want
        # the answer, not a long internal monologue.
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
    }
    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
        )
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
        body = response.json()
    message = body.get("choices", [{}])[0].get("message", {})
    content = message.get("content") or ""
    if not content:
        raise RuntimeError(
            "empty content; reasoning_content=" + str(message.get("reasoning_content", ""))[:500]
        )
    return _parse_json(content), body


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--transcript", default=None)
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--focus", default="", help="extra instruction for a targeted second pass")
    parser.add_argument("--prompt-file", default=str(DEFAULT_PROMPT), help="versioned system prompt file")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2

    video = Path(args.video)
    if not video.is_file():
        print(f"error: video not found: {video}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prompt_path = Path(args.prompt_file)
    if not prompt_path.is_file():
        print(f"error: prompt file not found: {prompt_path}", file=sys.stderr)
        return 2
    system_prompt = prompt_path.read_text(encoding="utf-8")
    transcript_path = Path(args.transcript) if args.transcript else None

    video_b64 = base64.b64encode(video.read_bytes()).decode("ascii")
    transcript = _load_transcript(args.transcript)
    print(f"calling {args.model} with {video.stat().st_size / 1e6:.1f} MB video, fps={args.fps}")
    started = time.time()
    result, raw_body = _call(
        args.base_url,
        args.model,
        key,
        video_b64,
        transcript,
        args.fps,
        args.timeout,
        focus=args.focus,
        system_prompt=system_prompt,
    )

    segments = result.get("segments", [])
    clean = []
    for item in segments if isinstance(segments, list) else []:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "")).strip()
        if action not in ACTIONS:
            continue
        try:
            start = max(0.0, float(item.get("start_sec", 0.0)))
            end = max(start, float(item.get("end_sec", start)))
        except (TypeError, ValueError):
            continue
        clean.append(
            {
                "action": action,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "attempt_index": int(item.get("attempt_index", 1) or 1),
                "confidence": round(float(item.get("confidence", 0.5) or 0.5), 3),
                "evidence": str(item.get("evidence", "")),
            }
        )
    clean.sort(key=lambda item: (item["start_sec"], item["action"]))
    present = {item["action"] for item in clean}
    result["segments"] = clean
    result["missing_actions"] = [action for action in ACTIONS if action not in present]
    (out / "qwen4_segment.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "qwen4_segment_raw.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    # Ordered plain-text view of what the model returned, for easy diffing.
    ordered = {key: result.get(key) for key in ("segments", "missing_actions", "notes")}
    (out / "qwen4_parsed_raw.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "qwen4_raw_response.json").write_text(
        json.dumps(raw_body, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "prompt_used.txt").write_text(system_prompt, encoding="utf-8")
    metadata = {
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - started, 2),
        "model": args.model,
        "base_url": args.base_url,
        "fps": args.fps,
        "temperature": 0,
        "max_tokens": 16000,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
        "focus": args.focus,
        "prompt_file": str(prompt_path),
        "prompt_sha256": _sha256_text(system_prompt),
        "video": str(video),
        "video_bytes": video.stat().st_size,
        "video_sha256": _sha256_file(video),
        "transcript": str(transcript_path) if transcript_path else None,
        "transcript_sha256": _sha256_file(transcript_path) if transcript_path and transcript_path.is_file() else None,
        "response_id": raw_body.get("id"),
        "usage": raw_body.get("usage"),
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"segments: {len(clean)}")
    for item in clean:
        print(f"  {item['start_sec']:6.2f}-{item['end_sec']:6.2f}  {item['action']:22s} conf={item['confidence']}")
    print(f"missing: {result.get('missing_actions', [])}")
    print(f"wrote {out / 'qwen4_segment.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
