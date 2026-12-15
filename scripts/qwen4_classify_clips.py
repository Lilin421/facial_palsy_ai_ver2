"""Verify individual clip labels with Qwen4-35B-A3B.

The full-video pass is good at finding *where* something happens but can drift
on *what* the action is.  This script sends 5 ordered frames from one clip and
asks for a single canonical action (or ``none``), which is a much easier task
for the model.

    python scripts/qwen4_classify_clips.py \
      --manifest outputs/agent/qwen4_review/manifest.json \
      --out outputs/agent/qwen4_review \
      --limit 5
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path

import cv2
import httpx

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

PROMPT = """These 5 frames are one short clip from a facial-nerve examination, in temporal order.
Which single facial action is visibly performed? Choose exactly one of:
rest, raise_eyebrows, gentle_eye_closure, forced_eye_closure, repeated_blinking,
gentle_smile, big_smile, puff_cheeks, nose_wrinkle, raise_upper_lip,
depress_lower_lip, platysma, lip_pucker, none.

Rules:
- Do not infer from the order of a longer exam; judge only these frames.
- If the frames show only neutral/speaking/no clear action, answer "none".
- If the action is only partially visible, use the best-supported label and lower confidence.
- Do not diagnose or score.

Return ONLY JSON:
{"action":"...", "confidence":0.0, "evidence":"..."}
"""


def _parse(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON in response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    video = Path(manifest["video"])
    candidates = manifest.get("candidates", [])
    if args.limit:
        candidates = candidates[: args.limit]

    capture = cv2.VideoCapture(str(video))
    results = []
    for candidate in candidates:
        start, end = float(candidate["start_sec"]), float(candidate["end_sec"])
        frames = []
        for fraction in (0.15, 0.35, 0.5, 0.75, 0.9):
            capture.set(cv2.CAP_PROP_POS_MSEC, (start + (end - start) * fraction) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                frames.append("data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode())
        if not frames:
            results.append({"candidate_id": candidate["candidate_id"], "error": "no frames"})
            continue
        content = [{"type": "image_url", "image_url": {"url": url}} for url in frames]
        content.append({"type": "text", "text": PROMPT})
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 800,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
        }
        response = httpx.post(
            args.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=args.timeout,
        )
        try:
            verdict = _parse(response.json()["choices"][0]["message"]["content"])
        except Exception as exc:  # noqa: BLE001
            verdict = {"error": f"{type(exc).__name__}: {exc}", "status": response.status_code}
        verdict["candidate_id"] = candidate["candidate_id"]
        verdict["declared_action"] = candidate["action"]
        verdict["start_sec"] = start
        verdict["end_sec"] = end
        results.append(verdict)
        print(f"{candidate['candidate_id']} declared={candidate['action']} -> {verdict.get('action')} ({verdict.get('confidence')})")
    capture.release()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qwen4_clip_verdicts.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'qwen4_clip_verdicts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
