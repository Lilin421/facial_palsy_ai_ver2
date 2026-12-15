"""Tiny OpenAI-compatible stub for testing the agent's real HTTP path.

This is **not** a model server.  It returns synthetic, schema-valid expression
analyses so the agent's `--vlm openai_compat` path can be exercised without a
GPU.  Use `deploy/vllm/` for the real Qwen4 endpoint.

    python scripts/stub_vllm.py --port 8099
    python -m fp.agent analyze --manifest ... \
        --vlm openai_compat --base-url http://127.0.0.1:8099/v1
"""

from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACTION_RE = re.compile(r'"action"\s*:\s*"([a-z_]+)"')
SCALES = ("HB", "Sunnybrook", "Sydney")


def _analysis(action: str) -> dict:
    if action == "rest":
        return {
            "action": "rest",
            "status": "ok",
            "affected_side": "none",
            "observations": [
                "Synthetic stub: resting palpebral fissures and oral commissures are symmetric."
            ],
            "regional_scores": {
                "rest_eye_0_2": 0,
                "rest_cheek_0_2": 0,
                "rest_mouth_0_2": 0,
                "asymmetry_0_1": 0.05,
            },
            "confidence": "high",
            "evidence_frames": [{"time_sec": 0.0, "path": "stub.jpg", "phase": "rest"}],
            "uncertainties": [],
        }
    return {
        "action": action,
        "status": "ok",
        "affected_side": "none",
        "observations": [
            f"Synthetic stub: {action.replace('_', ' ')} shows full excursion and symmetric movement.",
            "This is a transport/contract test, not a clinical observation.",
        ],
        "regional_scores": {
            "movement_0_5": 5,
            "asymmetry_0_1": 0.05,
            "synkinesis_0_3": 0,
        },
        "confidence": "high",
        "evidence_frames": [{"time_sec": 0.0, "path": "stub.jpg", "phase": "peak"}],
        "uncertainties": [],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "fp-stub-vllm/1.0"
    protocol_version = "HTTP/1.1"

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self._json(
                HTTPStatus.OK,
                {"object": "list", "data": [{"id": "Qwen/Qwen4-35B-A3B-FP8", "object": "model"}]}
                if "models" in self.path
                else {"status": "ok"},
            )
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
            return
        messages = payload.get("messages", [])
        text = "\n".join(
            str(part.get("text", ""))
            for message in messages
            if isinstance(message, dict)
            for part in (message.get("content") if isinstance(message.get("content"), list) else [])
            if isinstance(part, dict)
        )
        match = ACTION_RE.search(text)
        action = match.group(1) if match else "big_smile"
        content = json.dumps(_analysis(action), ensure_ascii=False)
        self._json(
            HTTPStatus.OK,
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "model": payload.get("model", "stub"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def _json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print("[stub-vllm] " + fmt % args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"stub vLLM on http://{args.host}:{args.port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
