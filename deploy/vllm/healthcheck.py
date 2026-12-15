#!/usr/bin/env python3
"""健康检查：确认自托管 vLLM 的 OpenAI-compatible 接口真的可用。

检查内容
--------
1. ``GET  {base_url}/models``           —— 服务在线、返回模型列表、served_model_name 匹配。
2. ``POST {base_url}/chat/completions`` —— 能完成一次最小 chat completion（可 --skip-chat）。

退出码
------
* 0  全部通过
* 2  连接失败 / 超时（服务未启动、端口不对、防火墙拦截）
* 3  ``/v1/models`` 响应异常（HTTP 错误、JSON 解析失败、模型名不匹配）
* 4  chat completion 失败（HTTP 错误、返回体不符合 OpenAI 格式、内容为空）
* 1  其他未预期错误

HTTP 客户端优先使用 ``httpx``，其次 ``requests``，都没有时退回标准库
``urllib``，因此在只装了 vLLM 的机器上也能直接跑。

用法示例
--------
    python deploy/vllm/healthcheck.py
    python deploy/vllm/healthcheck.py --base-url http://127.0.0.1:8000/v1 --json
    python deploy/vllm/healthcheck.py --skip-chat --timeout 10
    VLLM_API_KEY=*** python deploy/vllm/healthcheck.py   # 服务启用了 --api-key 时

注意：脚本不会打印 API key，只提示是否携带。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Optional, Tuple

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_CONNECT = 2
EXIT_MODELS = 3
EXIT_CHAT = 4

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
CHAT_PROMPT = "Reply with exactly one word: ok"


# --------------------------------------------------------------------------
# HTTP 后端：httpx > requests > urllib（标准库兜底）
# --------------------------------------------------------------------------
try:  # pragma: no cover - 取决于运行环境
    import httpx  # type: ignore

    HTTP_BACKEND = "httpx"
except Exception:  # noqa: BLE001
    httpx = None  # type: ignore
    HTTP_BACKEND = ""

if not HTTP_BACKEND:
    try:  # pragma: no cover
        import requests  # type: ignore

        HTTP_BACKEND = "requests"
    except Exception:  # noqa: BLE001
        requests = None  # type: ignore

if not HTTP_BACKEND:
    HTTP_BACKEND = "urllib"


class HttpResult:
    """统一的 HTTP 结果：status=None 表示没拿到 HTTP 响应（连接/超时错误）。"""

    def __init__(
        self,
        status: Optional[int],
        body: str,
        elapsed: float,
        error: Optional[str] = None,
    ) -> None:
        self.status = status
        self.body = body
        self.elapsed = elapsed
        self.error = error

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300

    def json(self) -> Any:
        return json.loads(self.body)


def http_request(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: Optional[dict[str, Any]],
    timeout: float,
) -> HttpResult:
    """发一个 JSON 请求，不抛网络异常，统一封装成 HttpResult。"""
    started = time.monotonic()

    if HTTP_BACKEND == "httpx":
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.request(
                    method,
                    url,
                    headers=headers,
                    json=payload,
                )
            return HttpResult(
                response.status_code,
                response.text,
                time.monotonic() - started,
            )
        except httpx.TimeoutException:
            return _connection_error(started, f"超时（>{timeout:g}s）")
        except Exception as exc:  # noqa: BLE001 - 连接拒绝等
            return _connection_error(started, f"{type(exc).__name__}: {exc}")

    if HTTP_BACKEND == "requests":
        try:
            response = requests.request(  # type: ignore[union-attr]
                method,
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            return HttpResult(
                response.status_code,
                response.text,
                time.monotonic() - started,
            )
        except Exception as exc:  # noqa: BLE001 - requests 异常层次较杂
            name = type(exc).__name__
            if "Timeout" in name:
                return _connection_error(started, f"超时（>{timeout:g}s）")
            return _connection_error(started, f"{name}: {exc}")

    # 标准库兜底
    import urllib.error
    import urllib.request

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResult(
                response.status,
                response.read().decode("utf-8", errors="replace"),
                time.monotonic() - started,
            )
    except urllib.error.HTTPError as exc:  # HTTP 错误也带响应体
        body = exc.read().decode("utf-8", errors="replace")
        return HttpResult(exc.code, body, time.monotonic() - started)
    except urllib.error.URLError as exc:
        return _connection_error(started, f"{exc.reason}")
    except Exception as exc:  # noqa: BLE001
        return _connection_error(started, f"{type(exc).__name__}: {exc}")


def _connection_error(started: float, message: str) -> HttpResult:
    return HttpResult(None, "", time.monotonic() - started, message)


def _headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


# --------------------------------------------------------------------------
# 两项检查
# --------------------------------------------------------------------------
def check_models(
    base_url: str,
    api_key: str,
    expected_model: Optional[str],
    timeout: float,
) -> Tuple[bool, str, list[str], bool]:
    """检查 GET /models，返回 (是否通过, 说明, 模型 id 列表, 是否连上了 HTTP)。"""
    url = f"{base_url.rstrip('/')}/models"
    result = http_request("GET", url, _headers(api_key), None, timeout)

    if result.status is None:
        return False, f"无法连接 {url}：{result.error}", [], False
    if not (200 <= result.status < 300):
        return False, f"{url} 返回 HTTP {result.status}：{_truncate(result.body)}", [], True

    try:
        payload = result.json()
    except json.JSONDecodeError as exc:
        return (
            False,
            f"{url} 返回的不是合法 JSON：{exc}；原文：{_truncate(result.body)}",
            [],
            True,
        )

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return False, f"{url} 响应缺少 data 数组：{_truncate(result.body)}", [], True

    model_ids = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            model_ids.append(item["id"])

    if expected_model and expected_model not in model_ids:
        return (
            False,
            f"/v1/models 中没有 {expected_model!r}；实际提供: {model_ids or '（空）'}。"
            "请核对 --served-model-name 与客户端 --model 是否一致。",
            model_ids,
            True,
        )
    if not model_ids:
        return False, "/v1/models 返回空模型列表：服务可能仍在加载模型。", model_ids, True

    detail = f"/v1/models 正常（{len(model_ids)} 个模型: {', '.join(model_ids)}，{result.elapsed * 1000:.0f}ms）"
    return True, detail, model_ids, True


def check_chat(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> Tuple[bool, str, bool]:
    """发一次最小 chat completion，返回 (是否通过, 说明, 是否连上了 HTTP)。"""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": CHAT_PROMPT}],
        "max_tokens": 8,
        "temperature": 0,
    }
    result = http_request("POST", url, _headers(api_key), payload, timeout)

    if result.status is None:
        return False, f"无法连接 {url}：{result.error}", False
    if not (200 <= result.status < 300):
        return False, f"{url} 返回 HTTP {result.status}：{_truncate(result.body)}", True

    try:
        body = result.json()
    except json.JSONDecodeError as exc:
        return False, f"{url} 返回的不是合法 JSON：{exc}；原文：{_truncate(result.body)}", True

    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices:
        return False, f"{url} 响应缺少 choices：{_truncate(result.body)}", True

    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        return False, f"chat completion 返回内容为空或格式异常：{_truncate(result.body)}", True

    text = " ".join(content.split())
    if len(text) > 80:
        text = text[:77] + "..."
    return True, f"/chat/completions 正常（{result.elapsed * 1000:.0f}ms，回复: {text!r}）", True


def _truncate(text: str, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="检查自托管 vLLM 的 OpenAI-compatible 接口是否可用。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "退出码：0 通过 / 2 连接失败 / 3 /v1/models 异常 / "
            "4 chat completion 异常 / 1 其他错误\n"
            "示例：python healthcheck.py --base-url http://127.0.0.1:8000/v1"
        ),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_BASE_URL", DEFAULT_BASE_URL),
        help=f"OpenAI base URL（默认 {DEFAULT_BASE_URL}，可用 VLLM_BASE_URL 环境变量覆盖）",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VLLM_MODEL", DEFAULT_MODEL),
        help=f"期望的 served model 名称（默认 {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLLM_API_KEY", ""),
        help="API key；不要写在命令行历史里，优先用 VLLM_API_KEY 环境变量",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="每次请求超时秒数（默认 60；模型冷启动时 chat 可能较慢）",
    )
    parser.add_argument(
        "--skip-chat",
        action="store_true",
        help="只检查 /v1/models，不发 chat completion 请求",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 输出结果（便于脚本/CI 消费）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印 HTTP 客户端实现和请求地址",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    # Windows 控制台/重定向时常默认 cp1252，中文帮助与提示会 UnicodeEncodeError，
    # 与 src/fp/cli.py 的做法保持一致：尽量切到 UTF-8。
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    args = build_parser().parse_args(argv)

    base_url = args.base_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        print(
            f"[ERROR] --base-url 必须以 http:// 或 https:// 开头，收到: {args.base_url}",
            file=sys.stderr,
        )
        return EXIT_UNEXPECTED

    report: dict[str, Any] = {
        "base_url": base_url,
        "model": args.model,
        "http_backend": HTTP_BACKEND,
        "api_key_provided": bool(args.api_key),
        "models": None,
        "chat": None,
        "ok": False,
    }

    def emit(message: str) -> None:
        if not args.json:
            print(message)

    emit(f"[healthcheck] base_url={base_url} backend={HTTP_BACKEND} model={args.model}")
    if args.verbose:
        emit(f"[healthcheck] API key: {'已设置' if args.api_key else '未设置'}")
    if not args.json:
        print("[1/2] 检查 /v1/models ...")

    models_ok, models_msg, model_ids, models_connected = check_models(
        base_url, args.api_key, args.model, args.timeout
    )
    report["models"] = {
        "ok": models_ok,
        "message": models_msg,
        "model_ids": model_ids,
    }
    if not args.json:
        print(f"      {'PASS' if models_ok else 'FAIL'} - {models_msg}")
    if not models_ok:
        exit_code = EXIT_MODELS if models_connected else EXIT_CONNECT
        return _finish(report, exit_code, args, models_msg)

    if args.skip_chat:
        if not args.json:
            print("[2/2] 跳过 chat completion（--skip-chat）")
        return _finish(report, EXIT_OK, args, models_msg)

    if not args.json:
        print("[2/2] 检查 /chat/completions ...")
    chat_ok, chat_msg, chat_connected = check_chat(
        base_url, args.api_key, args.model, args.timeout
    )
    report["chat"] = {"ok": chat_ok, "message": chat_msg}
    if not args.json:
        print(f"      {'PASS' if chat_ok else 'FAIL'} - {chat_msg}")
    if not chat_ok:
        exit_code = EXIT_CHAT if chat_connected else EXIT_CONNECT
        return _finish(report, exit_code, args, chat_msg)

    report["ok"] = True
    return _finish(report, EXIT_OK, args, "全部检查通过")


def _finish(
    report: dict[str, Any],
    exit_code: int,
    args: argparse.Namespace,
    summary: str,
) -> int:
    report["exit_code"] = exit_code
    report["summary"] = summary
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif exit_code == EXIT_OK:
        print(f"[healthcheck] OK - {summary}")
    else:
        print(
            f"[healthcheck] FAILED - {summary}\n"
            "排查：docker compose ps / docker compose logs -f vllm；"
            "裸机看 logs/vllm.log；确认端口、模型名、API key 与防火墙。",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # pragma: no cover
        print("\n[healthcheck] 已取消", file=sys.stderr)
        sys.exit(130)
