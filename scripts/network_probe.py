"""Probe the network paths needed to download Qwen4 and reach a cloud GPU.

Why this exists
---------------
The DSH sandbox on this Windows machine has no outbound HTTPS (HF, mirrors and
PyPI all time out).  Before changing the environment, run this script from a
normal PowerShell / Linux shell on the machine that will download the model.
It distinguishes DNS, TCP/TLS and HTTP problems and tells you which mirror or
proxy route is likely to work.

Examples
--------
    python scripts/network_probe.py
    python scripts/network_probe.py --proxy http://127.0.0.1:7890
    python scripts/network_probe.py --proxy socks5://127.0.0.1:7891
    python scripts/network_probe.py --json

No third-party packages; Python 3.11+.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Iterable

TARGETS = [
    ("Hugging Face", "https://huggingface.co"),
    ("HF mirror", "https://hf-mirror.com"),
    ("ModelScope", "https://www.modelscope.cn"),
    ("PyPI", "https://pypi.org"),
    ("GitHub", "https://github.com"),
    ("RunPod", "https://www.runpod.io"),
    ("Vast.ai", "https://vast.ai"),
]


@dataclass
class Result:
    name: str
    url: str
    host: str
    dns: str
    tcp: str
    http: str
    ms: int | None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.http.startswith("2") or self.http.startswith("3") or self.http.startswith("4")


def _host(url: str) -> str:
    return url.split("://", 1)[1].split("/", 1)[0]


def _dns(host: str) -> tuple[str, str]:
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        return "fail", f"{type(exc).__name__}: {exc}"
    addresses = sorted({info[4][0] for info in infos})
    return "ok", ", ".join(addresses[:3])


def _tcp(host: str, timeout: float) -> tuple[str, str]:
    try:
        with socket.create_connection((host, 443), timeout=timeout):
            return "ok", ""
    except OSError as exc:
        return "fail", f"{type(exc).__name__}: {exc}"


def _http(url: str, timeout: float, proxy: str | None) -> tuple[str, str, int | None]:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    else:
        handlers.append(urllib.request.ProxyHandler({}))
    context = ssl.create_default_context()
    opener = urllib.request.build_opener(*handlers, urllib.request.HTTPSHandler(context=context))
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "fp-network-probe/1.0"})
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout) as response:
            elapsed = int((time.perf_counter() - started) * 1000)
            return str(response.status), "", elapsed
    except urllib.error.HTTPError as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        return str(exc.code), f"HTTPError: {exc.reason}", elapsed
    except Exception as exc:  # noqa: BLE001 - probe must report, not crash
        elapsed = int((time.perf_counter() - started) * 1000)
        return "fail", f"{type(exc).__name__}: {exc}", elapsed


def probe(targets: Iterable[tuple[str, str]], timeout: float, proxy: str | None) -> list[Result]:
    results: list[Result] = []
    for name, url in targets:
        host = _host(url)
        dns_state, dns_note = _dns(host)
        tcp_state, tcp_note = _tcp(host, timeout)
        http_state, http_note, ms = _http(url, timeout, proxy)
        note = http_note or tcp_note or dns_note
        results.append(Result(name, url, host, dns_state, tcp_state, http_state, ms, note))
    return results


def _recommend(results: list[Result], proxy: str | None) -> list[str]:
    by_name = {result.name: result for result in results}
    lines: list[str] = []
    if proxy:
        if any(result.ok for result in results):
            lines.append(f"代理 {proxy} 可用：设置 HTTPS_PROXY/HTTP_PROXY 后重试下载。")
        else:
            lines.append(f"代理 {proxy} 下仍全部失败：检查代理端口/协议、是否允许 HTTPS CONNECT。")
    else:
        lines.append("当前没有使用代理；如果全部失败，先确认系统代理/VPN，或换一台有外网的机器。")

    if by_name["HF mirror"].ok and not by_name["Hugging Face"].ok:
        lines.append("HF 直连失败但 hf-mirror 可用：设置 HF_ENDPOINT=https://hf-mirror.com。")
    if by_name["ModelScope"].ok:
        lines.append("ModelScope 可用：可改用 modelscope download --model Qwen/Qwen4-35B-A3B。")
    if by_name["PyPI"].ok:
        lines.append("PyPI 可用：可以在该机器安装 huggingface_hub / vllm / modelscope。")
    else:
        lines.append("PyPI 不可用：不要在该机器 pip install；用预装 vLLM 的云镜像或本地 wheel。")

    if not any(result.ok for result in results):
        lines.append("建议：在有外网的笔记本/云 GPU 上下载模型，避免在本机硬扛。")
    return lines


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", default=None, help="e.g. http://127.0.0.1:7890 or socks5://127.0.0.1:7891")
    parser.add_argument("--timeout", type=float, default=8.0, help="per-request timeout seconds")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["ALL_PROXY"] = args.proxy

    results = probe(TARGETS, args.timeout, args.proxy)
    recommendations = _recommend(results, args.proxy)

    if args.json:
        print(json.dumps({"proxy": args.proxy, "results": [asdict(r) for r in results], "recommendations": recommendations}, ensure_ascii=False, indent=2))
        return 0 if any(result.ok for result in results) else 1

    print("=" * 72)
    print("Network probe for Qwen4 download / cloud GPU access")
    print("=" * 72)
    print(f"proxy: {args.proxy or '<none>'}   timeout: {args.timeout}s")
    print(f"{'target':14s} {'dns':5s} {'tcp':5s} {'http':6s} {'ms':>6s}  note")
    for result in results:
        print(f"{result.name:14s} {result.dns:5s} {result.tcp:5s} {result.http:6s} {str(result.ms or '-'):>6s}  {result.note[:80]}")
    print("-" * 72)
    for line in recommendations:
        print(f"• {line}")
    print("=" * 72)
    return 0 if any(result.ok for result in results) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
