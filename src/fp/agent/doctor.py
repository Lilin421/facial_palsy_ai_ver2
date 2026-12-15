"""Environment checks for the facial-palsy agent ("doctor").

Run this before a real video/GPU session:

    python -m fp.agent doctor
    python -m fp.agent doctor --base-url http://127.0.0.1:8000/v1 --check-endpoint

It checks the pieces that fail most often: ffmpeg, the MediaPipe model (and its
ASCII cache), the optional ASR interpreter/model, the skill library, and an
OpenAI-compatible endpoint.  It never downloads anything and never prints
secrets.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AgentConfig

__all__ = ["Check", "run_doctor"]

MODEL_CACHE_HINT = Path.home() / ".cache" / "modelscope" / "models" / "Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "master"


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def _which(name: str) -> str | None:
    return shutil.which(name)


def _check_ffmpeg() -> Check:
    path = _which("ffmpeg")
    return Check("ffmpeg", "ok" if path else "fail", path or "not found on PATH")


def _check_landmarker(config: AgentConfig) -> Check:
    path = Path(config.landmarker_path)
    if not path.is_file():
        return Check("mediapipe model", "fail", f"not found: {path}")
    ascii_cache = Path.home() / ".cache" / "fp_agent" / "face_landmarker.task"
    return Check(
        "mediapipe model",
        "ok",
        f"{path} ({path.stat().st_size} bytes); ASCII cache target {ascii_cache}",
    )


def _check_skills() -> Check:
    root = Path(__file__).resolve().parents[3] / "agent" / "skills" / "actions"
    if not root.is_dir():
        return Check("action skills", "fail", f"missing: {root}")
    count = len(list(root.glob("*.md")))
    status = "ok" if count == 12 else "warn"
    return Check("action skills", status, f"{count} action skill files in {root}")


def _check_asr(config: AgentConfig) -> Check:
    python = Path(config.asr_python) if config.asr_python else None
    if not python or not python.is_file():
        return Check(
            "ASR",
            "warn",
            "asr_python not configured; visual-only mode will be used "
            "(set --asr-python or FP_ASR_PYTHON)",
        )
    try:
        result = subprocess.run(
            [str(python), "-c", "import faster_whisper; print(faster_whisper.__version__)"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001
        return Check("ASR", "fail", f"{python}: {type(exc).__name__}: {exc}")
    if result.returncode != 0:
        return Check("ASR", "fail", f"{python} cannot import faster_whisper")
    cache = Path.home() / ".cache" / "faster_whisper"
    return Check(
        "ASR",
        "ok",
        f"faster_whisper {result.stdout.strip()} at {python}; cache={cache}",
    )


def _check_model_cache() -> Check:
    if not MODEL_CACHE_HINT.is_dir():
        return Check("Qwen4 weights", "warn", f"not found at {MODEL_CACHE_HINT}")
    size = sum(p.stat().st_size for p in MODEL_CACHE_HINT.glob("*.safetensors"))
    return Check("Qwen4 weights", "ok", f"{MODEL_CACHE_HINT} ({size / 1e9:.1f} GB safetensors)")


def _check_endpoint(base_url: str, timeout: float = 5.0) -> Check:
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return Check("vLLM endpoint", "warn", f"{url}: {type(exc).__name__}: {exc}")
    ids = [entry.get("id") for entry in body.get("data", []) if isinstance(entry, dict)]
    return Check("vLLM endpoint", "ok", f"{url} -> {ids[:3]}")


def run_doctor(
    config: AgentConfig | None = None,
    *,
    base_url: str | None = None,
    check_endpoint: bool = True,
) -> list[Check]:
    """Return all environment checks in display order."""
    cfg = config or AgentConfig()
    checks = [
        _check_ffmpeg(),
        _check_landmarker(cfg),
        _check_model_cache(),
        _check_asr(cfg),
        _check_skills(),
    ]
    if base_url:
        checks.append(_check_endpoint(base_url))
    return checks
