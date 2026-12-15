"""Application configuration shared across the pipeline (T1 contract).

Defaults follow docs/04_task_breakdown.md section 3. The current smoke-test
stage runs in ``mock`` VLM mode; a self-hosted vLLM endpoint can be selected
with ``vlm_mode="openai_compat"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .jsonio import to_jsonable

__all__ = ["AppConfig"]


@dataclass
class AppConfig:
    """Runtime configuration for the whole pipeline."""

    data_dir: str = "data"
    out_dir: str = "outputs"
    vlm_mode: str = "mock"  # mock/openai_compat
    vlm_base_url: str = "http://localhost:8000/v1"
    vlm_model: str = "Qwen/Qwen4-35B-A3B"
    vlm_api_key: str = "EMPTY"
    max_frames_per_clip: int = 16

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (same shape as the dataclass)."""
        return to_jsonable(self)
