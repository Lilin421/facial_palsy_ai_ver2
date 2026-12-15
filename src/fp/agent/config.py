"""Runtime configuration for the agentic facial-palsy grading pipeline (T11).

The configuration is a plain dataclass so the same values can be produced from a
CLI, a JSON file, a notebook, or the :class:`fp.core.config.AppConfig` adapter.
Relative paths are resolved against the current working directory (normally the
repository root); absolute paths are used as-is.

Defaults match the current workspace:

* ``video``            -- ``data/video/mock_video.mp4`` (49 s mock examination)
* ``landmarker_path``  -- ``face_landmarker.task`` (MediaPipe Tasks, 478 points)
* ``vlm_model``        -- ``Qwen/Qwen4-35B-A3B-FP8`` served by a vLLM
                          OpenAI-compatible endpoint
* ``vlm_mode``         -- ``mock`` (offline, deterministic) by default; switch to
                          ``openai_compat`` to call the self-hosted endpoint
* ``asr_python``       -- empty by default: the audio branch is optional and is
                          only enabled when a Python interpreter that has
                          ``faster-whisper`` installed is configured (via this
                          field or the ``FP_ASR_PYTHON`` environment variable),
                          e.g. ``.venv-asr/Scripts/python.exe`` on Windows.

This module has no side effects and does not read the environment itself, so it
stays import-light (safe for tests and for ``--mock`` runs without a GPU).
``to_dict()`` returns a JSON-ready copy of the configuration for manifests and
reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fp.core.jsonio import to_jsonable

__all__ = ["AgentConfig", "VLM_MODES"]

#: Supported VLM backends.
#: ``mock`` is fully offline and deterministic; ``openai_compat`` posts to a
#: self-hosted vLLM ``/v1/chat/completions`` endpoint.
VLM_MODES: tuple[str, ...] = ("mock", "openai_compat")


@dataclass
class AgentConfig:
    """Configuration for one agent run.

    Attributes
    ----------
    video:
        Input examination video (``mp4``/``mov``; single frontal face).
    out_dir:
        Root directory for agent artifacts. The orchestrator writes to
        ``<out_dir>/<video_id>/`` (manifest, clips, frames, analyses, reports).
    landmarker_path:
        Path to the MediaPipe Tasks ``face_landmarker.task`` model. The native
        library cannot open non-ASCII paths, so implementations copy this file
        to an ASCII cache (``~/.cache/fp_agent/face_landmarker.task``) before
        loading it.
    asr_python:
        Optional Python interpreter with ``faster-whisper`` installed, used to
        run ``asr_worker.py`` in a subprocess. Empty string means "ASR
        disabled"; ``FP_ASR_PYTHON`` may be used by the audio module as an
        override. ASR is always a weak prior, never a label.
    asr_model:
        faster-whisper model name (English examination commands).
    vlm_mode:
        ``mock`` or ``openai_compat`` (see :data:`VLM_MODES`).
    vlm_base_url:
        OpenAI-compatible base URL, e.g. ``http://localhost:8000/v1``.
    vlm_model:
        Served model name reported in the analysis/report metadata.
    vlm_api_key:
        Optional bearer token; vLLM accepts ``EMPTY`` by default.
    fps:
        Landmark/feature sampling rate in frames per second. Blink events must
        be measured at native frame rate by the landmark stage, not from this
        sampled series.
    max_workers:
        Maximum concurrent per-clip VLM analyses.
    review_required:
        When true (recommended, and the P1 default), the pipeline refuses to
        analyze clips until a human has approved the review manifest.
    language:
        Language of the examination commands / agent output. The canonical
        labels are language-independent.
    """

    video: str = "data/video/mock_video.mp4"
    out_dir: str = "outputs/agent"
    landmarker_path: str = "face_landmarker.task"
    asr_python: str = ""
    asr_model: str = "tiny.en"
    vlm_mode: str = "mock"
    vlm_base_url: str = "http://localhost:8000/v1"
    vlm_model: str = "Qwen/Qwen4-35B-A3B-FP8"
    vlm_api_key: str = "EMPTY"
    fps: float = 10.0
    max_workers: int = 4
    review_required: bool = True
    language: str = "en"

    def __post_init__(self) -> None:
        # Fail fast on values that would otherwise fail deep inside a long run.
        if self.vlm_mode not in VLM_MODES:
            raise ValueError(
                f"vlm_mode must be one of {VLM_MODES}, got {self.vlm_mode!r}"
            )
        if not isinstance(self.fps, (int, float)) or isinstance(self.fps, bool):
            raise TypeError(f"fps must be a number, got {type(self.fps).__name__}")
        if float(self.fps) <= 0:
            raise ValueError(f"fps must be positive, got {self.fps!r}")
        if (
            not isinstance(self.max_workers, int)
            or isinstance(self.max_workers, bool)
            or self.max_workers < 1
        ):
            raise ValueError(
                f"max_workers must be a positive integer, got {self.max_workers!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict with the same field names as the dataclass."""
        return to_jsonable(self)
