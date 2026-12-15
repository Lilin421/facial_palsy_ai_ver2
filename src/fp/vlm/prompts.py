"""Load the versioned English scoring prompts from ``prompts/``.

Prompts live at the repository root (``prompts/hb.md``, ``prompts/sunnybrook.md``,
``prompts/sydney.md``) so clinicians / researchers can review and version them
without touching Python code (FR-15). :class:`OpenAICompatVLMClient` sends the
matching file as the ``system`` message of every chat-completions request.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from .errors import VLMInputError
from .schema import canonical_scale

__all__ = [
    "PROMPT_VERSION",
    "PROMPT_FILENAMES",
    "PROMPT_SCALES",
    "prompts_dir",
    "prompt_path",
    "load_prompt",
    "prompt_hash",
    "prompt_version",
]

#: Bumped manually whenever the prompt wording changes (recorded per model run).
PROMPT_VERSION = "v0.1"

#: Scale -> prompt filename, relative to the prompts directory.
PROMPT_FILENAMES: dict[str, str] = {
    "HB": "hb.md",
    "Sunnybrook": "sunnybrook.md",
    "Sydney": "sydney.md",
}

#: Canonical scales that have a prompt file.
PROMPT_SCALES: tuple[str, ...] = ("HB", "Sunnybrook", "Sydney")

#: ``src/fp/vlm/prompts.py`` -> repository root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def prompts_dir(prompt_dir: str | Path | None = None) -> Path:
    """Return the prompts directory (override with *prompt_dir* when testing)."""
    if prompt_dir is not None:
        return Path(prompt_dir)
    return _REPO_ROOT / "prompts"


def prompt_path(scale: str, prompt_dir: str | Path | None = None) -> Path:
    """Return the markdown file for *scale*; raises on unknown scale."""
    resolved = canonical_scale(scale)
    return prompts_dir(prompt_dir) / PROMPT_FILENAMES[resolved]


@lru_cache(maxsize=16)
def _read_prompt(scale: str, directory: str) -> str:
    path = Path(directory) / PROMPT_FILENAMES[scale]
    if not path.is_file():
        raise VLMInputError(
            f"prompt file for scale {scale!r} not found: {path} "
            f"(expected one of {sorted(PROMPT_FILENAMES.values())})"
        )
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise VLMInputError(f"prompt file is empty: {path}")
    return text


def load_prompt(scale: str, prompt_dir: str | Path | None = None) -> str:
    """Return the system prompt for *scale* (``HB`` / ``Sunnybrook`` / ``Sydney``)."""
    resolved = canonical_scale(scale)
    return _read_prompt(resolved, str(prompts_dir(prompt_dir)))


def prompt_hash(scale: str, prompt_dir: str | Path | None = None) -> str:
    """Return a short sha256 digest of the prompt file (for audit / reproduction)."""
    text = load_prompt(scale, prompt_dir)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def prompt_version(scale: str, prompt_dir: str | Path | None = None) -> str:
    """Return ``"<PROMPT_VERSION>+<hash8>"`` for *scale* (FR-09 version record)."""
    return f"{PROMPT_VERSION}+{prompt_hash(scale, prompt_dir)[:8]}"
