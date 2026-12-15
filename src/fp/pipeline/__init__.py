"""T7 — pipeline orchestration and CLI.

Public entry point::

    from fp.pipeline import run_case
    case = run_case("data/videos/case.mp4", out_dir="outputs")

The pipeline wires T2 (ingest), T3 (segmentation), T5 (VLM), T6 (rules) and a
minimal T7 evidence builder.  T4 measurements are intentionally skipped in the
smoke-test sprint; the code still links every segment to a keyframe.
"""

from __future__ import annotations

from .evidence import build_evidence
from .runner import run_case

__all__ = ["run_case", "build_evidence"]
