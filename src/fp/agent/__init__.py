"""Agentic facial-palsy grading pipeline.

Public entry points are intentionally small:

* :func:`fp.agent.orchestrator.run_agent` - full state machine.
* :func:`fp.agent.audio.transcribe_commands` - audio -> doctor commands.
* :func:`fp.agent.mediapipe.extract_landmarks` - video -> landmarks.
* :func:`fp.agent.candidates.build_candidates` - fused action candidates.
* :func:`fp.agent.analyze.analyze_candidates` - parallel per-action analysis.
* :func:`fp.agent.aggregate.aggregate_analyses` - three-scale score report.

The package is import-light: optional heavy dependencies (mediapipe,
faster-whisper, httpx) are lazy-loaded inside the modules that need them.
"""

from __future__ import annotations

from .models import (
    ActionCandidate,
    AggregatedReport,
    AudioCommand,
    ExpressionAnalysis,
    FeatureFrame,
    LandmarkFrame,
    ReviewManifest,
)

__all__ = [
    "ActionCandidate",
    "AggregatedReport",
    "AudioCommand",
    "ExpressionAnalysis",
    "FeatureFrame",
    "LandmarkFrame",
    "ReviewManifest",
]
