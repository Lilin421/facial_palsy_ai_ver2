"""Shared data contracts for the facial-palsy agent.

The agent is deliberately staged so a human can review clip boundaries before
any expensive VLM analysis runs:

    ingest -> audio/visual candidates -> clips -> human review
           -> per-expression analyses (parallel) -> aggregation

Every stage reads/writes the dataclasses below.  They are plain dataclasses
with ``to_dict()`` so they can be persisted as JSON without a framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fp.core.jsonio import to_jsonable


class _Model:
    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class AudioCommand(_Model):
    """One doctor instruction recovered from the audio track."""

    start_sec: float
    end_sec: float
    text: str
    action: str | None = None
    confidence: float = 0.0
    source: str = "asr"  # asr | manual | fallback
    notes: str = ""


@dataclass
class LandmarkFrame(_Model):
    """MediaPipe FaceMesh output for one sampled video frame."""

    time_sec: float
    points: list[list[float]] | None = None  # 478 x [x_px, y_px]
    quality: float = 0.0
    note: str = ""


@dataclass
class FeatureFrame(_Model):
    """Normalised facial features derived from one landmark frame."""

    time_sec: float
    features: dict[str, float] = field(default_factory=dict)
    motion: float = 0.0


@dataclass
class ActionCandidate(_Model):
    """A candidate clip for one facial expression/action attempt."""

    candidate_id: str
    action: str
    start_sec: float
    end_sec: float
    confidence: float = 0.0
    audio_confidence: float = 0.0
    visual_confidence: float = 0.0
    source: str = "visual"  # audio | visual | fusion | manual
    asr_text: str = ""
    feature_summary: dict[str, float] = field(default_factory=dict)
    attempt_index: int = 0
    review_status: str = "pending"  # pending | approved | rejected | edited
    clip_path: str | None = None
    keyframes: list[str] = field(default_factory=list)
    notes: str = ""
    #: Which stage found/refined this clip: keys such as ``audio``,
    #: ``mediapipe``, ``qwen`` with short human-readable notes.
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReviewManifest(_Model):
    """Human-review gate between clip export and VLM analysis."""

    video: str
    duration_sec: float
    candidates: list[ActionCandidate] = field(default_factory=list)
    status: str = "pending_review"  # pending_review | approved
    reviewer: str | None = None
    reviewed_at: str | None = None
    created_at: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class ExpressionAnalysis(_Model):
    """One VLM/agent analysis of one expression clip."""

    action: str
    clip_path: str
    status: str = "ok"  # ok | low_confidence | failed
    affected_side: str = "unknown"  # left | right | bilateral | none | unknown
    observations: list[str] = field(default_factory=list)
    regional_scores: dict[str, float] = field(default_factory=dict)
    confidence: str = "moderate"  # high | moderate | low
    evidence_frames: list[dict[str, Any]] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    model: str = ""
    prompt_version: str = ""
    raw: dict[str, Any] | None = None


@dataclass
class AggregatedReport(_Model):
    """Final three-scale report plus explicit consistency checks."""

    video: str
    scores: dict[str, Any] = field(default_factory=dict)
    analyses: list[ExpressionAnalysis] = field(default_factory=list)
    consistency: dict[str, Any] = field(default_factory=dict)
    confidence: str = "moderate"
    notes: list[str] = field(default_factory=list)
    created_at: str = ""
