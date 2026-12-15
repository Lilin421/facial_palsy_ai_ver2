"""Shared data contract for the facial-palsy AI scoring pipeline.

Every field name / default follows docs/04_task_breakdown.md section 3 and
must not change: T2–T7 build on these dataclasses. Each model exposes
``to_dict()`` (recursive, JSON-ready), so every model can be persisted with
``fp.core.jsonio.dump_json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .jsonio import to_jsonable

__all__ = [
    "VideoMeta",
    "QcReport",
    "Segment",
    "Measurement",
    "Evidence",
    "ItemScore",
    "ScaleScore",
    "GTComparison",
    "CaseResult",
]


class _ToDictMixin:
    """Give every model a recursive JSON-ready ``to_dict()``."""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class VideoMeta(_ToDictMixin):
    """Metadata for one input video (FR-01)."""

    video_id: str
    path: str
    duration_sec: float
    fps: float
    width: int
    height: int
    has_audio: bool
    study_id: str | None = None
    affected_side: str = "unknown"  # left/right/bilateral/unknown
    severity: str | None = None  # e.g. "HB IV"
    etiology: str | None = None


@dataclass
class QcReport(_ToDictMixin):
    """Automatic quality-control result (FR-02)."""

    status: str  # pass/warn/fail
    issues: list[str]
    metrics: dict[str, float]


@dataclass
class Segment(_ToDictMixin):
    """One located state interval: rest or one attempt of an expression (FR-04/05)."""

    segment_id: str
    label: str  # one of fp.core.labels.LABELS
    start_sec: float
    end_sec: float
    confidence: float  # 0-1
    source: str  # audio/visual/fusion/manual
    attempt_index: int = 0
    quality: float = 1.0


@dataclass
class Measurement(_ToDictMixin):
    """One geometric / kinematic measurement for a segment (FR-07)."""

    name: str
    value: float | None
    unit: str = ""
    side: str = "bilateral"
    quality: float = 1.0


@dataclass
class Evidence(_ToDictMixin):
    """Evidence bundle backing item scores (FR-08)."""

    evidence_id: str
    segment_id: str
    time_sec: float
    keyframe_path: str | None = None
    overlay_path: str | None = None
    measurements: list[Measurement] = field(default_factory=list)
    note: str = ""


@dataclass
class ItemScore(_ToDictMixin):
    """One per-item score from the VLM or a clinician (FR-09/10/14)."""

    item_id: str
    value: float | None
    confidence: str = "moderate"  # high/moderate/low
    rationale: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    missing: bool = False


@dataclass
class ScaleScore(_ToDictMixin):
    """One scale (HB / Sunnybrook / Sydney) with its per-item breakdown (FR-10/11)."""

    scale: str  # HB/Sunnybrook/Sydney
    total: float | None
    items: list[ItemScore]
    confidence: str = "moderate"
    notes: str = ""
    synkinesis_total: float | None = None  # Sydney only (0-3, separate from 0-15)


@dataclass
class GTComparison(_ToDictMixin):
    """Per-item GT vs AI comparison (FR-21)."""

    item_id: str
    scale: str
    gt_value: float | None
    ai_value: float | None
    delta: float | None
    agree: bool | None


@dataclass
class CaseResult(_ToDictMixin):
    """Top-level output persisted as ``outputs/<video_id>/case.json``."""

    meta: VideoMeta
    qc: QcReport
    segments: list[Segment]
    evidence: list[Evidence]
    scores: list[ScaleScore]
    gt_comparisons: list[GTComparison] = field(default_factory=list)
    model_version: str = "mock"
    prompt_version: str = "v0.1"
    created_at: str = ""
