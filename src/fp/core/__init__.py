"""Shared contracts for the facial-palsy AI scoring pipeline (T1)."""

from __future__ import annotations

from .config import AppConfig
from .jsonio import dump_json, load_json, to_jsonable
from .labels import (
    CONFIDENCE_LEVELS,
    EXPRESSION_LABELS,
    LABEL_SET,
    LABELS,
    NUM_LABELS,
    SCALES,
    SYDNEY_BRANCHES,
    is_valid_label,
)
from .models import (
    CaseResult,
    Evidence,
    GTComparison,
    ItemScore,
    Measurement,
    QcReport,
    ScaleScore,
    Segment,
    VideoMeta,
)

__all__ = [
    # labels
    "LABELS",
    "EXPRESSION_LABELS",
    "LABEL_SET",
    "NUM_LABELS",
    "SYDNEY_BRANCHES",
    "SCALES",
    "CONFIDENCE_LEVELS",
    "is_valid_label",
    # models
    "VideoMeta",
    "QcReport",
    "Segment",
    "Measurement",
    "Evidence",
    "ItemScore",
    "ScaleScore",
    "GTComparison",
    "CaseResult",
    # config
    "AppConfig",
    # io
    "dump_json",
    "load_json",
    "to_jsonable",
]
