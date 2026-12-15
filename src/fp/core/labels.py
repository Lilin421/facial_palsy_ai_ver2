"""Canonical 13-class state labels for facial-nerve exam videos.

`rest` + the 12 expressions defined in docs/03_requirements_v0.3.md (section 4.3).
This module is part of the T1 shared contract; do not rename or reorder the
labels without updating every downstream module (segment / measure / vlm /
scales / pipeline).
"""

from __future__ import annotations

#: Ordered list of the 13 states. `rest` is always index 0.
LABELS: list[str] = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
]

#: Convenience constant: the 12 expression labels (everything but `rest`).
EXPRESSION_LABELS: list[str] = [label for label in LABELS if label != "rest"]

#: Set form of :data:`LABELS`, for O(1) membership checks.
LABEL_SET: frozenset[str] = frozenset(LABELS)

#: Number of states (`rest` + 12 expressions).
NUM_LABELS: int = len(LABELS)

#: Sydney five-branch regions, kept here so scale modules share one spelling.
SYDNEY_BRANCHES: list[str] = [
    "temporal",
    "zygomatic",
    "buccal",
    "marginal_mandibular",
    "cervical",
]

#: Scale identifiers used by :class:`fp.core.models.ScaleScore`.
SCALES: list[str] = ["HB", "Sunnybrook", "Sydney"]
SCALE_SET: frozenset[str] = frozenset(SCALES)

#: Confidence levels used by item/scale/case level outputs.
CONFIDENCE_LEVELS: list[str] = ["high", "moderate", "low"]
CONFIDENCE_SET: frozenset[str] = frozenset(CONFIDENCE_LEVELS)


def is_valid_label(label: str) -> bool:
    """Return True if *label* is one of the 13 canonical state labels."""
    return label in LABEL_SET


__all__ = [
    "LABELS",
    "EXPRESSION_LABELS",
    "LABEL_SET",
    "NUM_LABELS",
    "SYDNEY_BRANCHES",
    "SCALES",
    "SCALE_SET",
    "CONFIDENCE_LEVELS",
    "CONFIDENCE_SET",
    "is_valid_label",
]
