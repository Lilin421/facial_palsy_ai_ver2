"""T3 — 13-class temporal localisation (rest + 12 expression attempts).

Public API (see docs/04_task_breakdown.md T3, docs/03_requirements_v0.3.md
FR-04/FR-05 and section 4.3):

* :func:`segment_video` — the pipeline entry point;
* :func:`detect_segments` — visual-only detection (no manual override);
* :func:`normalize_segments` — normalise clinician/UI-provided segments;
* :func:`merge_auto_with_manual` — make manual segments authoritative;
* :class:`SegmentationConfig` — heuristic thresholds;
* :func:`extract_frame_features` / :class:`FrameFeatures` — accepted frame
  input contract;
* :func:`load_audio_activity` — optional stdlib WAV audio prior.

The first version is heuristic by design (motion energy + expression cues +
expected action order).  It never downloads models or reads the network, runs
without audio, and does not depend on T4.
"""

from __future__ import annotations

from .audio import AudioActivity, load_audio_activity
from .classify import CUE_WEIGHTS, classify_attempt, count_peaks
from .detect import SegmentationConfig, detect_segments
from .features import CUE_NAMES, FrameFeatures, extract_frame_features
from .postprocess import (
    SOURCES,
    coerce_manual_segment,
    finalize_segments,
    merge_auto_with_manual,
    normalize_segments,
    subtract_intervals,
)
from .segmenter import segment_video

__all__ = [
    # API
    "segment_video",
    "detect_segments",
    "normalize_segments",
    "merge_auto_with_manual",
    "finalize_segments",
    "subtract_intervals",
    "coerce_manual_segment",
    # config / features
    "SegmentationConfig",
    "CUE_NAMES",
    "CUE_WEIGHTS",
    "FrameFeatures",
    "extract_frame_features",
    # classify helpers
    "classify_attempt",
    "count_peaks",
    # audio
    "AudioActivity",
    "load_audio_activity",
    # constants
    "SOURCES",
]
