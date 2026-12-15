"""T3 public API: locate ``rest`` + the 12 expression attempts in a video (FR-04).

Typical pipeline usage (T7)::

    from fp.segment import segment_video

    segments = segment_video(meta, frames, audio_path=..., manual_segments=None)

``frames`` is an optional ``list[(time_sec, frame)]`` where a frame is either a
dict of normalised expression cues or image-like data (see
:mod:`fp.segment.features`).  With neither frames nor manual segments the
result is an empty list; audio alone cannot localise expressions.
"""

from __future__ import annotations

from ..core.models import Segment, VideoMeta
from .audio import AudioActivity, load_audio_activity
from .detect import SegmentationConfig, detect_segments
from .postprocess import (
    finalize_segments,
    merge_auto_with_manual,
    normalize_segments,
)

__all__ = ["segment_video"]


def segment_video(
    meta: VideoMeta,
    frames: list[tuple[float, object]] | None = None,
    audio_path: str | None = None,
    manual_segments: list[object] | None = None,
    expected_labels: list[str] | tuple[str, ...] | None = None,
    config: SegmentationConfig | None = None,
) -> list[Segment]:
    """Return the 13-class segment timeline for one video.

    :param meta: shared :class:`~fp.core.models.VideoMeta` contract (duration
        is used to clip segments).
    :param frames: optional per-frame features/frames; ``None`` means no visual
        data was supplied.
    :param audio_path: optional WAV path used only as a confidence prior
        (unreadable/non-WAV input is ignored, FR-03).
    :param manual_segments: optional clinician/UI segments
        (:class:`Segment`, dict, or ``(label, start, end[, confidence[, source]])``
        tuples).  They are normalised, de-overlapped and made authoritative;
        automatic detection then fills only the uncovered time ranges.
    :param expected_labels: optional expected action order used as the label
        fallback (defaults to the canonical 12-expression order).  Only
        expression labels are accepted.
    :param config: optional :class:`~fp.segment.detect.SegmentationConfig`.

    The returned list is sorted by time, non-overlapping, contains only labels
    from :data:`fp.core.labels.LABELS`, and each expression has one
    ``attempt_index`` per occurrence (0, 1, ... chronological).
    """
    if not isinstance(meta, VideoMeta):
        raise TypeError("meta must be a fp.core.models.VideoMeta instance")
    config = config or SegmentationConfig()
    duration = float(meta.duration_sec) if meta.duration_sec else 0.0
    duration_arg = duration if duration > 0 else None

    audio: AudioActivity | None = None
    if audio_path:
        audio = load_audio_activity(audio_path)

    auto: list[Segment] = []
    if frames:
        auto = detect_segments(
            meta,
            frames,
            config=config,
            audio=audio,
            expected_labels=expected_labels,
        )

    if manual_segments is not None:
        manual = normalize_segments(
            manual_segments,
            duration_sec=duration_arg,
            min_duration_sec=config.min_attempt_sec / 2.0,
        )
        return merge_auto_with_manual(
            manual,
            auto,
            duration_sec=duration_arg,
            min_keep_sec=config.min_attempt_sec / 2.0,
            min_duration_sec=config.min_attempt_sec / 2.0,
        )

    if not auto:
        return []
    return finalize_segments(auto, duration_sec=duration_arg)
