"""Segment normalisation, merging and final invariants for T3.

Every path that produces segments (automatic detection or clinician-provided
``manual_segments``) goes through :func:`finalize_segments`, which guarantees
the FR-04/FR-05 invariants downstream stages rely on:

* labels are one of the 13 canonical states (``fp.core.labels.LABELS``);
* segments are sorted by start time and **never overlap**;
* time ranges are finite, non-empty and inside the video duration;
* ``confidence`` / ``quality`` are clamped to ``[0, 1]`` and ``source`` is one
  of ``audio / visual / fusion / manual``;
* ``attempt_index`` counts attempts per expression label from 0, in
  chronological order (``rest`` always uses 0);
* ``segment_id`` is deterministic (``seg-<ordinal>-<label>``), so re-running
  the same input yields the same ids.
"""

from __future__ import annotations

import math

from ..core.labels import LABEL_SET
from ..core.models import Segment
from ._util import clamp01

__all__ = [
    "SOURCES",
    "coerce_manual_segment",
    "finalize_segments",
    "merge_auto_with_manual",
    "normalize_segments",
    "subtract_intervals",
]

#: Allowed ``Segment.source`` values (docs/04 shared contract).
SOURCES: frozenset[str] = frozenset({"audio", "visual", "fusion", "manual"})

DEFAULT_SOURCE = "manual"
DEFAULT_CONFIDENCE = 0.85

Interval = tuple[float, float]


def _finite_number(value: object, name: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"segment {name} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"segment {name} must be finite, got {value!r}")
    return number


def coerce_manual_segment(raw: object) -> Segment:
    """Convert a clinician/UI-provided segment into a :class:`Segment`.

    Accepted forms:

    * a :class:`fp.core.models.Segment` (copied, mutable fields normalised);
    * a dict with ``label``, ``start_sec``/``start``, ``end_sec``/``end`` and
      optional ``confidence`` / ``source`` / ``quality``;
    * a tuple/list ``(label, start_sec, end_sec[, confidence[, source]])``.

    Unknown labels raise ``ValueError`` (a typo must not silently become a
    random state); time ranges are checked by the caller.
    """
    if isinstance(raw, Segment):
        label = raw.label
        start = raw.start_sec
        end = raw.end_sec
        confidence = raw.confidence
        source = raw.source
        quality = raw.quality
    elif isinstance(raw, dict):
        label = raw.get("label")
        start = raw.get("start_sec", raw.get("start"))
        end = raw.get("end_sec", raw.get("end"))
        confidence = raw.get("confidence", DEFAULT_CONFIDENCE)
        source = raw.get("source", DEFAULT_SOURCE)
        quality = raw.get("quality", 1.0)
        if label is None or start is None or end is None:
            raise ValueError(
                "manual segment dict needs 'label', 'start_sec' and 'end_sec', "
                f"got {sorted(raw)!r}"
            )
    elif isinstance(raw, (tuple, list)) and 3 <= len(raw) <= 5:
        label = raw[0]
        start = raw[1]
        end = raw[2]
        confidence = raw[3] if len(raw) >= 4 else DEFAULT_CONFIDENCE
        source = raw[4] if len(raw) >= 5 else DEFAULT_SOURCE
        quality = 1.0
    else:
        raise TypeError(
            "manual segments must be Segment / dict / (label, start, end) tuple, "
            f"got {type(raw).__name__!r}"
        )

    if not isinstance(label, str) or label not in LABEL_SET:
        raise ValueError(
            f"invalid segment label {label!r}; expected one of {sorted(LABEL_SET)!r}"
        )
    source_value = source if isinstance(source, str) and source in SOURCES else DEFAULT_SOURCE
    return Segment(
        segment_id="",
        label=label,
        start_sec=_finite_number(start, "start_sec"),
        end_sec=_finite_number(end, "end_sec"),
        confidence=clamp01(_finite_number(confidence, "confidence")),
        source=source_value,
        attempt_index=0,
        quality=clamp01(_finite_number(quality, "quality")),
    )


def _clamp_time_to_duration(
    segment: Segment, duration_sec: float | None
) -> Segment | None:
    start = segment.start_sec
    end = segment.end_sec
    if start > end:
        start, end = end, start
    start = max(0.0, start)
    if duration_sec is not None and duration_sec > 0:
        end = min(end, float(duration_sec))
    if end - start <= 1e-9:
        return None
    segment.start_sec = start
    segment.end_sec = end
    return segment


def finalize_segments(
    segments: list[Segment],
    *,
    duration_sec: float | None = None,
    min_duration_sec: float = 1e-3,
) -> list[Segment]:
    """Apply the FR-04/FR-05 invariants and (re)assign ids / attempt indices."""
    cleaned: list[Segment] = []
    for segment in segments:
        if segment.label not in LABEL_SET:
            raise ValueError(
                f"invalid segment label {segment.label!r}; "
                f"expected one of {sorted(LABEL_SET)!r}"
            )
        candidate = _clamp_time_to_duration(segment, duration_sec)
        if candidate is None:
            continue
        if candidate.end_sec - candidate.start_sec < min_duration_sec - 1e-12:
            continue
        source = candidate.source if candidate.source in SOURCES else "visual"
        cleaned.append(
            Segment(
                segment_id="",
                label=candidate.label,
                start_sec=candidate.start_sec,
                end_sec=candidate.end_sec,
                confidence=clamp01(candidate.confidence),
                source=source,
                attempt_index=0,
                quality=clamp01(candidate.quality),
            )
        )

    cleaned.sort(key=lambda seg: (seg.start_sec, seg.end_sec))

    ordered: list[Segment] = []
    for segment in cleaned:
        if ordered and segment.start_sec < ordered[-1].end_sec - 1e-9:
            # Earlier segment wins; trim the later one.  Manual segments have
            # already been de-overlapped, so this is a safety net.
            segment.start_sec = ordered[-1].end_sec
        if segment.end_sec - segment.start_sec < min_duration_sec - 1e-12:
            continue
        ordered.append(segment)

    attempt_counters: dict[str, int] = {}
    for ordinal, segment in enumerate(ordered):
        if segment.label == "rest":
            segment.attempt_index = 0
        else:
            attempt = attempt_counters.get(segment.label, 0)
            segment.attempt_index = attempt
            attempt_counters[segment.label] = attempt + 1
        segment.segment_id = f"seg-{ordinal:03d}-{segment.label}"
    return ordered


def normalize_segments(
    segments: list[object] | None,
    *,
    duration_sec: float | None = None,
    min_duration_sec: float = 1e-3,
) -> list[Segment]:
    """Normalise clinician-provided segments into the shared contract.

    Fixes reversed/clamped ranges, drops empty ranges, resolves overlaps
    (earlier segment wins) and merges same-label overlapping/touching
    segments, then re-derives ``attempt_index`` and ids.  A manual
    ``attempt_index`` is intentionally **recomputed** from chronological order
    so ids/attempts stay consistent after the merge.
    """
    if not segments:
        return []
    prepared: list[Segment] = []
    for raw in segments:
        segment = coerce_manual_segment(raw)
        clamped = _clamp_time_to_duration(segment, duration_sec)
        if clamped is None:
            continue
        if clamped.end_sec - clamped.start_sec < min_duration_sec - 1e-12:
            continue
        prepared.append(clamped)
    prepared.sort(key=lambda seg: (seg.start_sec, seg.end_sec))

    merged: list[Segment] = []
    for segment in prepared:
        if not merged:
            merged.append(segment)
            continue
        previous = merged[-1]
        if (
            segment.label == previous.label
            and segment.start_sec <= previous.end_sec + 1e-9
        ):
            previous.end_sec = max(previous.end_sec, segment.end_sec)
            previous.confidence = max(previous.confidence, segment.confidence)
            previous.quality = max(previous.quality, segment.quality)
            continue
        if segment.start_sec < previous.end_sec - 1e-9:
            segment.start_sec = previous.end_sec
        if segment.end_sec - segment.start_sec < min_duration_sec - 1e-12:
            continue
        merged.append(segment)
    return finalize_segments(
        merged, duration_sec=duration_sec, min_duration_sec=min_duration_sec
    )


def subtract_intervals(
    start_sec: float, end_sec: float, blocked: list[Interval]
) -> list[Interval]:
    """Return ``[start, end]`` minus every interval in *blocked*."""
    pieces: list[Interval] = [(start_sec, end_sec)]
    for block_start, block_end in blocked:
        if block_end <= block_start:
            continue
        remaining: list[Interval] = []
        for piece_start, piece_end in pieces:
            if block_end <= piece_start or block_start >= piece_end:
                remaining.append((piece_start, piece_end))
                continue
            if piece_start < block_start:
                remaining.append((piece_start, block_start))
            if block_end < piece_end:
                remaining.append((block_end, piece_end))
        pieces = remaining
        if not pieces:
            break
    return pieces


def merge_auto_with_manual(
    manual: list[Segment],
    auto: list[Segment],
    *,
    duration_sec: float | None = None,
    min_keep_sec: float = 0.25,
    min_duration_sec: float = 1e-3,
) -> list[Segment]:
    """Merge resolved manual segments with automatic detection.

    Manual segments are authoritative: automatic segments keep only the time
    pieces not covered by a manual segment (split, trimmed, or dropped), and
    the surviving automatic pieces are marked ``source="fusion"`` with a small
    confidence penalty because they are the result of combining both sources.
    """
    if not manual:
        return finalize_segments(
            auto, duration_sec=duration_sec, min_duration_sec=min_duration_sec
        )
    if not auto:
        return finalize_segments(
            manual, duration_sec=duration_sec, min_duration_sec=min_duration_sec
        )
    blocked: list[Interval] = [(seg.start_sec, seg.end_sec) for seg in manual]
    kept: list[Segment] = []
    for segment in auto:
        for piece_start, piece_end in subtract_intervals(
            segment.start_sec, segment.end_sec, blocked
        ):
            if piece_end - piece_start < min_keep_sec - 1e-12:
                continue
            kept.append(
                Segment(
                    segment_id="",
                    label=segment.label,
                    start_sec=piece_start,
                    end_sec=piece_end,
                    confidence=clamp01(segment.confidence * 0.85),
                    source="fusion",
                    attempt_index=0,
                    quality=clamp01(segment.quality),
                )
            )
    return finalize_segments(
        list(manual) + kept,
        duration_sec=duration_sec,
        min_duration_sec=min_duration_sec,
    )
