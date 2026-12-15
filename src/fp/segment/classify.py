"""Heuristic attempt classification for T3 (first-pass, no VLM / no MediaPipe).

The detector finds *when* an expression attempt happens (activation energy
above the rest baseline); this module guesses *which* of the 12 expressions it
is.  Two families need disambiguation after scoring:

* ``gentle_eye_closure`` vs ``forced_eye_closure`` — closure strength / effort
  cues (cheek raise, brow lower);
* ``gentle_smile`` vs ``big_smile`` — visible teeth / mouth opening.

Everything is a documented heuristic: the classifier returns a score in
``[0, 1]`` and the caller falls back to the expected exam order when the score
is below ``SegmentationConfig.min_attempt_score`` (e.g. image-only frames with
no cues at all).  A low-confidence label is still emitted — an expression
attempt must never be dropped just because its amplitude is small
(requirements 4.3: "先判断有没有尝试，再判断做得好不好").
"""

from __future__ import annotations

from ..core.labels import EXPRESSION_LABELS, LABEL_SET
from ._util import clamp01

__all__ = [
    "CUE_WEIGHTS",
    "classify_attempt",
    "count_peaks",
]

#: Per-label cue weights used to score one attempt window.  ``rest`` is never
#: classified from cues (rest is the absence of activation).
CUE_WEIGHTS: dict[str, dict[str, float]] = {
    "raise_eyebrows": {"brow_raise": 1.0},
    "gentle_eye_closure": {"eye_closure": 1.0},
    "forced_eye_closure": {"eye_closure": 1.0, "cheek_raise": 0.5},
    "repeated_blinking": {"blink": 1.0},
    "gentle_smile": {"smile": 1.0},
    "big_smile": {"smile": 1.0, "teeth": 0.5},
    "puff_cheeks": {"cheek_puff": 1.0},
    "nose_wrinkle": {"nose_wrinkle": 1.0},
    "raise_upper_lip": {"upper_lip_raise": 1.0, "teeth": 0.3},
    "depress_lower_lip": {"lower_lip_depress": 1.0},
    "platysma": {"neck_tension": 1.0},
    "lip_pucker": {"lip_pucker": 1.0},
}

_SMILE_FAMILY = frozenset({"gentle_smile", "big_smile"})
_EYE_FAMILY = frozenset({"gentle_eye_closure", "forced_eye_closure"})
_BLINK_LABEL = "repeated_blinking"

#: Minimum peak count within one 5 s span for "repeated blinking" (FR 4.3).
_BLINK_COUNT_THRESHOLD = 3


def count_peaks(
    values: list[float],
    threshold: float,
    times: list[float] | None = None,
    min_gap_sec: float = 0.0,
) -> int:
    """Count local maxima of *values* at or above *threshold*.

    :param times: optional sample timestamps; used to suppress peaks closer
        than *min_gap_sec* (a plateau counts once, the higher sample wins).
    """
    if not values:
        return 0
    peaks: list[int] = []
    size = len(values)
    for index, value in enumerate(values):
        if value < threshold:
            continue
        # Strict rise + non-strict fall: a flat plateau counts exactly once.
        if index > 0 and value <= values[index - 1]:
            continue
        if index + 1 < size and value < values[index + 1]:
            continue
        if (
            peaks
            and times is not None
            and times[index] - times[peaks[-1]] < min_gap_sec
        ):
            if value > values[peaks[-1]]:
                peaks[-1] = index
            continue
        peaks.append(index)
    return len(peaks)


def classify_attempt(
    stats: dict[str, float], blink_count: int, duration_sec: float = 0.0
) -> tuple[str | None, float]:
    """Return ``(label, score)`` for one attempt window.

    *stats* holds positive peak cue deviations from the rest baseline (keyed
    by :data:`fp.segment.features.CUE_NAMES`).  ``label`` is ``None`` when no
    cue has any signal; the caller then uses the expected-order fallback.
    """
    if not stats and blink_count < _BLINK_COUNT_THRESHOLD:
        return None, 0.0
    del duration_sec  # reserved for future duration priors
    scores: dict[str, float] = {}
    for label in EXPRESSION_LABELS:
        weights = CUE_WEIGHTS[label]
        total_weight = sum(weights.values())
        if total_weight <= 0:
            scores[label] = 0.0
            continue
        score = sum(
            weight * stats.get(cue, 0.0) for cue, weight in weights.items()
        ) / total_weight
        scores[label] = clamp01(score)

    # A genuine blink train (>=3 closures within the window) outranks a single
    # eye-closure peak even if the per-frame blink cue is weak.
    if blink_count >= _BLINK_COUNT_THRESHOLD:
        scores[_BLINK_LABEL] = max(scores.get(_BLINK_LABEL, 0.0), 0.9)

    best_label = max(scores, key=lambda label: scores[label])
    best_score = scores[best_label]
    if best_score <= 1e-9:
        return None, 0.0

    if best_label in _SMILE_FAMILY:
        # Teeth visibility / mouth opening separate big from gentle smiles
        # (requirements 4.3: "不露齿" -> gentle; "露齿" -> big).
        big = stats.get("teeth", 0.0) >= 0.35 or stats.get("mouth_open", 0.0) >= 0.55
        best_label = "big_smile" if big else "gentle_smile"
        best_score = max(best_score, scores.get(best_label, 0.0))
    elif best_label in _EYE_FAMILY:
        closure = stats.get("eye_closure", 0.0)
        effort = stats.get("cheek_raise", 0.0) >= 0.35 or stats.get("brow_lower", 0.0) >= 0.3
        best_label = (
            "forced_eye_closure"
            if closure >= 0.75 or (effort and closure >= 0.4)
            else "gentle_eye_closure"
        )
        best_score = max(best_score, scores.get(best_label, 0.0))

    if best_label not in LABEL_SET or best_label == "rest":
        return None, 0.0
    return best_label, clamp01(best_score)
