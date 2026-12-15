"""Small numeric helpers shared by the T3 segmenter (stdlib only).

These are deliberately tiny and dependency-free so the segmenter also works in
an offline / no-numpy environment.
"""

from __future__ import annotations

import math

__all__ = [
    "clamp",
    "clamp01",
    "mean",
    "median_abs_deviation",
    "moving_average",
    "quantile",
]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp *value* into ``[low, high]`` (NaN maps to *low*)."""
    if not math.isfinite(value):
        return low
    if value < low:
        return low
    if value > high:
        return high
    return value


def clamp01(value: float) -> float:
    """Clamp *value* into ``[0.0, 1.0]``."""
    return clamp(value, 0.0, 1.0)


def mean(values: list[float], default: float = 0.0) -> float:
    """Arithmetic mean, or *default* for an empty list."""
    if not values:
        return default
    return float(sum(values)) / float(len(values))


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile of *values* (0 <= *q* <= 1)."""
    if not values:
        raise ValueError("quantile() of an empty sequence")
    q = clamp(q, 0.0, 1.0)
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low_index = int(math.floor(position))
    high_index = int(math.ceil(position))
    if low_index == high_index:
        return ordered[low_index]
    fraction = position - low_index
    return ordered[low_index] * (1.0 - fraction) + ordered[high_index] * fraction


def median_abs_deviation(values: list[float]) -> float:
    """Median absolute deviation from the median (raw, not scaled)."""
    if not values:
        return 0.0
    center = quantile(values, 0.5)
    return quantile([abs(v - center) for v in values], 0.5)


def moving_average(values: list[float], window: int) -> list[float]:
    """Centered moving average with edge-shrinking windows."""
    if not values:
        return []
    window = max(1, int(window))
    half = window // 2
    size = len(values)
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    smoothed: list[float] = []
    for index in range(size):
        low = max(0, index - half)
        high = min(size, index + half + 1)
        smoothed.append((prefix[high] - prefix[low]) / float(high - low))
    return smoothed
