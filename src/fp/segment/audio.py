"""Optional audio-activity prior for T3 temporal localisation (FR-03 / FR-04).

Audio is only a **prior**, never a label source: the doctor's commands help
decide whether a quiet interval is really rest and whether a candidate attempt
overlaps speech, but the segment labels themselves come from the visual
branch (or from an explicit manual override).

Implementation notes / limitations:

* stdlib ``wave`` only — a WAV file (16 kHz+ recommended) is parsed;
  compressed containers (mp4/aac) are ignored gracefully and the segmenter
  continues visual-only, matching FR-03 "无音频视频不报错".
* No ASR, no speaker diarisation, no model download here.  The T5/T7 stages
  can replace this with a real command timeline later.
"""

from __future__ import annotations

import sys
import wave
from array import array
from dataclasses import dataclass, field

from ._util import clamp01

__all__ = ["AudioActivity", "load_audio_activity"]

#: Full-scale value used to normalise integer PCM samples per sample width.
_FULL_SCALE = {1: 128.0, 2: 32768.0, 4: 2147483648.0}


@dataclass
class AudioActivity:
    """Normalised short-window RMS envelope of the audio track."""

    times: list[float] = field(default_factory=list)
    levels: list[float] = field(default_factory=list)
    duration_sec: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    window_sec: float = 0.25

    def level_in(self, start_sec: float, end_sec: float) -> float | None:
        """Mean normalised level of windows whose centre falls in the interval.

        Returns ``None`` when the interval lies completely outside the parsed
        audio (e.g. the WAV is shorter than the video), so callers can treat
        "unknown audio" differently from "silence" (``0.0``).
        """
        if end_sec <= start_sec or not self.times:
            return None
        total = 0.0
        count = 0
        for time_sec, level in zip(self.times, self.levels):
            if start_sec - 1e-9 <= time_sec <= end_sec + 1e-9:
                total += level
                count += 1
        if count:
            return clamp01(total / float(count))
        half_window = self.window_sec / 2.0
        if end_sec <= self.times[0] - half_window:
            return None
        if start_sec >= self.times[-1] + half_window:
            return None
        return 0.0


def _read_pcm(wave_file: wave.Wave_read) -> tuple[list[float], int, int, int] | None:
    """Read a WAV file into a normalised mono sample list, or ``None``."""
    try:
        channels = wave_file.getnchannels()
        sample_width = wave_file.getsampwidth()
        sample_rate = wave_file.getframerate()
        frame_count = wave_file.getnframes()
        raw = wave_file.readframes(frame_count)
    except (OSError, EOFError, wave.Error, ValueError):
        return None
    if channels <= 0 or sample_rate <= 0 or sample_width not in _FULL_SCALE or not raw:
        return None
    code = {1: "B", 2: "h", 4: "i"}[sample_width]
    samples = array(code)
    usable = len(raw) - (len(raw) % sample_width)
    if usable <= 0:
        return None
    samples.frombytes(raw[:usable])
    full_scale = _FULL_SCALE[sample_width]
    if sample_width > 1:
        if sys.byteorder == "big":  # WAV is little-endian
            samples.byteswap()
        values = [float(sample) for sample in samples]
    else:
        # 8-bit WAV is unsigned with a 128 offset.
        values = [float(sample) - 128.0 for sample in samples]
    return values, sample_width, sample_rate, channels


def load_audio_activity(
    audio_path: str | None, window_sec: float = 0.25
) -> AudioActivity | None:
    """Load the RMS envelope of *audio_path*.

    Returns ``None`` for missing/unreadable/non-WAV input instead of raising:
    FR-03 requires the pipeline to keep working without audio.
    """
    if not audio_path:
        return None
    try:
        with wave.open(str(audio_path), "rb") as wave_file:
            parsed = _read_pcm(wave_file)
    except (OSError, EOFError, wave.Error, ValueError):
        return None
    if parsed is None:
        return None
    values, sample_width, sample_rate, channels = parsed
    sample_count = len(values) // channels
    if sample_count <= 0:
        return None
    if channels > 1:
        mono = [
            sum(values[index * channels : (index + 1) * channels]) / float(channels)
            for index in range(sample_count)
        ]
    else:
        mono = values[:sample_count]

    window_samples = max(1, int(round(float(window_sec) * sample_rate)))
    levels: list[float] = []
    times: list[float] = []
    # Normalise by the PCM full scale so RMS lands in ``[0, 1]``.
    scale = _FULL_SCALE[sample_width]
    for offset in range(0, sample_count, window_samples):
        chunk = mono[offset : offset + window_samples]
        if not chunk:
            continue
        rms = (sum(sample * sample for sample in chunk) / len(chunk)) ** 0.5
        levels.append(rms / scale)
        times.append(min((offset + len(chunk) / 2.0) / sample_rate, sample_count / sample_rate))
    peak = max(levels) if levels else 0.0
    if peak > 1e-6:
        levels = [clamp01(level / peak) for level in levels]
    else:
        levels = [0.0 for _ in levels]
    return AudioActivity(
        times=times,
        levels=levels,
        duration_sec=sample_count / float(sample_rate),
        sample_rate=sample_rate,
        channels=channels,
        window_sec=float(window_sec),
    )
