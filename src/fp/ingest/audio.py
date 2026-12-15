"""Optional audio extraction for the ingest stage (FR-03 input prep).

The audio branch of the pipeline is optional (spec 2.2: "no audio -> the
system still works visually"), so this module never makes video ingestion
fail.  ``extract_audio`` has three documented outcomes:

- returns ``pathlib.Path`` of the written 16 kHz mono WAV on success;
- returns ``None`` when the video has no audio track *or* ffmpeg is not
  installed (a graceful "no audio branch" signal for the caller);
- raises :class:`~fp.ingest.errors.AudioExtractionError` when ffmpeg exists and
  actually fails on a track we believe is present -- that is a real error the
  operator should see, not a silent degradation.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import probe
from .errors import AudioExtractionError, VideoNotFoundError

__all__ = ["extract_audio", "has_audio_stream"]

#: ffmpeg conversion timeout; generous for long clinical videos (spec: <= 5 min).
FFMPEG_TIMEOUT_SEC = 600.0

#: Internal audio format used by the ASR stage (16 kHz mono PCM WAV).
DEFAULT_SAMPLE_RATE = 16000


def has_audio_stream(path: str | Path) -> bool | None:
    """Return whether *path* contains an audio stream.

    ``None`` means "could not determine" (ffprobe missing or unparseable);
    callers should then try extraction and let ffmpeg decide.
    """
    source = Path(path)
    if not source.is_file():
        raise VideoNotFoundError(f"Video file not found: {source}")
    data = probe._ffprobe_json(source)
    if data is None:
        return None
    streams: Any = data.get("streams")
    if not isinstance(streams, list):
        return None
    return any(
        isinstance(stream, dict) and stream.get("codec_type") == "audio"
        for stream in streams
    )


def extract_audio(
    video_path: str | Path,
    out_wav: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    ffmpeg_bin: str | None = None,
) -> Path | None:
    """Transcode the first audio track of *video_path* into a mono WAV.

    Parameters
    ----------
    video_path:
        Input video; raises :class:`VideoNotFoundError` when missing.
    out_wav:
        Destination ``.wav`` path; parent directories are created.
    sample_rate:
        Output sample rate (default 16 kHz, enough for ASR per FR-03).
    ffmpeg_bin:
        Explicit ffmpeg executable (tests / non-PATH installs).  Defaults to
        ``shutil.which("ffmpeg")``.

    Returns
    -------
    pathlib.Path | None
        ``Path`` of the written WAV on success; ``None`` when the video has no
        audio track or ffmpeg is unavailable.

    Raises
    ------
    VideoNotFoundError
        *video_path* does not exist.
    AudioExtractionError
        ffmpeg failed, or produced no usable output file.
    """
    source = Path(video_path)
    if not source.is_file():
        raise VideoNotFoundError(f"Video file not found: {source}")

    if has_audio_stream(source) is False:
        return None  # nothing to extract -- expected for silent clips

    executable = ffmpeg_bin or shutil.which("ffmpeg")
    if executable is None:
        return None  # audio branch gracefully disabled

    destination = Path(out_wav)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AudioExtractionError(
            f"ffmpeg could not run for {source!s}: {exc}"
        ) from exc

    if completed.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 44:
        stderr_tail = (completed.stderr or "").strip().splitlines()[-3:]
        detail = " | ".join(stderr_tail) or "no stderr output"
        raise AudioExtractionError(
            f"ffmpeg failed to extract audio from {source!s} "
            f"(exit code {completed.returncode}): {detail}"
        )
    return destination
