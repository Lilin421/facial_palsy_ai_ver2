"""Exception types for the T2 ingest stage (FR-01 / FR-02).

The ingest layer must fail *loudly and specifically* (missing files, corrupt
containers) but degrade *gracefully* on optional capabilities (no audio track,
no face detector, ffmpeg absent).  These classes encode that split:

- :class:`VideoNotFoundError` -- the caller passed a path that does not exist;
  it also subclasses :class:`FileNotFoundError` so ordinary ``pathlib``-style
  handling keeps working.
- :class:`VideoProbeError` -- the file exists but neither ffprobe nor OpenCV
  could read it as a video.
- :class:`AudioExtractionError` -- ffmpeg failed while transcoding an existing
  audio track (a real error, not "video has no audio").
"""

from __future__ import annotations

__all__ = [
    "IngestError",
    "VideoNotFoundError",
    "VideoProbeError",
    "AudioExtractionError",
]


class IngestError(RuntimeError):
    """Base class for every recoverable/unrecoverable ingest failure."""


class VideoNotFoundError(FileNotFoundError, IngestError):
    """The requested input video path does not exist (or is not a file)."""


class VideoProbeError(IngestError):
    """The file exists but could not be decoded as a video."""


class AudioExtractionError(IngestError):
    """ffmpeg was available but audio extraction/transcoding failed."""
