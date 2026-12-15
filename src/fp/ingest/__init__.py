"""T2 -- video ingest: metadata probing, frame sampling, QC, optional audio.

Convenience re-exports for the pipeline (T7)::

    from fp.ingest import probe_video, sample_frames, run_qc, extract_audio

Modules
-------
- :mod:`fp.ingest.probe` -- ``probe_video`` / ``sample_frames``
- :mod:`fp.ingest.qc` -- ``run_qc`` and the issue-token vocabulary
- :mod:`fp.ingest.audio` -- ``extract_audio`` (optional, never fatal)
- :mod:`fp.ingest.errors` -- clear exceptions for missing / bad inputs
"""

from __future__ import annotations

from .audio import extract_audio, has_audio_stream
from .errors import (
    AudioExtractionError,
    IngestError,
    VideoNotFoundError,
    VideoProbeError,
)
from .probe import probe_video, sample_frames
from .qc import run_qc

__all__ = [
    "probe_video",
    "sample_frames",
    "run_qc",
    "extract_audio",
    "has_audio_stream",
    "IngestError",
    "VideoNotFoundError",
    "VideoProbeError",
    "AudioExtractionError",
]
