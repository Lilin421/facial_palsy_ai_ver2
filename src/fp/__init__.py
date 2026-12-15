"""fp — facial-nerve (面神经) AI automatic scoring pipeline.

Top-level package. Shared contracts live in :mod:`fp.core`; the pipeline
stages (ingest / segment / measure / vlm / scales / pipeline) are added by the
other T2–T7 modules.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
