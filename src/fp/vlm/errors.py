"""Exception hierarchy for the T5 VLM adapter.

All errors raised by :mod:`fp.vlm` derive from :class:`VLMError`, so callers
(the pipeline) can catch one base class while still telling transient
retryable failures (timeout / HTTP 5xx / bad JSON) apart from permanent ones
(missing keyframe file, unsupported scale, non-retryable HTTP 4xx).

Every error carries ``retryable`` so the client retry loop does not need to
know about individual error types:

- :class:`VLMTimeoutError`         -> retryable
- :class:`VLMResponseError`        -> retryable by default (bad JSON, 5xx)
- :class:`VLMSchemaError`          -> retryable (the model may fix the JSON)
- :class:`VLMInputError`           -> NOT retryable (bad local input)
"""

from __future__ import annotations

__all__ = [
    "VLMError",
    "VLMTimeoutError",
    "VLMResponseError",
    "VLMSchemaError",
    "VLMInputError",
]


class VLMError(Exception):
    """Base class for every VLM-adapter error."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class VLMTimeoutError(VLMError):
    """The inference endpoint did not answer within the configured timeout."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message, retryable=retryable)


class VLMResponseError(VLMError):
    """The endpoint answered, but the answer was unusable (HTTP / content)."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message, retryable=retryable)


class VLMSchemaError(VLMError):
    """Parsed JSON does not follow the VLM output contract (FR-09/10/11)."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message, retryable=retryable)


class VLMInputError(VLMError):
    """The caller supplied unusable input (bad scale, missing keyframe file)."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message, retryable=retryable)
