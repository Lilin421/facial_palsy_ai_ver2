"""T5 VLM adapter: client protocol, mock / vLLM clients, prompts, JSON schema.

Quick start::

    from fp.core import AppConfig
    from fp.vlm import create_vlm_client, validate_vlm_output

    client = create_vlm_client(AppConfig())          # mock mode
    payload = client.score("HB", {"segments": [...]})
    validate_vlm_output(payload)                     # raises VLMSchemaError

Switch to a self-hosted vLLM endpoint with ``AppConfig(vlm_mode="openai_compat",
vlm_base_url="http://localhost:8000/v1")``; the client posts to
``{base_url}/chat/completions`` with ``prompts/hb.md`` (etc.) as the system
message. It never computes scale totals -- the deterministic rule engine (T6)
owns the arithmetic (D4/FR-11).
"""

from __future__ import annotations

from .client import (
    DEFAULT_MODEL,
    MOCK_SCENARIOS,
    MockVLMClient,
    OpenAICompatVLMClient,
    VLMClient,
    create_vlm_client,
)
from .errors import (
    VLMError,
    VLMInputError,
    VLMResponseError,
    VLMSchemaError,
    VLMTimeoutError,
)
from .prompts import (
    PROMPT_FILENAMES,
    PROMPT_SCALES,
    PROMPT_VERSION,
    load_prompt,
    prompt_hash,
    prompt_path,
    prompt_version,
    prompts_dir,
)
from .schema import (
    DERIVED_ITEM_IDS,
    ITEM_IDS,
    ITEM_SPECS,
    VLM_ITEM_IDS,
    ItemSpec,
    canonical_scale,
    get_item_spec,
    is_known_item_id,
    is_vlm_item_id,
    normalize_vlm_output,
    parse_vlm_json,
    to_scale_score,
    validate_vlm_output,
    vlm_item_ids,
)

__all__ = [
    # clients
    "DEFAULT_MODEL",
    "MOCK_SCENARIOS",
    "VLMClient",
    "MockVLMClient",
    "OpenAICompatVLMClient",
    "create_vlm_client",
    # errors
    "VLMError",
    "VLMTimeoutError",
    "VLMResponseError",
    "VLMSchemaError",
    "VLMInputError",
    # schema / contract
    "ITEM_IDS",
    "VLM_ITEM_IDS",
    "DERIVED_ITEM_IDS",
    "ITEM_SPECS",
    "ItemSpec",
    "canonical_scale",
    "vlm_item_ids",
    "is_known_item_id",
    "is_vlm_item_id",
    "get_item_spec",
    "parse_vlm_json",
    "normalize_vlm_output",
    "validate_vlm_output",
    "to_scale_score",
    # prompts
    "PROMPT_VERSION",
    "PROMPT_FILENAMES",
    "PROMPT_SCALES",
    "load_prompt",
    "prompt_hash",
    "prompt_path",
    "prompt_version",
    "prompts_dir",
]
