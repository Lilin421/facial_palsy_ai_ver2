"""Small JSON helpers shared by the whole pipeline.

`dump_json` / `load_json` understand nested dataclasses (including lists and
dicts containing dataclasses), :class:`pathlib.Path` values, enums and the
usual JSON scalar types, so every module can persist its own models without
writing custom encoders.

`load_json` returns plain Python objects (dict / list / scalars); use
``<Model>.from_dict``-free reconstruction is intentionally out of scope — the
plain dict is the stable contract between stages.
"""

from __future__ import annotations

import json
import numbers
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

__all__ = ["to_jsonable", "dump_json", "load_json"]


def to_jsonable(obj: Any) -> Any:
    """Recursively convert *obj* into JSON-serialisable builtins.

    - dataclass instances become ``{field_name: ...}``
    - ``Path`` becomes ``str``
    - ``Enum`` becomes its ``.value``
    - tuples / sets become lists
    - dict keys become strings
    - numpy / other real numbers become ``int`` / ``float``

    Unknown objects raise ``TypeError`` (fail loudly instead of silently
    producing lossy output).
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Enum):
        return to_jsonable(obj.value)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            field_.name: to_jsonable(getattr(obj, field_.name))
            for field_ in fields(obj)
        }
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in obj]
    # Optional duck-typing so measurement modules can hand over numpy scalars /
    # arrays without importing numpy here (fp.core stays stdlib-only).
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return to_jsonable(tolist())
        except Exception:  # noqa: BLE001 - fall through to the clear TypeError
            pass
    raise TypeError(
        f"Object of type {type(obj).__name__!r} is not JSON serialisable: {obj!r}"
    )


def dump_json(obj: Any, path: str | Path, *, indent: int = 2) -> Path:
    """Serialise *obj* to JSON at *path* and return the resolved path.

    Parent directories are created automatically. ``Path`` values inside
    *obj* are written as plain strings so the output is portable.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(obj)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")
    return target


def load_json(path: str | Path) -> Any:
    """Read and parse JSON from *path*.

    Returns the parsed value (usually a ``dict``); nested objects stay plain
    dicts / lists. Raises ``FileNotFoundError`` when the file is missing.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)
