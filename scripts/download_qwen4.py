#!/usr/bin/env python3
"""Prepare the Qwen4-35B-A3B weights for offline / cloud-GPU inference.

This script is deliberately thin on purpose: it wraps
``huggingface_hub.snapshot_download`` with the arguments this project needs,
and it can run in ``--dry-run`` mode on a machine with **no internet access**
(this repo's Windows dev box), where it only reads ``deploy/model/model_manifest.json``
and reports what *would* happen.

Usage (from the repo root)::

    # safe everywhere, never touches the network
    python scripts/download_qwen4.py --dry-run

    # on a networked Linux GPU box / Windows machine
    export HF_ENDPOINT=https://hf-mirror.com          # bash
    $env:HF_ENDPOINT="https://hf-mirror.com"          # PowerShell
    python scripts/download_qwen4.py --repo Qwen/Qwen4-35B-A3B \\
        --local-dir /data/models/Qwen4-35B-A3B

Notes
-----
* No token is accepted as a CLI argument and no token is ever written to disk
  or printed. Authenticate once with ``hf auth login`` (or ``HF_TOKEN``) and let
  ``huggingface_hub`` reuse the cached credential.
* ``--dry-run`` never imports ``huggingface_hub``, so it works on an offline
  machine without the package installed.
* Re-running the same command resumes interrupted downloads: ``huggingface_hub``
  keeps ``*.incomplete`` files and continues from where it stopped.
* Only ``.safetensors`` / tokenizer / config files are requested by default; the
  repo's ``.git`` directory is never part of an HF snapshot.

Exit codes: 0 success, 1 runtime/verification error, 2 usage or manifest error,
3 not enough disk space, 130 interrupted (Ctrl-C).
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_LOCAL_DIR = "models/Qwen4-35B-A3B"
DEFAULT_MANIFEST = REPO_ROOT / "deploy" / "model" / "model_manifest.json"
DEFAULT_MAX_WORKERS = 8
DEFAULT_VARIANT = "auto"
GB = 1_000_000_000  # decimal GB; the manifest uses the same unit

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_DISK = 3
EXIT_INTERRUPTED = 130

KNOWN_ENDPOINTS = {
    "huggingface": "https://huggingface.co",
    "hf-mirror": "https://hf-mirror.com",
    "modelscope": "https://www.modelscope.cn",  # NOT a HF endpoint; kept as a reminder only
}


class ManifestError(RuntimeError):
    """The manifest is missing, unreadable, or does not describe this repo."""


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def human_bytes(num_bytes: float | None) -> str:
    """Render a byte count as a human readable string (decimal units)."""
    if num_bytes is None:
        return "unknown"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1000.0
    return f"{value:.1f} TB"  # pragma: no cover - unreachable


def human_gb(num_bytes: float | None) -> str:
    if num_bytes is None:
        return "unknown"
    return f"{num_bytes / GB:.1f} GB"


# --------------------------------------------------------------------------- #
# Manifest handling
# --------------------------------------------------------------------------- #
def load_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and minimally validate ``model_manifest.json``."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ManifestError(
            f"manifest not found: {manifest_path}\n"
            "Run this script from the repo root, or pass --manifest <path>."
        )
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {manifest_path}: {exc}") from exc
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON ({manifest_path}): {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestError(f"manifest root must be a JSON object: {manifest_path}")
    variants = manifest.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ManifestError(
            f"manifest has no non-empty 'variants' list: {manifest_path}"
        )
    return manifest


def resolve_variant_for_repo(repo_id: str) -> str:
    """Guess the manifest variant name from a repo id."""
    lowered = (repo_id or "").strip().lower()
    if "fp8" in lowered:
        return "fp8"
    if any(tag in lowered for tag in ("4bit", "int4", "awq", "gptq", "nf4", "bnb")):
        return "4bit"
    return "bf16"


def find_variant(
    manifest: dict[str, Any],
    repo_id: str,
    variant: str | None = DEFAULT_VARIANT,
) -> dict[str, Any]:
    """Return the manifest entry for ``repo_id`` / ``variant``.

    ``variant=None`` or ``"auto"`` infers the variant from the repo id suffix.
    """
    wanted = (variant or DEFAULT_VARIANT).strip().lower()
    auto = wanted in ("", "auto")
    if auto:
        wanted = resolve_variant_for_repo(repo_id)
    wanted_repo = (repo_id or "").strip().lower()
    candidates = [
        entry for entry in manifest.get("variants", []) if isinstance(entry, dict)
    ]
    # Exact repo match first, so an explicitly requested variant wins over
    # a different repo that happens to share the variant name.
    for entry in candidates:
        if str(entry.get("variant", "")).lower() != wanted:
            continue
        if str(entry.get("repo_id", "")).strip().lower() == wanted_repo:
            return entry
    # An explicitly requested --variant may point at an unlisted repo id
    # (e.g. a private mirror of the same weights). Auto-inference may not:
    # an unknown repo would silently borrow the wrong size estimate.
    if not auto:
        for entry in candidates:
            if str(entry.get("variant", "")).lower() == wanted:
                return entry
    available = ", ".join(
        f"{entry.get('variant')}={entry.get('repo_id')}" for entry in candidates
    )
    raise ManifestError(
        f"no manifest entry for repo {repo_id!r} (variant {wanted!r}).\n"
        f"available entries: {available or '<none>'}"
    )


def estimated_size_bytes(entry: dict[str, Any]) -> int | None:
    """Centre estimate for the download size of a manifest entry, in bytes."""
    value = entry.get("estimated_size_gb")
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    return int(float(value) * GB)


def upper_bound_size_bytes(entry: dict[str, Any]) -> int | None:
    """Conservative (upper range) estimate used for the disk check."""
    size_range = entry.get("estimated_size_gb_range")
    if isinstance(size_range, (list, tuple)) and len(size_range) == 2:
        try:
            return int(max(float(size_range[0]), float(size_range[1])) * GB)
        except (TypeError, ValueError):
            pass
    return estimated_size_bytes(entry)


def required_disk_bytes(entry: dict[str, Any], manifest: dict[str, Any]) -> int:
    """Upper-bound weights size plus the manifest's safety buffer, in bytes."""
    weights = upper_bound_size_bytes(entry) or estimated_size_bytes(entry) or 0
    buffer_gb = manifest.get("disk_buffer_gb", 20)
    try:
        buffer_bytes = max(int(float(buffer_gb)), 0) * GB
    except (TypeError, ValueError):
        buffer_bytes = 20 * GB
    return weights + buffer_bytes


# --------------------------------------------------------------------------- #
# Disk helpers
# --------------------------------------------------------------------------- #
def existing_ancestor(path: Path) -> Path:
    """Return the nearest existing ancestor of ``path`` (or ``path`` itself)."""
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return candidate
        candidate = parent
    return candidate


def disk_report(
    target: str | os.PathLike[str],
    required_bytes: int,
) -> dict[str, Any]:
    """Check free space on the volume that will hold ``target``."""
    target_path = Path(target)
    anchor = existing_ancestor(target_path)
    try:
        usage = shutil.disk_usage(str(anchor))
    except OSError as exc:
        raise RuntimeError(f"cannot inspect disk usage for {anchor}: {exc}") from exc
    return {
        "target": str(target_path),
        "checked_path": str(anchor),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "required_bytes": int(required_bytes),
        "ok": usage.free >= int(required_bytes),
    }


def disk_message(report: dict[str, Any]) -> str:
    lines = [
        f"  target volume : {report['checked_path']}",
        f"  free space    : {human_bytes(report['free_bytes'])}",
        f"  required      : {human_bytes(report['required_bytes'])} "
        f"(weights upper bound + safety buffer)",
    ]
    if report["ok"]:
        lines.append("  disk check    : OK")
    else:
        shortfall = report["required_bytes"] - report["free_bytes"]
        lines.append(
            f"  disk check    : FAIL - short by {human_bytes(shortfall)}; "
            "free the space or pass --local-dir on a bigger volume"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Argument handling
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="download_qwen4.py",
        description=(
            "Download Qwen4-35B-A3B weights via huggingface_hub.snapshot_download. "
            "Use --dry-run on machines without network access."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo id.")
    parser.add_argument(
        "--local-dir",
        default=DEFAULT_LOCAL_DIR,
        help="Directory that receives the snapshot (created if missing).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Branch, tag, or commit sha to pin (recommended for reproducibility).",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help=(
            "Hugging Face endpoint/mirror; exported as HF_ENDPOINT before download. "
            "Accepts a name from " + ", ".join(sorted(KNOWN_ENDPOINTS)) + " or a URL."
        ),
    )
    parser.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="GLOB",
        help=(
            "File glob(s) to download (repeatable, comma-separated values allowed). "
            "Defaults to the manifest's download_include list."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan (repo, target, sizes, disk, command) without network.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Parallel download workers passed to snapshot_download.",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        choices=["auto", "bf16", "fp8", "4bit"],
        help="Manifest variant to use for size estimates; auto = infer from --repo.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Path to model_manifest.json.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def normalize_endpoint(value: str | None) -> str | None:
    """Expand a short endpoint name to its URL; pass URLs through unchanged."""
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    named = KNOWN_ENDPOINTS.get(text.lower())
    if named:
        return named
    return text


def normalize_include_patterns(
    cli_values: Iterable[str] | None,
    entry: dict[str, Any],
) -> list[str]:
    """Merge ``--include`` values (or manifest defaults) into a clean list."""
    if cli_values:
        patterns: list[str] = []
        for value in cli_values:
            for part in str(value).split(","):
                part = part.strip()
                if part and part not in patterns:
                    patterns.append(part)
        if patterns:
            return patterns
    manifest_patterns = entry.get("download_include")
    if isinstance(manifest_patterns, list) and manifest_patterns:
        return [str(item) for item in manifest_patterns]
    return ["*.json", "*.safetensors", "*.safetensors.index.json"]


def resolve_local_dir(value: str) -> Path:
    return Path(value).expanduser().resolve()


# --------------------------------------------------------------------------- #
# Plan / command rendering
# --------------------------------------------------------------------------- #
def build_download_command(
    *,
    script_path: str,
    repo_id: str,
    local_dir: Path,
    revision: str | None,
    endpoint: str | None,
    include: Sequence[str],
    max_workers: int,
) -> str:
    """Human readable equivalent of the real run (for --dry-run output)."""
    parts = [
        f"HF_ENDPOINT={endpoint}" if endpoint else "HF_ENDPOINT=<unset, defaults to https://huggingface.co>",
        f"python {script_path}",
        f"--repo {repo_id}",
        f'--local-dir "{local_dir}"',
    ]
    if revision:
        parts.append(f"--revision {revision}")
    if endpoint:
        parts.append(f"--endpoint {endpoint}")
    if include:
        parts.append("--include " + ",".join(include))
    parts.append(f"--max-workers {max_workers}")
    return " ".join(parts)


def build_snapshot_kwargs(
    *,
    repo_id: str,
    local_dir: Path,
    revision: str | None,
    include: Sequence[str],
    max_workers: int,
) -> dict[str, Any]:
    """Keyword arguments for huggingface_hub.snapshot_download."""
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "allow_patterns": list(include),
        "max_workers": max_workers,
        # Explicitly never pass a token argument: huggingface_hub reuses
        # `hf auth login` / HF_TOKEN from its cache. Nothing is logged.
    }
    if revision:
        kwargs["revision"] = revision
    return kwargs


def _variant_banner(entry: dict[str, Any]) -> list[str]:
    size_range = entry.get("estimated_size_gb_range")
    range_text = ""
    if isinstance(size_range, (list, tuple)) and len(size_range) == 2:
        range_text = f" (range {size_range[0]}-{size_range[1]} GB)"
    estimate_flag = " [ESTIMATE, not measured]" if entry.get("size_is_estimate") else ""
    return [
        f"  variant       : {entry.get('variant')}  ({entry.get('weight_format', 'unknown format')})",
        f"  license       : {entry.get('license', 'UNKNOWN')}",
        f"  model         : {entry.get('display_name', '')}",
        f"  params        : {entry.get('total_params_b', '?')}B total / "
        f"{entry.get('active_params_b', '?')}B active",
        f"  modalities    : {', '.join(entry.get('modalities', [])) or 'unknown'}",
        f"  est. size     : {entry.get('estimated_size_gb', '?')} GB{range_text}{estimate_flag}",
        f"  min GPU VRAM  : {entry.get('min_gpu_vram_gb', '?')} GB (recommendation, verify on real clips)",
    ]


# --------------------------------------------------------------------------- #
# Verification after a real download
# --------------------------------------------------------------------------- #
def _match_patterns(names: Sequence[str], patterns: Iterable[str]) -> list[str]:
    """Return the patterns from ``patterns`` that match at least one file name."""
    missing: list[str] = []
    for pattern in patterns:
        if not any(fnmatch.fnmatch(name, pattern) for name in names):
            missing.append(pattern)
    return missing


def verify_downloaded_files(
    local_dir: Path,
    entry: dict[str, Any],
) -> dict[str, Any]:
    """Check that the required config/tokenizer/index files exist."""
    files = [path.name for path in local_dir.rglob("*") if path.is_file()]
    required = [str(item) for item in entry.get("required_files", [])]
    recommended = [str(item) for item in entry.get("recommended_files", [])]
    missing_required = _match_patterns(files, required)
    missing_recommended = _match_patterns(files, recommended)
    return {
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in local_dir.rglob("*") if path.is_file()),
        "missing_required": missing_required,
        "missing_recommended": missing_recommended,
        "ok": not missing_required,
    }


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_dry_run(
    args: argparse.Namespace,
    entry: dict[str, Any],
    manifest: dict[str, Any],
    script_path: str,
) -> int:
    """Print the plan without touching the network; always exit 0."""
    local_dir = resolve_local_dir(args.local_dir)
    include = normalize_include_patterns(args.include, entry)
    endpoint = normalize_endpoint(args.endpoint)
    estimate = estimated_size_bytes(entry)
    required = required_disk_bytes(entry, manifest)

    print("=" * 72)
    print("Qwen4 model download - DRY RUN (no network, nothing is downloaded)")
    print("=" * 72)
    print(f"  repo          : {args.repo}")
    print(f"  revision      : {args.revision or '<default branch> (pin a commit sha for reproducibility)'}")
    print(f"  local dir     : {local_dir}")
    print(f"  endpoint      : {endpoint or '<unset> -> https://huggingface.co'}")
    print(f"  max workers   : {args.max_workers}")
    print(f"  manifest      : {Path(args.manifest).resolve()}")
    print("-" * 72)
    for line in _variant_banner(entry):
        print(line)
    print(f"  centre est.   : {human_gb(estimate)}")
    print(f"  disk required : {human_gb(required)} (upper bound + "
          f"{manifest.get('disk_buffer_gb', 20)} GB buffer)")
    print("-" * 72)
    try:
        report = disk_report(local_dir, required)
    except RuntimeError as exc:  # pragma: no cover - only on exotic filesystems
        print(f"  disk check    : SKIPPED ({exc})")
    else:
        print(disk_message(report))
        if not report["ok"]:
            print("  NOTE          : dry run continues; the real run would refuse to download.")
    print("-" * 72)
    print("  files to download (allow_patterns):")
    for pattern in include:
        print(f"    - {pattern}")
    print("  '.git', README, and eval/example assets are never requested.")
    print("-" * 72)
    print("  command that would run:")
    command = build_download_command(
        script_path=script_path,
        repo_id=args.repo,
        local_dir=local_dir,
        revision=args.revision,
        endpoint=endpoint,
        include=include,
        max_workers=args.max_workers,
    )
    print(f"    {command}")
    print("  equivalent huggingface_hub CLI:")
    cli_parts = ["hf download", args.repo, "--local-dir", f'"{local_dir}"']
    if args.revision:
        cli_parts += ["--revision", args.revision]
    for pattern in include:
        cli_parts += ["--include", pattern]
    cli_parts += ["--max-workers", str(args.max_workers)]
    print(f"    {' '.join(cli_parts)}")
    print("-" * 72)
    if local_dir.exists() and any(local_dir.iterdir()):
        print(f"  note: {local_dir} already exists and is non-empty; the real run resumes/overwrites in place.")
    else:
        print(f"  note: {local_dir} will be created on the real run.")
    print("  dry run OK (exit 0). No network access was attempted.")
    return EXIT_OK


def _import_snapshot_download():
    """Import huggingface_hub lazily so --dry-run works fully offline."""
    try:
        hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:  # pragma: no cover - exercised via fakes in tests
        raise RuntimeError(
            "huggingface_hub is not installed; install it on the downloading machine "
            "with:  python -m pip install 'huggingface_hub>=0.26'  "
            "(use --dry-run on offline machines)."
        ) from exc
    snapshot_download = getattr(hub, "snapshot_download", None)
    if snapshot_download is None:
        raise RuntimeError(
            "installed huggingface_hub does not expose snapshot_download; upgrade it."
        )
    return snapshot_download


def _classify_download_error(exc: BaseException) -> str:
    """Map a download exception to actionable guidance."""
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    hints: list[str] = []
    if "401" in lowered or "unauthorized" in lowered or "authentication" in lowered:
        hints.append(
            "401 Unauthorized: run `hf auth login` (or set HF_TOKEN) on the machine "
            "doing the download. Never put the token in this script or in git."
        )
    if "403" in lowered or "forbidden" in lowered or "gated" in lowered:
        hints.append(
            "403 Forbidden: the repo may be gated - accept the license on its model "
            "page with the same account, or check that the token has read access."
        )
    if "no space" in lowered or "disk" in lowered or "errno 28" in lowered:
        hints.append(
            "Disk full: free space or choose --local-dir on a larger volume; the "
            "manifest's estimate is an upper bound."
        )
    if "404" in lowered or "not found" in lowered or "repository not found" in lowered:
        hints.append(
            "404: check --repo / --revision spelling, and whether --endpoint points "
            "at a mirror that has this repo."
        )
    if "xet" in lowered or "xet storage" in lowered or "cas" in lowered:
        hints.append(
            "Xet transfer failed: some mirrors do not support Xet. Retry with "
            "HF_HUB_DISABLE_XET=1 exported in the environment."
        )
    if "timeout" in lowered or "connection" in lowered or "ssl" in lowered or "proxy" in lowered:
        hints.append(
            "Network problem: check HF_ENDPOINT (mirror), proxy, and certificate "
            "settings; interrupted downloads resume when you re-run the command."
        )
    if not hints:
        hints.append(
            "Unexpected failure. Re-run the same command to resume; if it persists, "
            "retry with HF_HUB_DISABLE_XET=1 and check the endpoint's status."
        )
    return "\n  ".join([text] + hints)


def run_download(args: argparse.Namespace, entry: dict[str, Any], manifest: dict[str, Any]) -> int:
    """Real download path: checks, env setup, snapshot_download, verification."""
    local_dir = resolve_local_dir(args.local_dir)
    include = normalize_include_patterns(args.include, entry)
    endpoint = normalize_endpoint(args.endpoint)
    required = required_disk_bytes(entry, manifest)

    print("=" * 72)
    print("Qwen4 model download")
    print("=" * 72)
    print(f"  repo          : {args.repo}")
    print(f"  revision      : {args.revision or '<default branch>'}")
    print(f"  local dir     : {local_dir}")
    print(f"  endpoint      : {endpoint or '<unset> -> https://huggingface.co'}")
    print(f"  max workers   : {args.max_workers}")
    print("-" * 72)

    # 1) Disk check before touching the network.
    try:
        report = disk_report(local_dir, required)
    except RuntimeError as exc:
        print(f"  disk check    : SKIPPED ({exc})")
    else:
        print(disk_message(report))
        if not report["ok"]:
            print(
                "\nERROR: not enough free disk space for the estimated snapshot. "
                "Nothing was downloaded.",
                file=sys.stderr,
            )
            return EXIT_DISK

    # 2) Target directory: create it, report whether we resume into existing files.
    if local_dir.exists() and not local_dir.is_dir():
        print(f"ERROR: --local-dir exists but is not a directory: {local_dir}", file=sys.stderr)
        return EXIT_USAGE
    local_dir.mkdir(parents=True, exist_ok=True)
    existing_files = [path for path in local_dir.rglob("*") if path.is_file()]
    if existing_files:
        print(f"  existing files: {len(existing_files)} (re-running resumes missing files)")
    else:
        print("  existing files: 0 (fresh download)")

    # 3) Endpoint before importing huggingface_hub, which reads HF_ENDPOINT at call time.
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint

    try:
        snapshot_download = _import_snapshot_download()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    kwargs = build_snapshot_kwargs(
        repo_id=args.repo,
        local_dir=local_dir,
        revision=args.revision,
        include=include,
        max_workers=args.max_workers,
    )
    print("-" * 72)
    print("downloading (Ctrl-C is safe; re-run to resume)...")
    try:
        snapshot_download(**kwargs)
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BaseException as exc:  # noqa: BLE001 - CLI must report actionable guidance
        if isinstance(exc, (SystemExit, GeneratorExit)):
            raise
        print("\nDOWNLOAD FAILED:", file=sys.stderr)
        print(f"  {_classify_download_error(exc)}", file=sys.stderr)
        return EXIT_ERROR

    # 4) Post-download summary + required-file verification.
    result = verify_downloaded_files(local_dir, entry)
    print("-" * 72)
    print(f"  downloaded files : {result['file_count']}")
    print(f"  total size       : {human_bytes(result['total_bytes'])}")
    if result["missing_recommended"]:
        print(
            "  missing optional : " + ", ".join(result["missing_recommended"]),
        )
    if not result["ok"]:
        print(
            "  missing required : " + ", ".join(result["missing_required"]),
            file=sys.stderr,
        )
        print(
            "ERROR: snapshot is incomplete - required config/tokenizer/index files "
            "are missing. Re-run to resume, or check the repo's actual file listing.",
            file=sys.stderr,
        )
        return EXIT_ERROR
    print("  verification     : OK (config.json / tokenizer* / generation_config.json / *.safetensors.index.json)")
    print("=" * 72)
    print(
        "Next: record revision, measured size, and file sha256 values in "
        "deploy/model/model_manifest.json (see docs/06_model_download.md)."
    )
    return EXIT_OK


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _ensure_utf8_stdio() -> None:
    """Avoid UnicodeEncodeError when the repo path contains non-ASCII chars.

    Windows consoles default to a legacy code page that cannot encode CJK path
    components; the download itself is unaffected, only the printed report.
    """
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):  # pragma: no cover - exotic streams
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = parse_args(argv)
    if args.max_workers < 1:
        print("ERROR: --max-workers must be >= 1", file=sys.stderr)
        return EXIT_USAGE
    try:
        manifest = load_manifest(args.manifest)
        entry = find_variant(manifest, args.repo, args.variant)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE

    script_path = _display_script_path()
    if args.dry_run:
        return run_dry_run(args, entry, manifest, script_path)
    return run_download(args, entry, manifest)


def _display_script_path() -> str:
    """Short, copy-pasteable path for the printed command."""
    try:
        return str(Path(__file__).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(Path(__file__).resolve())


if __name__ == "__main__":
    sys.exit(main())
