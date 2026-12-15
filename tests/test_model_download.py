"""Tests for T8: Qwen4 download helper + model manifest.

Standard library only (``unittest``); **no network access and no weights are
downloaded**. The real ``huggingface_hub.snapshot_download`` is replaced with a
fake module injected into ``sys.modules``. Run from the repo root:

    py -m unittest discover -s tests -p "test_model_download.py" -v

Scratch files go below ``tests/_tmp_artifacts`` (workspace-local) because the
restricted Windows sandbox used for this project does not allow writes to
``tempfile``-created dirs.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "download_qwen4.py"
_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"

# Import scripts/download_qwen4.py as a module without installing anything.
_spec = importlib.util.spec_from_file_location("download_qwen4_under_test", _SCRIPT)
if _spec is None or _spec.loader is None:  # pragma: no cover - defensive
    raise ImportError(f"cannot load {_SCRIPT}")
dl = importlib.util.module_from_spec(_spec)
sys.modules["download_qwen4_under_test"] = dl
_spec.loader.exec_module(dl)

REQUIRED_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "model-00001-of-00001.safetensors",
]


# --------------------------------------------------------------------------- #
# Test helpers
# --------------------------------------------------------------------------- #
def run_main(argv: list[str]) -> tuple[int, str, str]:
    """Run dl.main(argv) while capturing stdout/stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = dl.main(argv)
    return code, out.getvalue(), err.getvalue()


def write_manifest(path: Path, payload: object) -> Path:
    path.write_text(
        payload if isinstance(payload, str) else json.dumps(payload),
        encoding="utf-8",
    )
    return path


def minimal_manifest(**entry_overrides: object) -> dict:
    entry: dict = {
        "variant": "bf16",
        "repo_id": "Qwen/Qwen4-35B-A3B",
        "display_name": "Qwen4-35B-A3B (BF16)",
        "license": "Apache-2.0",
        "weight_format": "safetensors (BF16)",
        "total_params_b": 35,
        "active_params_b": 3,
        "modalities": ["text", "image", "video"],
        "estimated_size_gb": 1,
        "estimated_size_gb_range": [1, 2],
        "size_is_estimate": True,
        "min_gpu_vram_gb": 80,
        "download_include": ["config.json", "*.safetensors", "*.safetensors.index.json"],
        "required_files": ["config.json", "*.safetensors.index.json"],
        "recommended_files": [],
    }
    entry.update(entry_overrides)
    return {
        "schema_version": 1,
        "default_variant": "bf16",
        "disk_buffer_gb": 1,
        "variants": [entry],
    }


def make_fake_hub(calls: list[dict], *, create_files: bool = True, error: BaseException | None = None):
    """Build a fake huggingface_hub module recording snapshot_download calls."""
    module = types.ModuleType("huggingface_hub")

    def fake_snapshot_download(**kwargs):
        calls.append({**kwargs, "hf_endpoint_at_call": os.environ.get("HF_ENDPOINT")})
        if error is not None:
            raise error
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        if create_files:
            for name in REQUIRED_FILES:
                target = local_dir / name
                target.write_bytes(b"x" * 8)
        return str(local_dir)

    module.snapshot_download = fake_snapshot_download
    return module


class ScratchTestCase(unittest.TestCase):
    def setUp(self) -> None:
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = _TMP_ROOT / f"model_download_{uuid.uuid4().hex}"
        self.workdir.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def write_required_files(self, local_dir: Path, *, omit: tuple[str, ...] = ()) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        for name in REQUIRED_FILES:
            if name in omit:
                continue
            (local_dir / name).write_bytes(b"x" * 8)


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
class ArgParsingTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = dl.parse_args([])
        self.assertEqual(args.repo, "Qwen/Qwen4-35B-A3B")
        self.assertEqual(args.local_dir, "models/Qwen4-35B-A3B")
        self.assertIsNone(args.revision)
        self.assertIsNone(args.endpoint)
        self.assertIsNone(args.include)
        self.assertFalse(args.dry_run)
        self.assertEqual(args.max_workers, 8)
        self.assertEqual(args.variant, "auto")
        self.assertTrue(str(args.manifest).endswith("model_manifest.json"))

    def test_all_flags(self) -> None:
        args = dl.parse_args(
            [
                "--repo",
                "Qwen/Qwen4-35B-A3B-FP8",
                "--local-dir",
                "/data/qwen4",
                "--revision",
                "abc123",
                "--endpoint",
                "https://hf-mirror.com",
                "--include",
                "config.json",
                "--include",
                "*.safetensors",
                "--dry-run",
                "--max-workers",
                "4",
                "--variant",
                "fp8",
                "--manifest",
                "custom.json",
            ]
        )
        self.assertEqual(args.repo, "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(args.local_dir, "/data/qwen4")
        self.assertEqual(args.revision, "abc123")
        self.assertEqual(args.endpoint, "https://hf-mirror.com")
        self.assertEqual(args.include, ["config.json", "*.safetensors"])
        self.assertTrue(args.dry_run)
        self.assertEqual(args.max_workers, 4)
        self.assertEqual(args.variant, "fp8")
        self.assertEqual(args.manifest, "custom.json")

    def test_invalid_variant_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            dl.parse_args(["--variant", "int2"])

    def test_invalid_max_workers_rejected_by_main(self) -> None:
        code, _, err = run_main(["--dry-run", "--max-workers", "0"])
        self.assertEqual(code, dl.EXIT_USAGE)
        self.assertIn("--max-workers", err)

    def test_normalize_endpoint(self) -> None:
        self.assertIsNone(dl.normalize_endpoint(None))
        self.assertIsNone(dl.normalize_endpoint("   "))
        self.assertEqual(dl.normalize_endpoint("hf-mirror"), "https://hf-mirror.com")
        self.assertEqual(
            dl.normalize_endpoint("https://mirror.example.org"),
            "https://mirror.example.org",
        )

    def test_normalize_include_patterns(self) -> None:
        entry = {"download_include": ["config.json", "*.safetensors"]}
        self.assertEqual(
            dl.normalize_include_patterns(None, entry),
            ["config.json", "*.safetensors"],
        )
        # comma-separated and repeated values are merged and de-duplicated
        self.assertEqual(
            dl.normalize_include_patterns(
                ["config.json, tokenizer.json", "config.json"], entry
            ),
            ["config.json", "tokenizer.json"],
        )
        self.assertEqual(
            dl.normalize_include_patterns([], {}),
            ["*.json", "*.safetensors", "*.safetensors.index.json"],
        )

    def test_resolve_local_dir_is_absolute(self) -> None:
        resolved = dl.resolve_local_dir("models/x")
        self.assertTrue(resolved.is_absolute())

    def test_build_snapshot_kwargs_has_no_token(self) -> None:
        kwargs = dl.build_snapshot_kwargs(
            repo_id="Qwen/Qwen4-35B-A3B",
            local_dir=Path("models/qwen4"),
            revision=None,
            include=["config.json"],
            max_workers=4,
        )
        self.assertNotIn("token", kwargs)
        self.assertNotIn("revision", kwargs)
        self.assertEqual(kwargs["repo_id"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(kwargs["allow_patterns"], ["config.json"])
        self.assertEqual(kwargs["max_workers"], 4)

    def test_build_snapshot_kwargs_with_revision(self) -> None:
        kwargs = dl.build_snapshot_kwargs(
            repo_id="r",
            local_dir=Path("d"),
            revision="abc123",
            include=["*.json"],
            max_workers=2,
        )
        self.assertEqual(kwargs["revision"], "abc123")

    def test_build_download_command_renders_flags(self) -> None:
        command = dl.build_download_command(
            script_path="scripts/download_qwen4.py",
            repo_id="Qwen/Qwen4-35B-A3B",
            local_dir=Path("/data/qwen4"),
            revision="abc123",
            endpoint="https://hf-mirror.com",
            include=["config.json"],
            max_workers=4,
        )
        self.assertIn("HF_ENDPOINT=https://hf-mirror.com", command)
        self.assertIn("--repo Qwen/Qwen4-35B-A3B", command)
        self.assertIn("--revision abc123", command)
        self.assertIn("--max-workers 4", command)
        self.assertIn("--include config.json", command)


# --------------------------------------------------------------------------- #
# Manifest handling
# --------------------------------------------------------------------------- #
class ManifestTests(ScratchTestCase):
    def test_repo_manifest_is_valid(self) -> None:
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertIn("bf16", manifest["default_variant"])
        repos = {entry["repo_id"] for entry in manifest["variants"]}
        self.assertEqual(
            repos,
            {"Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8"},
        )

    def test_repo_manifest_records_required_facts(self) -> None:
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        for entry in manifest["variants"]:
            self.assertEqual(entry["license"], "Apache-2.0")
            self.assertIn("video", entry["modalities"])
            self.assertTrue(entry["size_is_estimate"])
            self.assertGreater(entry["estimated_size_gb"], 0)
            self.assertIn("min_gpu_vram_gb", entry)
            required = " ".join(entry["required_files"])
            for needle in (
                "config.json",
                "tokenizer",
                "generation_config.json",
                "safetensors.index.json",
            ):
                self.assertIn(needle, required, f"{entry['variant']} missing {needle}")

    def test_bf16_fp8_and_4bit_estimates_are_ordered(self) -> None:
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        bf16 = dl.find_variant(manifest, "Qwen/Qwen4-35B-A3B", "bf16")
        fp8 = dl.find_variant(manifest, "Qwen/Qwen4-35B-A3B-FP8", "fp8")
        fourbit = dl.find_variant(manifest, "Qwen/Qwen4-35B-A3B", "4bit")
        self.assertGreater(bf16["estimated_size_gb"], fp8["estimated_size_gb"])
        self.assertGreater(fp8["estimated_size_gb"], fourbit["estimated_size_gb"])

    def test_variant_inference_from_repo(self) -> None:
        self.assertEqual(dl.resolve_variant_for_repo("Qwen/Qwen4-35B-A3B"), "bf16")
        self.assertEqual(dl.resolve_variant_for_repo("Qwen/Qwen4-35B-A3B-FP8"), "fp8")
        self.assertEqual(dl.resolve_variant_for_repo("Qwen/Qwen4-35B-A3B-AWQ"), "4bit")
        self.assertEqual(dl.resolve_variant_for_repo("Qwen/Qwen4-35B-A3B-GPTQ-Int4"), "4bit")

    def test_find_variant_auto(self) -> None:
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        fp8 = dl.find_variant(manifest, "Qwen/Qwen4-35B-A3B-FP8", "auto")
        self.assertEqual(fp8["variant"], "fp8")
        bf16 = dl.find_variant(manifest, "Qwen/Qwen4-35B-A3B", None)
        self.assertEqual(bf16["variant"], "bf16")

    def test_find_variant_unknown_repo_raises(self) -> None:
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        with self.assertRaises(dl.ManifestError):
            dl.find_variant(manifest, "someone/else", "auto")

    def test_explicit_variant_can_use_unlisted_repo(self) -> None:
        """An explicit --variant may point at a private mirror of the weights."""
        manifest = dl.load_manifest(dl.DEFAULT_MANIFEST)
        entry = dl.find_variant(manifest, "my-mirror/Qwen4-FP8-copy", "fp8")
        self.assertEqual(entry["variant"], "fp8")

    def test_load_manifest_missing_file(self) -> None:
        with self.assertRaises(dl.ManifestError) as ctx:
            dl.load_manifest(self.workdir / "nope.json")
        self.assertIn("manifest not found", str(ctx.exception))

    def test_load_manifest_invalid_json(self) -> None:
        path = write_manifest(self.workdir / "bad.json", "{not json")
        with self.assertRaises(dl.ManifestError) as ctx:
            dl.load_manifest(path)
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_load_manifest_without_variants(self) -> None:
        path = write_manifest(self.workdir / "empty.json", {"schema_version": 1})
        with self.assertRaises(dl.ManifestError) as ctx:
            dl.load_manifest(path)
        self.assertIn("variants", str(ctx.exception))

    def test_main_missing_manifest_exits_2(self) -> None:
        code, _, err = run_main(
            ["--dry-run", "--manifest", str(self.workdir / "missing.json")]
        )
        self.assertEqual(code, dl.EXIT_USAGE)
        self.assertIn("manifest not found", err)


# --------------------------------------------------------------------------- #
# Size / disk helpers
# --------------------------------------------------------------------------- #
class DiskTests(ScratchTestCase):
    def test_human_bytes(self) -> None:
        self.assertEqual(dl.human_bytes(0), "0 B")
        self.assertEqual(dl.human_bytes(999), "999 B")
        self.assertEqual(dl.human_bytes(1_000), "1.0 KB")
        self.assertEqual(dl.human_bytes(74 * dl.GB), "74.0 GB")
        self.assertEqual(dl.human_bytes(None), "unknown")

    def test_estimated_size_from_manifest_entry(self) -> None:
        entry = {"estimated_size_gb": 37}
        self.assertEqual(dl.estimated_size_bytes(entry), 37 * dl.GB)
        self.assertIsNone(dl.estimated_size_bytes({}))

    def test_upper_bound_uses_range_and_required_adds_buffer(self) -> None:
        entry = {"estimated_size_gb": 74, "estimated_size_gb_range": [70, 80]}
        manifest = {"disk_buffer_gb": 20}
        self.assertEqual(dl.upper_bound_size_bytes(entry), 80 * dl.GB)
        self.assertEqual(dl.required_disk_bytes(entry, manifest), 100 * dl.GB)

    def test_required_disk_bytes_defaults_buffer(self) -> None:
        entry = {"estimated_size_gb": 10}
        self.assertEqual(dl.required_disk_bytes(entry, {}), 30 * dl.GB)

    def test_disk_report_ok(self) -> None:
        report = dl.disk_report(self.workdir, required_bytes=1024)
        self.assertTrue(report["ok"])
        self.assertGreater(report["free_bytes"], 0)
        self.assertEqual(report["target"], str(self.workdir))

    def test_disk_report_fails_for_absurd_requirement(self) -> None:
        report = dl.disk_report(self.workdir, required_bytes=10**18)
        self.assertFalse(report["ok"])
        message = dl.disk_message(report)
        self.assertIn("FAIL", message)
        self.assertIn("short by", message)

    def test_existing_ancestor_falls_back_to_existing_parent(self) -> None:
        missing = self.workdir / "a" / "b" / "c"
        ancestor = dl.existing_ancestor(missing)
        self.assertEqual(ancestor, self.workdir)
        self.assertTrue(ancestor.exists())

    def test_disk_message_ok(self) -> None:
        report = dl.disk_report(self.workdir, required_bytes=1024)
        message = dl.disk_message(report)
        self.assertIn("OK", message)
        self.assertIn("free space", message)


# --------------------------------------------------------------------------- #
# Verification helper
# --------------------------------------------------------------------------- #
class VerificationTests(ScratchTestCase):
    def test_verify_ok_when_required_files_exist(self) -> None:
        self.write_required_files(self.workdir)
        result = dl.verify_downloaded_files(self.workdir, minimal_manifest()["variants"][0])
        self.assertTrue(result["ok"])
        self.assertEqual(result["file_count"], len(REQUIRED_FILES))
        self.assertEqual(result["missing_required"], [])

    def test_verify_reports_missing_required(self) -> None:
        self.write_required_files(self.workdir, omit=("model.safetensors.index.json",))
        result = dl.verify_downloaded_files(self.workdir, minimal_manifest()["variants"][0])
        self.assertFalse(result["ok"])
        self.assertIn("*.safetensors.index.json", result["missing_required"])


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
class DryRunTests(ScratchTestCase):
    def test_repo_dry_run_exit_0_and_reports_plan(self) -> None:
        local_dir = self.workdir / "qwen4"
        code, out, _ = run_main(["--dry-run", "--local-dir", str(local_dir)])
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("DRY RUN", out)
        self.assertIn("Qwen/Qwen4-35B-A3B", out)
        self.assertIn(str(local_dir), out)
        self.assertIn("ESTIMATE, not measured", out)
        self.assertIn("disk check", out)
        self.assertIn("command that would run", out)
        self.assertIn("No network access was attempted", out)
        # dry run must not create the target directory
        self.assertFalse(local_dir.exists())

    def test_dry_run_does_not_import_huggingface_hub(self) -> None:
        """A broken/absent huggingface_hub must not affect --dry-run."""
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            code, out, _ = run_main(
                ["--dry-run", "--local-dir", str(self.workdir / "qwen4")]
            )
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("DRY RUN", out)

    def test_dry_run_with_endpoint_and_revision(self) -> None:
        code, out, _ = run_main(
            [
                "--dry-run",
                "--local-dir",
                str(self.workdir / "qwen4"),
                "--endpoint",
                "hf-mirror",
                "--revision",
                "abc123",
            ]
        )
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("https://hf-mirror.com", out)
        self.assertIn("abc123", out)
        self.assertIn("--revision abc123", out)

    def test_dry_run_fp8_variant(self) -> None:
        code, out, _ = run_main(
            [
                "--dry-run",
                "--repo",
                "Qwen/Qwen4-35B-A3B-FP8",
                "--local-dir",
                str(self.workdir / "qwen4-fp8"),
            ]
        )
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("variant       : fp8", out)

    def test_dry_run_continues_when_disk_is_too_small(self) -> None:
        manifest = minimal_manifest()
        manifest["variants"][0]["estimated_size_gb_range"] = [10**9, 10**9]
        manifest["variants"][0]["estimated_size_gb"] = 10**9
        path = write_manifest(self.workdir / "huge.json", manifest)
        code, out, _ = run_main(
            [
                "--dry-run",
                "--manifest",
                str(path),
                "--local-dir",
                str(self.workdir / "qwen4"),
            ]
        )
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("FAIL", out)
        self.assertIn("dry run continues", out)

    def test_dry_run_notes_existing_directory(self) -> None:
        local_dir = self.workdir / "qwen4"
        local_dir.mkdir()
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        code, out, _ = run_main(["--dry-run", "--local-dir", str(local_dir)])
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("non-empty", out)

    def test_dry_run_only_downloads_required_patterns(self) -> None:
        code, out, _ = run_main(["--dry-run", "--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_OK)
        self.assertIn("*.safetensors", out)
        self.assertIn("config.json", out)
        self.assertNotIn(".git/", out)


# --------------------------------------------------------------------------- #
# Real download path (fake huggingface_hub, still no network)
# --------------------------------------------------------------------------- #
class DownloadTests(ScratchTestCase):
    def test_successful_download_summary_and_kwargs(self) -> None:
        local_dir = self.workdir / "qwen4"
        calls: list[dict] = []
        fake = make_fake_hub(calls, create_files=True)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}), mock.patch.dict(
            os.environ, {}, clear=False
        ):
            code, out, err = run_main(
                [
                    "--local-dir",
                    str(local_dir),
                    "--revision",
                    "abc123",
                    "--endpoint",
                    "https://hf-mirror.com",
                    "--max-workers",
                    "3",
                ]
            )
        self.assertEqual(code, dl.EXIT_OK, err)
        self.assertEqual(len(calls), 1, "snapshot_download must be called exactly once")
        call = calls[0]
        self.assertEqual(call["repo_id"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(call["local_dir"], str(local_dir))
        self.assertEqual(call["revision"], "abc123")
        self.assertEqual(call["max_workers"], 3)
        # token must never be passed/recorded by this script
        self.assertNotIn("token", call)
        # endpoint was exported before huggingface_hub was invoked
        self.assertEqual(call["hf_endpoint_at_call"], "https://hf-mirror.com")
        # required files were created by the fake and verified
        self.assertIn("verification     : OK", out)
        self.assertIn(f"downloaded files : {len(REQUIRED_FILES)}", out)
        self.assertIn("total size", out)

    def test_download_refuses_when_disk_too_small(self) -> None:
        manifest = minimal_manifest()
        manifest["variants"][0]["estimated_size_gb_range"] = [10**9, 10**9]
        manifest["variants"][0]["estimated_size_gb"] = 10**9
        path = write_manifest(self.workdir / "huge.json", manifest)
        calls: list[dict] = []
        fake = make_fake_hub(calls)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, out, err = run_main(
                [
                    "--manifest",
                    str(path),
                    "--local-dir",
                    str(self.workdir / "qwen4"),
                ]
            )
        self.assertEqual(code, dl.EXIT_DISK)
        self.assertIn("not enough free disk space", err)
        self.assertEqual(calls, [], "no download may start without disk space")

    def test_download_missing_huggingface_hub(self) -> None:
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("huggingface_hub is not installed", err)

    def test_download_reports_401_with_login_hint(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(calls, error=RuntimeError("401 Unauthorized"))
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("401", err)
        self.assertIn("hf auth login", err)

    def test_download_reports_disk_full(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(
            calls, error=OSError("No space left on device")
        )
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("Disk full", err)

    def test_download_reports_xet_hint(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(calls, error=RuntimeError("Xet Storage error while downloading"))
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("HF_HUB_DISABLE_XET=1", err)

    def test_download_interrupted_returns_130(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(calls, error=KeyboardInterrupt())
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_INTERRUPTED)
        self.assertIn("resume", err)

    def test_download_fails_when_required_files_missing(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(calls, create_files=False)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            code, _, err = run_main(["--local-dir", str(self.workdir / "qwen4")])
        self.assertEqual(code, dl.EXIT_ERROR)
        self.assertIn("missing required", err)
        self.assertIn("snapshot is incomplete", err)

    def test_download_uses_manifest_include_patterns(self) -> None:
        calls: list[dict] = []
        fake = make_fake_hub(calls)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            run_main(["--local-dir", str(self.workdir / "qwen4")])
        entry = dl.find_variant(
            dl.load_manifest(dl.DEFAULT_MANIFEST), "Qwen/Qwen4-35B-A3B"
        )
        self.assertEqual(calls[0]["allow_patterns"], entry["download_include"])


if __name__ == "__main__":
    unittest.main()
