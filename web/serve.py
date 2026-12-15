#!/usr/bin/env python3
"""Static server for the facial-palsy review station (stdlib only, no dependencies).

    python web/serve.py            # http://127.0.0.1:8080/
    python web/serve.py --port 8081

Serves the static page from ``web/`` and maps ``/outputs/...`` onto the repository
``outputs/`` folder so evidence keyframes written by the pipeline load without
copying them into ``web/``. Paths are resolved and confined, so URL traversal cannot
escape the repo root.

Also exposes the agent review gate:

* ``GET  /api/agent/manifests`` - list ``outputs/agent/*/manifest.json``
* ``GET  /api/agent/manifest?path=...`` - one manifest with clip/keyframe URLs
* ``POST /api/agent/review`` - edit/reject/approve (writes the manifest)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

WEB_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WEB_ROOT.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fp.agent.review import (  # noqa: E402
    ReviewError,
    approve_manifest,
    edit_candidate,
    load_manifest,
    reject_candidate,
    save_manifest,
)

#: URL prefixes served straight from ``web/``.
WEB_PREFIXES = ("/data/", "/screenshots/")
#: URL prefixes served from the repository root (pipeline artefacts).
REPO_PREFIXES = ("/outputs/",)
#: Explicit web assets for the agent review page.
AGENT_WEB_ASSETS = (
    "/agent-review.html",
    "/agent-review.css",
    "/agent-review.js",
    "/agent-flow.html",
    "/agent-flow.css",
    "/agent-flow.js",
)
#: Agent review manifests live under this repository-relative directory.
AGENT_ROOT = (REPO_ROOT / "outputs" / "agent").resolve()

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def _resolve(url_path: str) -> tuple[Path, Path] | None:
    """Return ``(base, file)`` for a request path, or None when out of scope."""
    if url_path in ("/", "/index.html"):
        return WEB_ROOT, WEB_ROOT / "index.html"
    if url_path in ("/styles.css", "/app.js", "/serve.py") or url_path in AGENT_WEB_ASSETS:
        return WEB_ROOT, WEB_ROOT / url_path.lstrip("/")
    for prefix in WEB_PREFIXES:
        if url_path.startswith(prefix):
            return WEB_ROOT, WEB_ROOT / url_path.lstrip("/")
    for prefix in REPO_PREFIXES:
        if url_path.startswith(prefix):
            return REPO_ROOT, REPO_ROOT / url_path.lstrip("/")
    return None


def _artifact_url(raw: object) -> str | None:
    """Map an artifact path in a manifest to a ``/outputs/...`` URL."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    else:
        path = path.resolve()
    try:
        relative = path.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return None
    return "/" + relative.as_posix()


def _manifest_payload(manifest_path: Path) -> dict:
    manifest = load_manifest(manifest_path)
    payload = manifest.to_dict()
    payload["manifest_path"] = str(manifest_path.relative_to(REPO_ROOT).as_posix())
    for candidate in payload.get("candidates", []):
        candidate["clip_url"] = _artifact_url(candidate.get("clip_path"))
        candidate["keyframe_urls"] = [
            url for url in (_artifact_url(item) for item in candidate.get("keyframes", [])) if url
        ]
    return payload


def _list_agent_manifests() -> list[dict]:
    if not AGENT_ROOT.is_dir():
        return []
    records = []
    for path in sorted(AGENT_ROOT.glob("*/manifest.json")):
        try:
            manifest = load_manifest(path)
        except Exception:  # noqa: BLE001 - one bad manifest must not hide the rest
            continue
        records.append(
            {
                "video_id": path.parent.name,
                "manifest_path": str(path.relative_to(REPO_ROOT).as_posix()),
                "status": manifest.status,
                "reviewer": manifest.reviewer,
                "candidates": len(manifest.candidates),
                "video": manifest.video,
            }
        )
    return records


def _load_json(path: Path) -> object | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _artifact_path(path: Path) -> str:
    try:
        return "/" + path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return ""


def _safe_run_dir(raw: str) -> Path | None:
    run_id = raw.strip()
    if not run_id or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id) or run_id in {".", ".."}:
        return None
    candidate = (AGENT_ROOT / run_id).resolve()
    try:
        candidate.relative_to(AGENT_ROOT)
    except ValueError:
        return None
    return candidate if candidate.is_dir() else None


def _workflow_for(run_dir: Path) -> dict:
    """Load workflow.json or synthesize a minimal one for older runs."""
    flow = _load_json(run_dir / "workflow.json")
    if isinstance(flow, dict):
        return flow
    manifest = _load_json(run_dir / "manifest.json")
    report = _load_json(run_dir / "report.json")
    candidates = len(manifest.get("candidates", [])) if isinstance(manifest, dict) else 0
    status = str(manifest.get("status", "unknown")) if isinstance(manifest, dict) else "unknown"
    stages = [
        {"id": "clipping", "label": "Clipping", "status": "done", "detail": f"{candidates} candidate(s)"},
        {"id": "review", "label": "Human clip review", "status": "done" if status == "approved" else "pending", "detail": status},
    ]
    if isinstance(report, dict):
        stages.append({"id": "analysis", "label": "Analysis", "status": "done", "detail": "report present"})
        stages.append({"id": "report", "label": "Deterministic report", "status": "done", "detail": ""})
    return {
        "run_id": run_dir.name,
        "video": (manifest or {}).get("video", ""),
        "status": "analyzed" if isinstance(report, dict) else status,
        "stages": stages,
        "tokens": {},
        "timing": {},
        "artifacts": {},
        "scores": (report or {}).get("scores", {}) if isinstance(report, dict) else {},
        "flow_url": f"/agent-flow.html?run={run_dir.name}",
        "review_url": f"/agent-review.html?run={_artifact_path(run_dir / 'manifest.json').lstrip('/')}",
    }


def _run_summary(run_dir: Path) -> dict:
    flow = _workflow_for(run_dir)
    report = _load_json(run_dir / "report.json")
    manifest = _load_json(run_dir / "manifest.json")
    scores = flow.get("scores") or ((report or {}).get("scores", {}) if isinstance(report, dict) else {})
    compact_scores = {
        name: {"total": value.get("total"), "synkinesis_total": value.get("synkinesis_total")}
        for name, value in scores.items()
        if isinstance(value, dict)
    }
    candidates = len((manifest or {}).get("candidates", [])) if isinstance(manifest, dict) else 0
    return {
        "run_id": run_dir.name,
        "status": flow.get("status", "unknown"),
        "video": flow.get("video", ""),
        "candidates": candidates,
        "scores": compact_scores,
        "tokens": flow.get("tokens", {}),
        "has_report": (run_dir / "report.json").is_file(),
        "has_workflow": (run_dir / "workflow.json").is_file(),
        "updated_at": flow.get("updated_at", ""),
    }


def _list_agent_runs() -> list[dict]:
    if not AGENT_ROOT.is_dir():
        return []
    runs = []
    for manifest_path in sorted(AGENT_ROOT.glob("*/manifest.json")):
        try:
            runs.append(_run_summary(manifest_path.parent))
        except Exception:  # noqa: BLE001 - one bad run must not hide the rest
            continue
    return sorted(runs, key=lambda item: item.get("updated_at") or "", reverse=True)


def _run_payload(run_dir: Path) -> dict:
    flow = _workflow_for(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = _manifest_payload(manifest_path) if manifest_path.is_file() else None
    if manifest is not None and "status" in manifest:
        for stage in flow.get("stages", []):
            if stage.get("id") == "review":
                stage["status"] = "done" if manifest.get("status") == "approved" else "pending"
                stage["detail"] = f"manifest: {manifest.get('status')}"
    report = _load_json(run_dir / "report.json")
    critic = _load_json(run_dir / "critic_summary.json")
    cross = _load_json(run_dir / "cross_check.json")
    analyses = _load_json(run_dir / "analyses.json")
    precision = _load_json(run_dir / "precision_run.json")
    artifacts = {
        "report_md": _artifact_path(run_dir / "report.md") if (run_dir / "report.md").is_file() else "",
        "report_json": _artifact_path(run_dir / "report.json") if (run_dir / "report.json").is_file() else "",
        "analyses": _artifact_path(run_dir / "analyses.json") if (run_dir / "analyses.json").is_file() else "",
        "critic": _artifact_path(run_dir / "critic_summary.json") if (run_dir / "critic_summary.json").is_file() else "",
        "cross_check": _artifact_path(run_dir / "cross_check.json") if (run_dir / "cross_check.json").is_file() else "",
        "model_inputs": _artifact_path(run_dir / "model_inputs.json") if (run_dir / "model_inputs.json").is_file() else "",
    }
    return {
        "run_id": run_dir.name,
        "workflow": flow,
        "manifest": manifest,
        "report": report,
        "critic": critic,
        "cross_check": cross,
        "analyses": analyses,
        "precision": precision,
        "artifacts": artifacts,
        "review_url": f"/agent-review.html?run={_artifact_path(manifest_path).lstrip('/')}" if manifest_path.is_file() else "",
    }


def _sync_review_stage(run_dir: Path, manifest: object) -> None:
    flow_path = run_dir / "workflow.json"
    flow = _load_json(flow_path)
    if not isinstance(flow, dict) or not hasattr(manifest, "status"):
        return
    approved = getattr(manifest, "status", "") == "approved"
    for stage in flow.get("stages", []):
        if stage.get("id") == "review":
            stage["status"] = "done" if approved else "pending"
            stage["detail"] = f"approved by {getattr(manifest, 'reviewer', '') or 'unknown'}" if approved else "manifest edited; re-approve required"
    if not approved:
        flow["status"] = "pending_review"
    elif flow.get("status") in {"pending_review", "prepared", "preparing"}:
        flow["status"] = "reviewed"
    flow["updated_at"] = datetime.now(timezone.utc).isoformat()
    flow_path.write_text(json.dumps(flow, ensure_ascii=False, indent=2), encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "facial-palsy-serve/1.0"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlsplit(self.path)
        if parsed.path == "/api/agent/manifests":
            self._send_json(HTTPStatus.OK, {"manifests": _list_agent_manifests()})
            return
        if parsed.path == "/api/agent/runs":
            self._send_json(HTTPStatus.OK, {"runs": _list_agent_runs()})
            return
        if parsed.path == "/api/agent/run":
            params = parse_qs(parsed.query)
            run_id = (params.get("run") or [""])[0]
            run_dir = _safe_run_dir(run_id)
            if run_dir is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run not found"})
                return
            try:
                self._send_json(HTTPStatus.OK, _run_payload(run_dir))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        if parsed.path == "/api/agent/manifest":
            raw = unquote(parsed.query.replace("path=", "", 1)) if parsed.query else ""
            path = Path(raw)
            if not path.is_absolute():
                path = (REPO_ROOT / path).resolve()
            try:
                path.relative_to(AGENT_ROOT)
            except ValueError:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "manifest outside outputs/agent"})
                return
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "manifest not found"})
                return
            try:
                self._send_json(HTTPStatus.OK, _manifest_payload(path))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._serve(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._serve(send_body=False)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if urlsplit(self.path).path != "/api/agent/review":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
            return
        if not isinstance(body, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return

        raw_path = body.get("manifest_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "manifest_path is required"})
            return
        path = Path(raw_path)
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        try:
            path.relative_to(AGENT_ROOT)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "manifest outside outputs/agent"})
            return
        if not path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "manifest not found"})
            return

        action = str(body.get("action", "")).strip().lower()
        try:
            manifest = load_manifest(path)
            if action == "approve":
                reviewer = str(body.get("reviewer", "")).strip()
                if not reviewer:
                    raise ReviewError("reviewer is required to approve")
                manifest = approve_manifest(manifest, reviewer)
            elif action == "edit":
                candidate_id = str(body.get("candidate_id", "")).strip()
                if not candidate_id:
                    raise ReviewError("candidate_id is required")
                manifest = edit_candidate(
                    manifest,
                    candidate_id,
                    label=body.get("label"),
                    start_sec=body.get("start_sec"),
                    end_sec=body.get("end_sec"),
                    notes=body.get("notes"),
                )
            elif action == "reject":
                candidate_id = str(body.get("candidate_id", "")).strip()
                if not candidate_id:
                    raise ReviewError("candidate_id is required")
                manifest = reject_candidate(
                    manifest, candidate_id, notes=body.get("notes")
                )
            else:
                raise ReviewError(f"unknown review action: {action!r}")
            save_manifest(manifest, path)
            try:
                _sync_review_stage(path.parent, manifest)
            except OSError:
                pass
        except (ReviewError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, _manifest_payload(path))

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve(self, *, send_body: bool) -> None:
        url_path = unquote(urlsplit(self.path).path)
        target = _resolve(url_path)
        if target is None:
            self._send_text(HTTPStatus.NOT_FOUND, "not found\n")
            return
        base, file_path = target
        try:
            resolved = file_path.resolve(strict=True)
        except (FileNotFoundError, OSError):
            self._send_text(HTTPStatus.NOT_FOUND, "not found\n")
            return
        if not resolved.is_relative_to(base.resolve()) or not resolved.is_file():
            self._send_text(HTTPStatus.NOT_FOUND, "not found\n")
            return

        body = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES.get(resolved.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if send_body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_text(self, status: HTTPStatus, message: str) -> None:
        body = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[serve] " + fmt % args + "\n")


def main(argv: list[str] | None = None) -> int:
    # Windows consoles often default to a legacy code page; repository paths may
    # contain non-ASCII characters, so never let a log line crash the server.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

    parser = argparse.ArgumentParser(description="Serve the facial-palsy review station.")
    parser.add_argument("--host", default=os.environ.get("FP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FP_PORT", "8080")))
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Facial-palsy review station: {url}")
    print(f"  web root : {WEB_ROOT}")
    print(f"  repo root: {REPO_ROOT}  (evidence via /outputs/...)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
