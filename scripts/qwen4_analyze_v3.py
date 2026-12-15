"""Run Qwen4 per-expression analysis on the confirmed 13-clip manifest.

The user confirmed all 13 clips. This script:
1. preserves the pending manifest, then approves it (reviewer recorded);
2. analyses each clip in parallel with Qwen4-35B-A3B, attaching the VIDEO clip
   (8 fps) plus onset/peak/offset keyframes and the action skill/reference;
3. writes analyses, report.json/report.md, and an audit file with settings,
   per-call token usage and elapsed time.

    $env:DASHSCOPE_API_KEY = "..."
    python scripts/qwen4_analyze_v3.py --manifest outputs/agent/qwen4_review_v3/manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.analyze import OpenAICompatAnalyzer  # noqa: E402
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.orchestrator import analyze  # noqa: E402
from fp.agent.review import approve_manifest, load_manifest, save_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "outputs" / "agent" / "qwen4_review_v3" / "manifest.json"))
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--video-fps", type=float, default=8.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--reviewer", default="user (chat confirmation of 13 clips)")
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    run_dir = manifest_path.parent
    manifest = load_manifest(manifest_path)
    print(f"manifest: {manifest_path} ({len(manifest.candidates)} candidates, status={manifest.status})")

    if manifest.status == "pending_review":
        pending_copy = run_dir / "manifest.pending_review.json"
        if not pending_copy.exists():
            save_manifest(manifest, pending_copy)
        approve_manifest(manifest, args.reviewer)
        save_manifest(manifest, manifest_path)
        print(f"approved by: {args.reviewer}")
    elif manifest.status != "approved":
        print(f"error: unexpected manifest status {manifest.status!r}", file=sys.stderr)
        return 2

    cfg = AgentConfig(
        vlm_mode="openai_compat",
        vlm_base_url=args.base_url,
        vlm_model=args.model,
        vlm_api_key=key,
        max_workers=args.workers,
    )
    analyzer = OpenAICompatAnalyzer(
        cfg,
        base_url=args.base_url,
        model=args.model,
        api_key=key,
        timeout_sec=args.timeout,
        max_tokens=args.max_tokens,
        seed=0,
        max_images=6,
        image_base_dir=run_dir,
        include_video=True,
        video_fps=args.video_fps,
        reasoning_effort="none",
        retry_on_low_confidence=True,
    )

    started = time.time()
    try:
        report = analyze(manifest, config=cfg, run_dir=run_dir, analyzer=analyzer)
    finally:
        calls = list(analyzer.call_log)
        analyzer.close()
    elapsed = round(time.time() - started, 2)

    call_audit = []
    prompt_tokens = 0
    completion_tokens = 0
    video_tokens = 0
    for entry in calls:
        usage = entry.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("prompt_tokens_details") or {}
        video_tokens += int(details.get("video_tokens", 0) or 0)
        call_audit.append(entry)

    audit = {
        "manifest": str(manifest_path),
        "run_dir": str(run_dir),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_sec": elapsed,
        "workers": args.workers,
        "settings": {
            "base_url": args.base_url,
            "model": args.model,
            "video_fps": args.video_fps,
            "keyframes_per_clip": 3,
            "temperature": 0,
            "seed": 0,
            "max_tokens": args.max_tokens,
            "reasoning_effort": "none",
            "retry_on_low_confidence": True,
            "include_video": True,
        },
        "api_calls": len(calls),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "video_tokens": video_tokens,
        "calls": call_audit,
        "report_confidence": report.confidence,
        "scores": {
            key: {
                "total": (score.total if hasattr(score, "total") else None),
                "synkinesis_total": (score.synkinesis_total if hasattr(score, "synkinesis_total") else None),
                "confidence": (score.confidence if hasattr(score, "confidence") else None),
            }
            for key, score in (report.scores or {}).items()
        },
        "analysis_status": [
            {"action": item.action, "status": item.status, "confidence": item.confidence}
            for item in report.analyses
        ],
    }
    (run_dir / "analysis_run.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"analysed {len(report.analyses)} clips in {elapsed}s with {args.workers} workers")
    print(f"api calls: {len(calls)}; prompt tokens: {prompt_tokens}; completion: {completion_tokens}; video tokens: {video_tokens}")
    for item in report.analyses:
        print(f"  {item.action:22s} {item.status:15s} {item.confidence:8s} side={item.affected_side}")
    for name, score in (report.scores or {}).items():
        print(f"{name}: total={getattr(score, 'total', None)} synkinesis={getattr(score, 'synkinesis_total', None)} confidence={getattr(score, 'confidence', None)}")
    print(f"wrote {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
