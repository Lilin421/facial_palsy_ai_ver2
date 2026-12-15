"""Command line for the facial-palsy agent.

Typical flow::

    python -m fp.agent prepare --video data/video/mock_video.mp4 --out outputs/agent
    python -m fp.agent review --manifest outputs/agent/mock_video/manifest.json --list
    python -m fp.agent review --manifest ... --approve --reviewer "Dr X"
    python -m fp.agent analyze --manifest ... --vlm mock

One-shot demo (skips the human gate; never for clinical use)::

    python -m fp.agent run --video data/video/mock_video.mp4 --out outputs/agent \
        --asr-python <venv>/Scripts/python.exe --asr-model tiny.en --auto-approve
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fp.core.jsonio import dump_json

from .aggregate import aggregate_analyses
from .analyze import analyze_candidates
from .config import AgentConfig
from .doctor import run_doctor
from .orchestrator import (
    analyze,
    auto_approve_for_demo,
    load_analyses,
    prepare,
    render_report_markdown,
    run_dir_for,
)
from .review import (
    ReviewError,
    approve_manifest,
    edit_candidate,
    format_table,
    load_manifest,
    reject_candidate,
    save_manifest,
)

SCALES = ("HB", "Sunnybrook", "Sydney")


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass


def _config_from_args(args: argparse.Namespace) -> AgentConfig:
    return AgentConfig(
        video=args.video or AgentConfig.video,
        out_dir=args.out or AgentConfig.out_dir,
        landmarker_path=args.landmarker or AgentConfig.landmarker_path,
        asr_python=args.asr_python if args.asr_python is not None else os.environ.get("FP_ASR_PYTHON", ""),
        asr_model=args.asr_model or AgentConfig.asr_model,
        vlm_mode=args.vlm,
        vlm_base_url=args.base_url,
        vlm_model=args.model,
        vlm_api_key=args.api_key,
        fps=args.fps,
        max_workers=args.workers,
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video", default=None, help="input video (default: config video)")
    parser.add_argument("--out", default="outputs/agent", help="output root")
    parser.add_argument("--landmarker", default=None, help="face_landmarker.task path")
    parser.add_argument("--asr-python", default=None, help="Python with faster-whisper (env FP_ASR_PYTHON)")
    parser.add_argument("--asr-model", default=None, help="faster-whisper model name (e.g. tiny.en)")
    parser.add_argument("--fps", type=float, default=10.0, help="landmark sampling rate")
    parser.add_argument("--workers", type=int, default=4, help="parallel VLM analyses")
    parser.add_argument("--vlm", choices=("mock", "openai_compat"), default="mock")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--api-key", default="EMPTY")


def _summary(manifest) -> dict:
    return {
        "video": manifest.video,
        "duration_sec": manifest.duration_sec,
        "status": manifest.status,
        "candidates": len(manifest.candidates),
        "actions": [c.action for c in manifest.candidates],
        "clips": [c.clip_path for c in manifest.candidates if c.clip_path],
        "diagnostics": manifest.notes,
    }


def _cmd_prepare(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    manifest = prepare(cfg.video, config=cfg, out_dir=cfg.out_dir)
    print(json.dumps(_summary(manifest), ensure_ascii=False, indent=2))
    print(f"\nManifest: {Path(cfg.out_dir) / Path(cfg.video).stem / 'manifest.json'}")
    print("Next: review candidates, then `python -m fp.agent review ... --approve --reviewer NAME`.")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    changed = False
    if args.edit:
        manifest = edit_candidate(
            manifest,
            args.edit,
            label=args.label,
            start_sec=args.start,
            end_sec=args.end,
            notes=args.note,
        )
        changed = True
    if args.reject:
        manifest = reject_candidate(manifest, args.reject, notes=args.note)
        changed = True
    if args.approve:
        if not args.reviewer:
            raise ReviewError("--approve requires --reviewer")
        manifest = approve_manifest(manifest, args.reviewer)
        changed = True
    if changed:
        save_manifest(manifest, args.manifest)
    print(format_table(manifest))
    if changed:
        print(f"\nSaved: {args.manifest}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    manifest = load_manifest(args.manifest)
    run_dir = Path(args.manifest).parent
    report = analyze(manifest, config=cfg, run_dir=run_dir)
    print(json.dumps(
        {
            "video": report.video,
            "confidence": report.confidence,
            "scores": {
                key: {
                    "total": (score.total if score is not None else None),
                    "synkinesis_total": (score.synkinesis_total if score is not None else None),
                }
                for key, score in report.scores.items()
            },
            "isolated_abnormality": report.consistency.get("isolated_abnormality"),
            "report": str(run_dir / "report.md"),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    run_dir = Path(args.manifest).parent
    analyses = load_analyses(run_dir)
    report = aggregate_analyses(analyses, video=manifest.video)
    dump_json(report, run_dir / "report.json")
    (run_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    print(f"Wrote {run_dir / 'report.md'}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    checks = run_doctor(
        _config_from_args(args),
        base_url=args.base_url if args.check_endpoint else None,
    )
    for check in checks:
        print(f"[{check.status.upper():4s}] {check.name:18s} {check.detail}")
    return 0 if all(check.status != "fail" for check in checks) else 1


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    manifest = prepare(cfg.video, config=cfg, out_dir=cfg.out_dir)
    run_dir = run_dir_for(cfg.video, cfg.out_dir)
    if not args.auto_approve:
        print(json.dumps(_summary(manifest), ensure_ascii=False, indent=2))
        print(f"\nStopped at human review gate. Manifest: {run_dir / 'manifest.json'}")
        return 0
    manifest = auto_approve_for_demo(manifest, reviewer="auto-demo")
    save_manifest(manifest, run_dir / "manifest.json")
    report = analyze(manifest, config=cfg, run_dir=run_dir)
    print(json.dumps(
        {
            "video": report.video,
            "status": "reported",
            "candidates": len(manifest.candidates),
            "scores": {
                key: {
                    "total": (score.total if score is not None else None),
                    "synkinesis_total": (score.synkinesis_total if score is not None else None),
                }
                for key, score in report.scores.items()
            },
            "report": str(run_dir / "report.md"),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fp.agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="audio + MediaPipe + clips -> review manifest")
    _add_common(p)
    p.set_defaults(func=_cmd_prepare)

    p = sub.add_parser("review", help="list/edit/reject/approve a manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--list", action="store_true", help="list candidates (default)")
    p.add_argument("--approve", action="store_true")
    p.add_argument("--reviewer", default=None)
    p.add_argument("--edit", default=None, metavar="CANDIDATE_ID")
    p.add_argument("--label", default=None)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--reject", default=None, metavar="CANDIDATE_ID")
    p.add_argument("--note", default=None)
    p.set_defaults(func=_cmd_review)

    p = sub.add_parser("analyze", help="run approved clips through the VLM and score")
    p.add_argument("--manifest", required=True)
    _add_common(p)
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("report", help="rebuild report from existing analyses")
    p.add_argument("--manifest", required=True)
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("run", help="prepare (+ optional auto-approve) and analyze")
    _add_common(p)
    p.add_argument("--auto-approve", action="store_true", help="demo only: skip human review")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("doctor", help="check ffmpeg/model/ASR/skills/endpoint")
    _add_common(p)
    p.add_argument("--check-endpoint", action="store_true", help="probe the vLLM /v1/models endpoint")
    p.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001 - clean CLI error
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
