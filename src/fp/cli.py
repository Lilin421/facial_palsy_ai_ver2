"""Command-line entry point for the T7 smoke pipeline.

Examples
--------
Mock mode (no GPU / no network)::

    python -m fp.cli run --video data/videos/case.mp4 --out outputs \
        --gt data/gt/case.json --vlm mock

Self-hosted vLLM mode::

    python -m fp.cli run --video data/videos/case.mp4 --out outputs \
        --vlm openai_compat --base-url http://127.0.0.1:8000/v1 \
        --model Qwen/Qwen4-35B-A3B
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fp.core.config import AppConfig
from fp.pipeline import run_case


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fp", description="Facial-palsy AI scoring pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one video through the pipeline")
    run.add_argument("--video", required=True, help="input video path")
    run.add_argument("--out", default="outputs", help="output root (default: outputs)")
    run.add_argument("--gt", default=None, help="optional ground-truth JSON path")
    run.add_argument(
        "--vlm",
        choices=("mock", "openai_compat"),
        default="mock",
        help="VLM backend (default: mock)",
    )
    run.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM base URL")
    run.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="served model name")
    run.add_argument(
        "--scenario",
        choices=("normal", "abnormal", "severe", "missing"),
        default=None,
        help="mock-only fixture scenario",
    )
    run.add_argument("--sample-fps", type=float, default=2.0, help="frames/sec for segmentation")
    run.add_argument("--max-frames", type=int, default=120, help="max sampled frames")
    run.add_argument(
        "--head-pose",
        action="store_true",
        help="enable MediaPipe head-pose QC (slower; off by default)",
    )
    return parser


def _summary(case, out_dir: Path) -> dict:
    scores = {
        score.scale: {
            "total": score.total,
            "confidence": score.confidence,
            "synkinesis_total": score.synkinesis_total,
        }
        for score in case.scores
    }
    return {
        "video_id": case.meta.video_id,
        "case_json": str((out_dir / case.meta.video_id / "case.json").resolve()),
        "model_version": case.model_version,
        "prompt_version": case.prompt_version,
        "segments": len(case.segments),
        "evidence": len(case.evidence),
        "scores": scores,
        "gt_comparisons": len(case.gt_comparisons),
    }


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may default to cp1252; paths can contain Chinese.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.error(f"unknown command: {args.command}")

    out_dir = Path(args.out)
    config = AppConfig(
        out_dir=str(out_dir),
        vlm_mode=args.vlm,
        vlm_base_url=args.base_url,
        vlm_model=args.model,
    )
    try:
        case = run_case(
            args.video,
            out_dir=out_dir,
            config=config,
            gt_path=args.gt,
            scenario=args.scenario,
            sample_fps=args.sample_fps,
            max_frames=args.max_frames,
            use_head_pose=args.head_pose,
        )
    except Exception as exc:  # CLI should show a clean error, not a traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(_summary(case, out_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
