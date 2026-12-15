"""Canonical end-to-end workflow for the facial-palsy agent.

Stages:
    full video
      -> audio/ASR + MediaPipe 478 + normalized features (local, low cost)
      -> Qwen4 low-fps clipping (audio prior + 4 fps full video)
      -> human review gate (web/agent-review.html)
      -> face-crop 448 model inputs (token reduction)
      -> Qwen4 per-clip analysis (8 fps video + 3 keyframes + skills/examples)
      -> independent critic for flagged clips (10 fps + normalized MediaPipe)
      -> cross-expression side/synk consistency
      -> deterministic HB / Sunnybrook / Sydney report
      -> web workflow view (web/agent-flow.html)

Usage:
    python scripts/run_workflow.py prepare --video data/video/mock_video.mp4
    # review and approve in web/agent-review.html
    python scripts/run_workflow.py analyze --run outputs/agent/mock_video
    # demo only: prepare + auto-approve + analyze
    python scripts/run_workflow.py run --video data/video/mock_video.mp4 --auto-approve

The review gate is hard: ``analyze`` refuses a pending manifest unless
``--auto-approve`` is explicitly passed (demo only).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402

from fp.agent.audio import transcribe_commands  # noqa: E402
from fp.agent.audio_llm import load_asr_segments, map_audio_segments_llm  # noqa: E402
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.face_inputs import compute_face_bboxes, build_model_manifest  # noqa: E402
from fp.agent.features import build_feature_frames  # noqa: E402
from fp.agent.mediapipe import extract_landmarks  # noqa: E402
from fp.agent.models import LandmarkFrame  # noqa: E402
from fp.agent.review import approve_manifest, load_manifest, save_manifest  # noqa: E402
from fp.core.jsonio import dump_json  # noqa: E402

DEFAULT_CLIP_PROMPT = ROOT / "agent" / "prompts" / "qwen4_clipping_v2_2_aliases.txt"
DEFAULT_AUDIO_MAP_PROMPT = ROOT / "agent" / "prompts" / "qwen4_audio_map_v1.txt"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _duration(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        return frames / fps if fps > 0 else 0.0
    finally:
        capture.release()


def _url(path: Path) -> str:
    try:
        return "/" + path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return ""


def _load_workflow(run_dir: Path, video: Path) -> dict[str, Any]:
    path = run_dir / "workflow.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {
        "run_id": run_dir.name,
        "video": str(video),
        "status": "preparing",
        "created_at": _now(),
        "updated_at": _now(),
        "stages": [],
        "tokens": {},
        "timing": {},
        "artifacts": {},
        "flow_url": f"/agent-flow.html?run={run_dir.name}",
        "review_url": f"/agent-review.html?run={_url(run_dir / 'manifest.json').lstrip('/')}",
    }


def _set_stage(wf: dict[str, Any], stage_id: str, label: str, status: str, detail: str = "", metrics: dict[str, Any] | None = None) -> None:
    stages = wf.setdefault("stages", [])
    for stage in stages:
        if stage.get("id") == stage_id:
            stage.update({"label": label, "status": status, "detail": detail, "metrics": metrics or {}})
            break
    else:
        stages.append({"id": stage_id, "label": label, "status": status, "detail": detail, "metrics": metrics or {}})
    wf["updated_at"] = _now()


def _save_workflow(run_dir: Path, wf: dict[str, Any]) -> None:
    wf["updated_at"] = _now()
    (run_dir / "workflow.json").write_text(json.dumps(wf, ensure_ascii=False, indent=2), encoding="utf-8")


def _raw_usage(raw_root: Path) -> dict[str, int]:
    prompt = completion = calls = 0
    for metadata in sorted(raw_root.glob("*/run_metadata.json")):
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        usage = payload.get("usage") or {}
        prompt += int(usage.get("prompt_tokens", 0) or 0)
        completion += int(usage.get("completion_tokens", 0) or 0)
        calls += 1
    return {"prompt_tokens": prompt, "completion_tokens": completion, "calls": calls}


def prepare(args: argparse.Namespace) -> int:
    video = Path(args.video)
    if not video.is_file():
        print(f"error: video not found: {video}", file=sys.stderr)
        return 2
    run_dir = Path(args.out) / video.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    wf = _load_workflow(run_dir, video)
    wf["status"] = "preparing"
    _save_workflow(run_dir, wf)

    started = time.time()
    cfg = AgentConfig(
        video=str(video),
        out_dir=str(Path(args.out)),
        asr_python=args.asr_python,
        asr_model=args.asr_model,
        fps=10.0,
        landmarker_path=args.landmarker,
    )
    print("[1/4] audio/ASR + MediaPipe + normalized features")
    diagnostics: list[str] = []
    # Keep ASR scratch inside the run directory: the workspace sandbox (and
    # some Windows temp policies) blocks ffmpeg writing into the system temp.
    commands = transcribe_commands(video, cfg, diagnostics=diagnostics, work_dir=run_dir / "asr_work")
    dump_json([command.to_dict() for command in commands], run_dir / "audio_commands.json")

    # Semantic audio pass: let the text LLM read the raw ASR segments and
    # recover paraphrases/aliases (e.g. "screw up nose", "show top lip"). The
    # deterministic mapping stays as an audit/fallback only.
    transcript_for_clip = run_dir / "audio_commands.json"
    audio_mapper_used = "rules"
    audio_map_meta: dict[str, Any] = {}
    asr_segments_path = run_dir / "asr_work" / "asr_segments.json"
    if args.audio_mapper == "llm" and commands and asr_segments_path.is_file():
        try:
            segments = load_asr_segments(asr_segments_path)
            llm_commands, audio_map_meta = map_audio_segments_llm(
                segments,
                prompt_path=args.audio_map_prompt,
                base_url=args.base_url,
                model=args.audio_map_model,
                api_key=os.environ.get("DASHSCOPE_API_KEY", ""),
                out_dir=run_dir,
                timeout=args.audio_map_timeout,
                duration_sec=_duration(video) or None,
            )
            dump_json(llm_commands, run_dir / "audio_commands.llm.json")
            transcript_for_clip = run_dir / "audio_commands.llm.json"
            audio_mapper_used = "llm"
        except Exception as exc:  # noqa: BLE001 - fall back to deterministic rules
            diagnostics.append(f"LLM audio map failed, using rule mapping: {exc}")
            print(f"warning: LLM audio map failed, using rule mapping: {exc}", file=sys.stderr)

    landmarks = extract_landmarks(video, cfg.landmarker_path, fps=cfg.fps)
    features = build_feature_frames(landmarks, fps=cfg.fps)
    dump_json([frame.to_dict() for frame in features], run_dir / "features.json")
    dump_json([frame.to_dict() for frame in landmarks], run_dir / "landmarks.json")
    map_usage = audio_map_meta.get("usage") or {}
    mapped_count = int(audio_map_meta.get("commands", 0) or 0) if audio_mapper_used == "llm" else len(commands)
    _set_stage(
        wf, "audio", "Audio / ASR + semantic mapping", "done",
        f"{len(commands)} ASR command(s); {audio_mapper_used} -> {mapped_count} mapped command(s); "
        f"{len(features)} feature frames, {len(landmarks)} landmark frames",
        {
            "asr_commands": len(commands),
            "audio_mapper": audio_mapper_used,
            "mapped_commands": mapped_count,
            "audio_map_prompt": int(map_usage.get("prompt_tokens", 0) or 0),
            "audio_map_completion": int(map_usage.get("completion_tokens", 0) or 0),
            "feature_frames": len(features),
            "landmark_frames": len(landmarks),
        },
    )

    print(f"[2/4] Qwen4 low-fps clipping (audio prior + full video at {args.clip_fps:g} fps)")
    clipping_cmd = [
        sys.executable, str(ROOT / "scripts" / "qwen4_repro_pipeline.py"),
        "--video", str(video),
        "--transcript", str(transcript_for_clip),
        "--out", str(run_dir),
        "--prompt-file", str(Path(args.clipping_prompt)),
        "--fps", str(args.clip_fps),
    ]
    result = subprocess.run(clipping_cmd, check=False, env=os.environ.copy())
    if result.returncode != 0:
        _set_stage(wf, "clipping", "Qwen4 low-fps clipping", "failed", "clipping command failed; see raw_runs")
        wf["status"] = "failed"
        _save_workflow(run_dir, wf)
        return 1
    manifest = load_manifest(run_dir / "manifest.json")
    clip_usage = _raw_usage(run_dir / "raw_runs")
    _set_stage(
        wf, "clipping", "Qwen4 low-fps clipping", "done",
        f"{len(manifest.candidates)} clip(s); full video at {args.clip_fps} fps; audio prior",
        {"candidates": len(manifest.candidates), "clip_fps": args.clip_fps, **clip_usage},
    )

    print("[3/4] face boxes + workflow metadata")
    capture = cv2.VideoCapture(str(video))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    bboxes = compute_face_bboxes(landmarks, manifest.candidates, width, height)
    dump_json(bboxes, run_dir / "face_bboxes.json")
    wf["tokens"] = {
        "audio_map_prompt": int(map_usage.get("prompt_tokens", 0) or 0),
        "audio_map_completion": int(map_usage.get("completion_tokens", 0) or 0),
        "clipping_prompt": clip_usage["prompt_tokens"],
        "clipping_completion": clip_usage["completion_tokens"],
    }
    wf["timing"] = {"prepare_sec": round(time.time() - started, 2)}
    wf["status"] = "pending_review"
    wf["artifacts"] = {
        "manifest": _url(run_dir / "manifest.json"),
        "workflow": _url(run_dir / "workflow.json"),
        "features": _url(run_dir / "features.json"),
        "audio_commands": _url(run_dir / "audio_commands.json"),
        "audio_commands_llm": _url(run_dir / "audio_commands.llm.json") if (run_dir / "audio_commands.llm.json").is_file() else "",
        "audio_map": _url(run_dir / "audio_map" / "run_metadata.json") if (run_dir / "audio_map" / "run_metadata.json").is_file() else "",
    }
    _set_stage(wf, "review", "Human clip review", "pending", "open the review page, verify labels/times, approve the manifest")
    _save_workflow(run_dir, wf)
    print(f"prepared: {run_dir}")
    print(f"review: http://127.0.0.1:8080/agent-review.html?run={_url(run_dir / 'manifest.json').lstrip('/')}")
    print(f"flow:   http://127.0.0.1:8080/agent-flow.html?run={run_dir.name}")
    if not args.auto_approve:
        return 0
    return analyze(argparse.Namespace(**{**vars(args), "run": str(run_dir)}))


def _approve(run_dir: Path, reviewer: str) -> None:
    manifest = load_manifest(run_dir / "manifest.json")
    if manifest.status == "pending_review":
        approve_manifest(manifest, reviewer)
        save_manifest(manifest, run_dir / "manifest.json")


def analyze(args: argparse.Namespace) -> int:
    started = time.time()
    run_dir = Path(args.run)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    video = Path(load_manifest(manifest_path).video)
    wf = _load_workflow(run_dir, video)
    if args.auto_approve:
        _approve(run_dir, args.reviewer or "auto-demo")
    manifest = load_manifest(manifest_path)
    if manifest.status != "approved":
        _set_stage(wf, "review", "Human clip review", "pending", "approve the manifest before analysis")
        wf["status"] = "pending_review"
        _save_workflow(run_dir, wf)
        print("error: manifest is not approved. Open the review page first or pass --auto-approve (demo only).", file=sys.stderr)
        return 2
    _set_stage(wf, "review", "Human clip review", "done", f"approved by {manifest.reviewer or 'unknown'}", {"reviewer": manifest.reviewer})

    print("[1/4] face-cropped 448 model inputs (token reduction; original clips unchanged)")
    landmarks_path = run_dir / "landmarks.json"
    landmarks: list[LandmarkFrame] = []
    if landmarks_path.is_file():
        try:
            landmarks = [LandmarkFrame(**item) for item in json.loads(landmarks_path.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            landmarks = []
    capture = cv2.VideoCapture(str(video))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    bboxes = compute_face_bboxes(landmarks, manifest.candidates, width, height) if landmarks else {}
    model_manifest, mapping = build_model_manifest(video, manifest, bboxes, run_dir)
    save_manifest(model_manifest, run_dir / "model_manifest.json")
    cropped = sum(1 for item in mapping.values() if item.get("cropped"))
    _set_stage(wf, "model_inputs", "Face-crop 448 inputs", "done", f"{cropped}/{len(mapping)} clips cropped; originals kept", {"cropped": cropped, "total": len(mapping)})

    print("[2/4] Qwen4 analysis + critic + cross-expression consistency")
    analysis_cmd = [
        sys.executable, str(ROOT / "scripts" / "qwen4_precision_pipeline.py"),
        "--manifest", str(run_dir / "model_manifest.json"),
        "--out", str(run_dir),
        "--features", str(run_dir / "features.json"),
        "--workers", str(args.workers),
        "--video-fps", str(args.video_fps),
        "--critic-fps", str(args.critic_fps),
        "--no-copy-manifest",
    ]
    result = subprocess.run(analysis_cmd, check=False, env=os.environ.copy())
    if result.returncode != 0:
        _set_stage(wf, "analysis", "Per-expression analysis", "failed", "analysis command failed")
        wf["status"] = "failed"
        _save_workflow(run_dir, wf)
        return 1

    precision = json.loads((run_dir / "precision_run.json").read_text(encoding="utf-8")) if (run_dir / "precision_run.json").is_file() else {}
    first_prompt = int(precision.get("first_prompt_tokens", 0) or 0)
    first_completion = int(precision.get("first_completion_tokens", 0) or 0)
    critic_usage = precision.get("critic_usage") or []
    critic_prompt = sum(int((c.get("usage") or {}).get("prompt_tokens", 0) or 0) for c in critic_usage)
    critic_completion = sum(int((c.get("usage") or {}).get("completion_tokens", 0) or 0) for c in critic_usage)
    critic_verdicts = [f"{c.get('action')}={c.get('verdict')}" for c in precision.get("critic_summary", [])]
    _set_stage(wf, "analysis", "Per-expression analysis", "done", f"first pass: {precision.get('first_calls', 0)} calls", {"calls": precision.get("first_calls", 0), "video_fps": args.video_fps, "prompt_tokens": first_prompt, "completion_tokens": first_completion})
    _set_stage(wf, "critic", "Independent critic / recheck", "done", ", ".join(critic_verdicts) or "no clip flagged", {"flagged": precision.get("flagged", []), "verdicts": critic_verdicts, "prompt_tokens": critic_prompt, "completion_tokens": critic_completion})
    _set_stage(wf, "merge", "Cross-expression consistency", "done", f"side={precision.get('side_consensus', {}).get('affected_side', 'unknown')}", precision.get("side_consensus", {}))
    scores = precision.get("scores", {})
    _set_stage(wf, "report", "Deterministic report", "done", ", ".join(f"{k}={v.get('total')}" for k, v in scores.items()), {"report": _url(run_dir / "report.md")})

    clipping_prompt = int((wf.get("tokens") or {}).get("clipping_prompt", 0) or 0)
    clipping_completion = int((wf.get("tokens") or {}).get("clipping_completion", 0) or 0)
    audio_map_prompt = int((wf.get("tokens") or {}).get("audio_map_prompt", 0) or 0)
    audio_map_completion = int((wf.get("tokens") or {}).get("audio_map_completion", 0) or 0)
    wf["tokens"] = {
        "audio_map_prompt": audio_map_prompt,
        "audio_map_completion": audio_map_completion,
        "clipping_prompt": clipping_prompt,
        "clipping_completion": clipping_completion,
        "analysis_prompt": first_prompt + critic_prompt,
        "analysis_completion": first_completion + critic_completion,
        "total_prompt": audio_map_prompt + clipping_prompt + first_prompt + critic_prompt,
        "total_completion": audio_map_completion + clipping_completion + first_completion + critic_completion,
    }
    wf["status"] = "analyzed"
    wf["artifacts"].update({
        "model_inputs": _url(run_dir / "model_inputs.json"),
        "report_json": _url(run_dir / "report.json"),
        "report_md": _url(run_dir / "report.md"),
        "critic": _url(run_dir / "critic_summary.json"),
        "cross_check": _url(run_dir / "cross_check.json"),
        "analyses": _url(run_dir / "analyses.json"),
    })
    wf["scores"] = {k: {"total": v.get("total"), "synkinesis_total": v.get("synkinesis_total"), "confidence": v.get("confidence")} for k, v in scores.items()}
    wf["timing"]["analyze_sec"] = round(time.time() - started, 2)
    _save_workflow(run_dir, wf)
    print(f"analyzed: {run_dir}")
    print(f"report:  http://127.0.0.1:8080/agent-flow.html?run={run_dir.name}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    path = run_dir / "workflow.json"
    if path.is_file():
        wf = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps({"run_id": wf.get("run_id"), "status": wf.get("status"), "stages": [{"id": s["id"], "status": s["status"], "detail": s.get("detail")} for s in wf.get("stages", [])]}, ensure_ascii=False, indent=2))
    else:
        print(f"no workflow.json in {run_dir}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="full video -> audio/MediaPipe -> low-fps Qwen4 clips -> pending review")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default=str(ROOT / "outputs" / "agent"))
    p.add_argument("--asr-python", default=os.environ.get("FP_ASR_PYTHON", ""))
    p.add_argument("--asr-model", default=os.environ.get("FP_ASR_MODEL", "tiny.en"))
    p.add_argument("--landmarker", default=str(ROOT / "face_landmarker.task"))
    p.add_argument("--clipping-prompt", default=str(DEFAULT_CLIP_PROMPT))
    p.add_argument("--clip-fps", type=float, default=2.0, help="low-fps clipping rate (2 fps default; use 4 for short/fast actions)")
    p.add_argument("--audio-mapper", choices=["llm", "rules"], default="llm", help="semantic LLM audio mapping (default) or deterministic rules fallback")
    p.add_argument("--audio-map-prompt", default=str(DEFAULT_AUDIO_MAP_PROMPT))
    p.add_argument("--audio-map-model", default="qwen4-35b-a3b")
    p.add_argument("--audio-map-timeout", type=float, default=180.0)
    p.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    p.add_argument("--auto-approve", action="store_true", help="demo only: prepare then analyze")
    p.add_argument("--reviewer", default="auto-demo")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--video-fps", type=float, default=8.0)
    p.add_argument("--critic-fps", type=float, default=10.0)
    p.set_defaults(func=prepare)

    p = sub.add_parser("analyze", help="approved manifest -> face-crop analysis -> critic -> report")
    p.add_argument("--run", required=True, help="run directory, e.g. outputs/agent/mock_video")
    p.add_argument("--auto-approve", action="store_true", help="demo only: approve pending manifest")
    p.add_argument("--reviewer", default="auto-demo")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--video-fps", type=float, default=8.0)
    p.add_argument("--critic-fps", type=float, default=10.0)
    p.set_defaults(func=analyze)

    p = sub.add_parser("run", help="prepare + auto-approve + analyze (demo only)")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default=str(ROOT / "outputs" / "agent"))
    p.add_argument("--asr-python", default=os.environ.get("FP_ASR_PYTHON", ""))
    p.add_argument("--asr-model", default=os.environ.get("FP_ASR_MODEL", "tiny.en"))
    p.add_argument("--landmarker", default=str(ROOT / "face_landmarker.task"))
    p.add_argument("--clipping-prompt", default=str(DEFAULT_CLIP_PROMPT))
    p.add_argument("--clip-fps", type=float, default=2.0, help="low-fps clipping rate (2 fps default; use 4 for short/fast actions)")
    p.add_argument("--audio-mapper", choices=["llm", "rules"], default="llm", help="semantic LLM audio mapping (default) or deterministic rules fallback")
    p.add_argument("--audio-map-prompt", default=str(DEFAULT_AUDIO_MAP_PROMPT))
    p.add_argument("--audio-map-model", default="qwen4-35b-a3b")
    p.add_argument("--audio-map-timeout", type=float, default=180.0)
    p.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    p.add_argument("--auto-approve", action="store_true", help="demo only")
    p.add_argument("--reviewer", default="auto-demo")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--video-fps", type=float, default=8.0)
    p.add_argument("--critic-fps", type=float, default=10.0)
    p.set_defaults(func=prepare)

    p = sub.add_parser("status", help="show workflow state for a run")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
