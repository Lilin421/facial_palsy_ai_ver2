"""Reproducible Qwen4 clipping pipeline (v2, prompt-versioned).

This is a clean re-run of the clipping stage with the current skill/prompt. It
does NOT read or overwrite the earlier `qwen4_review` manifest, and it does NOT
apply the previous reviewer overrides (except the generic rest fallback).

    $env:DASHSCOPE_API_KEY = "..."
    python scripts/qwen4_repro_pipeline.py \
      --video data/video/mock_video.mp4 \
      --transcript outputs/agent/mock_video/audio_commands.json \
      --out outputs/agent/qwen4_review_v2

For reproducibility every API pass writes raw response, prompt text, prompt
SHA-256, video SHA-256, fps, model and response id under
`<out>/raw_runs/<pass>/`. Re-running this script calls the API again; to
reproduce the exact manifest without the API, use the saved raw passes and
`--from-raw` (not implemented here - the saved files are the audit trail).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.clips import export_clips  # noqa: E402
from fp.agent.models import ActionCandidate, ReviewManifest  # noqa: E402
from fp.agent.review import save_manifest  # noqa: E402

ACTIONS = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
]
EXPRESSIONS = [action for action in ACTIONS if action != "rest"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _run_pass(
    python_exe: str,
    script: Path,
    *,
    video: Path,
    out: Path,
    transcript: Path,
    prompt: Path,
    fps: float,
    focus: str,
    base_url: str,
    model: str,
) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    command = [
        python_exe,
        str(script),
        "--video",
        str(video),
        "--out",
        str(out),
        "--transcript",
        str(transcript),
        "--prompt-file",
        str(prompt),
        "--fps",
        str(fps),
        "--focus",
        focus,
        "--base-url",
        base_url,
        "--model",
        model,
    ]
    print("run:", " ".join(command[1:]))
    completed = subprocess.run(command, check=False, env=os.environ.copy())
    if completed.returncode != 0:
        raise RuntimeError(f"pass failed with exit code {completed.returncode}: {out}")
    payload = json.loads((out / "qwen4_segment.json").read_text(encoding="utf-8"))
    return payload.get("segments", [])


def _merge(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for item in sorted(
        segments, key=lambda x: (float(x.get("start_sec", 0)), float(x.get("end_sec", 0)))
    ):
        action = str(item.get("action", ""))
        start, end = float(item.get("start_sec", 0)), float(item.get("end_sec", 0))
        duplicate = None
        for existing in merged:
            if existing["action"] != action:
                continue
            overlap = _overlap(start, end, existing["start_sec"], existing["end_sec"])
            shorter = min(end - start, existing["end_sec"] - existing["start_sec"])
            if shorter > 0 and overlap / shorter >= 0.6:
                duplicate = existing
                break
        if duplicate is None:
            merged.append(
                {
                    "action": action,
                    "start_sec": start,
                    "end_sec": end,
                    "confidence": float(item.get("confidence", 0.5)),
                    "attempt_index": int(item.get("attempt_index", 1) or 1),
                    "evidence": str(item.get("evidence", "")),
                }
            )
        elif float(item.get("confidence", 0.5)) > duplicate["confidence"]:
            duplicate.update(
                {
                    "start_sec": start,
                    "end_sec": end,
                    "confidence": float(item.get("confidence", 0.5)),
                    "evidence": str(item.get("evidence", "")),
                }
            )
    return merged


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(ROOT / "data" / "video" / "mock_video.mp4"))
    parser.add_argument("--transcript", default=str(ROOT / "outputs" / "agent" / "mock_video" / "audio_commands.json"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "agent" / "qwen4_review_v2"))
    parser.add_argument("--prompt-file", default=str(ROOT / "agent" / "prompts" / "qwen4_clipping_v2_2_aliases.txt"))
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument(
        "--auto-manifest",
        default=None,
        help="optional local candidate manifest used only for mediapipe provenance",
    )
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="do not call the API; rebuild from saved raw_runs (deterministic replay)",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="source raw_runs when --from-raw is used (default: <out>/raw_runs)",
    )
    args = parser.parse_args(argv)

    if not args.from_raw and not os.environ.get("DASHSCOPE_API_KEY"):
        print("error: DASHSCOPE_API_KEY is not set (or use --from-raw)", file=sys.stderr)
        return 2

    video = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_root = Path(args.raw_dir) if args.raw_dir else out / "raw_runs"
    prompt = Path(args.prompt_file)
    transcript = Path(args.transcript)
    script = ROOT / "scripts" / "qwen4_video_segment.py"

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    targeted_segments: list[dict[str, Any]] = []
    if args.from_raw:
        full_path = raw_root / "full" / "qwen4_segment.json"
        if not full_path.is_file():
            print(f"error: saved raw pass not found: {full_path}", file=sys.stderr)
            return 2
        full_segments = json.loads(full_path.read_text(encoding="utf-8")).get("segments", [])
        targeted_path = raw_root / "targeted_missing" / "qwen4_segment.json"
        if targeted_path.is_file():
            targeted_segments = json.loads(targeted_path.read_text(encoding="utf-8")).get("segments", [])
        present = {item["action"] for item in full_segments}
        missing_before = [action for action in EXPRESSIONS if action not in present]
        print(f"replay from raw: full={len(full_segments)} targeted={len(targeted_segments)} missing={missing_before}")
    else:
        full_segments = _run_pass(
            sys.executable,
            script,
            video=video,
            out=raw_root / "full",
            transcript=transcript,
            prompt=prompt,
            fps=args.fps,
            focus="",
            base_url=args.base_url,
            model=args.model,
        )
        present = {item["action"] for item in full_segments}
        missing_before = [action for action in EXPRESSIONS if action not in present]
        print(f"full pass: {len(full_segments)} segments; missing expressions: {missing_before}")

        if missing_before:
            focus = (
                "The previous full-video pass did not return these canonical actions: "
                + ", ".join(missing_before)
                + ". Inspect the whole video for these actions only. Return an attempt for each one that is visible; if truly absent, list it in missing_actions. Use visual frames, not the ASR labels. Do not invent an action."
            )
            targeted_segments = _run_pass(
                sys.executable,
                script,
                video=video,
                out=raw_root / "targeted_missing",
                transcript=transcript,
                prompt=prompt,
                fps=max(args.fps, 8.0),
                focus=focus,
                base_url=args.base_url,
                model=args.model,
            )
            print(f"targeted pass: {len(targeted_segments)} segments")

    merged = _merge(full_segments + targeted_segments)
    present_after = {item["action"] for item in merged}
    missing_after = [action for action in EXPRESSIONS if action not in present_after]
    if "rest" not in present_after:
        merged.insert(
            0,
            {
                "action": "rest",
                "start_sec": 0.0,
                "end_sec": 2.5,
                "confidence": 0.60,
                "attempt_index": 1,
                "evidence": "heuristic rest baseline at video start; reviewer must verify",
            },
        )

    audio = json.loads(transcript.read_text(encoding="utf-8")) if transcript.is_file() else []
    auto_path = Path(args.auto_manifest) if args.auto_manifest else None
    auto_candidates = (
        json.loads(auto_path.read_text(encoding="utf-8")).get("candidates", [])
        if auto_path is not None and auto_path.is_file()
        else []
    )
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    capture.release()
    duration_sec = round(frames / fps, 3) if fps > 0 and frames > 0 else 0.0

    candidates: list[ActionCandidate] = []
    for index, item in enumerate(merged, start=1):
        action = item["action"]
        start, end = float(item["start_sec"]), float(item["end_sec"])
        audio_support = any(
            entry.get("action") == action
            and _overlap(start, end, float(entry.get("start_sec", 0)), float(entry.get("end_sec", 0))) > 0.1
            for entry in audio
        )
        visual_support = any(
            entry.get("action") == action
            and _overlap(start, end, float(entry.get("start_sec", 0)), float(entry.get("end_sec", 0))) > 0.2
            for entry in auto_candidates
        )
        is_rest_fallback = action == "rest" and not any(
            entry["action"] == "rest" for entry in full_segments + targeted_segments
        )
        provenance: dict[str, Any] = {
            "audio": audio_support and not is_rest_fallback,
            "mediapipe": visual_support and not is_rest_fallback,
            "qwen": not is_rest_fallback,
            "manual": is_rest_fallback,
            "details": {
                "audio": "overlapping ASR command" if audio_support else "no overlapping ASR command",
                "mediapipe": "overlapping visual candidate" if visual_support else "no overlapping visual candidate",
                "qwen": "Qwen4 full-video / targeted pass" if not is_rest_fallback else "not from Qwen4 (heuristic rest)",
            },
        }
        candidates.append(
            ActionCandidate(
                candidate_id=f"r{index:02d}",
                action=action,
                start_sec=start,
                end_sec=end,
                confidence=float(item.get("confidence", 0.5)),
                audio_confidence=0.6 if audio_support else 0.0,
                visual_confidence=0.6 if visual_support else 0.0,
                source="qwen4" if not is_rest_fallback else "manual",
                review_status="pending",
                notes=str(item.get("evidence", "")),
                provenance=provenance,
            )
        )

    exported = export_clips(str(video), candidates, out)
    manifest = ReviewManifest(
        video=str(video),
        duration_sec=duration_sec,
        candidates=exported,
        status="pending_review",
        notes=[
            f"Qwen4-35B-A3B clean re-run with prompt {Path(prompt).name}; no previous reviewer overrides applied.",
            "Reproducible audit trail: raw_runs/full and raw_runs/targeted_missing contain raw response, prompt, hashes and run metadata.",
            f"missing expressions after run: {missing_after or 'none'}",
        ],
    )
    save_manifest(manifest, out / "manifest.json")
    pipeline_meta = {
        "started_at_utc": started,
        "model": args.model,
        "fps": args.fps,
        "prompt_file": str(prompt),
        "prompt_sha256": _sha256(prompt),
        "video_sha256": _sha256(video),
        "transcript_sha256": _sha256(transcript) if transcript.is_file() else None,
        "from_raw": bool(args.from_raw),
        "raw_dir": str(raw_root),
        "full_pass": str(raw_root / "full"),
        "targeted_pass": str(raw_root / "targeted_missing") if missing_before else None,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "segments": [
            {"candidate_id": c.candidate_id, "action": c.action, "start_sec": c.start_sec, "end_sec": c.end_sec}
            for c in exported
        ],
    }
    (out / "pipeline_run.json").write_text(json.dumps(pipeline_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'manifest.json'} with {len(exported)} clips")
    for candidate in exported:
        steps = [name for name in ("audio", "mediapipe", "qwen", "manual") if candidate.provenance.get(name)]
        print(
            f"  {candidate.candidate_id} {candidate.start_sec:6.2f}-{candidate.end_sec:6.2f} "
            f"{candidate.action:22s} by={'+'.join(steps)}"
        )
    print(f"missing after: {missing_after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
