"""Cross-check re-analysis of selected clips (pass 2).

The first pass produced a laterality conflict: most asymmetric clips showed
image-left weakness, while lip_pucker showed image-right weakness; synkinesis
was reported for forced eye closure, big smile and nose wrinkle. This script
re-watches those clips with the video + the first-pass observations as context,
using an explicit **image-side** convention.

It preserves the first-pass analyses/report and writes a merged final report.

    $env:DASHSCOPE_API_KEY = "..."
    python scripts/qwen4_recheck.py --manifest outputs/agent/qwen4_review_v3/manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.aggregate import aggregate_analyses  # noqa: E402
from fp.agent.analyze import OpenAICompatAnalyzer, analyze_candidates  # noqa: E402
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.models import ActionCandidate, ReviewManifest  # noqa: E402
from fp.agent.orchestrator import render_report_markdown, save_analyses  # noqa: E402
from fp.agent.review import load_manifest  # noqa: E402
from fp.core.jsonio import dump_json  # noqa: E402

DEFAULT_ACTIONS = [
    "rest",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "raise_upper_lip",
    "lip_pucker",
    "forced_eye_closure",
    "nose_wrinkle",
]

SIDE_RULE = """CROSS-CHECK RE-ANALYSIS (pass 2). A first pass and other clips raised a consistency question.
SIDE RULE FOR THIS RECHECK: report affected_side as the IMAGE side that is weaker:
- "left"  = image-left side is weaker (viewer's left)
- "right" = image-right side is weaker (viewer's right)
- "bilateral" = both sides weak/reduced
- "none" = symmetric/normal
- "unknown" = cannot determine
Do NOT convert to anatomical side. In observations, write image-left / image-right explicitly.
Do NOT force consistency with other clips: if this video truly shows the opposite side, keep it and explain.
Re-watch the VIDEO (not just the keyframes), including the 3 s after movement for synkinesis."""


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
    parser.add_argument("--actions", nargs="*", default=DEFAULT_ACTIONS)
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--video-fps", type=float, default=8.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    run_dir = manifest_path.parent
    manifest = load_manifest(manifest_path)
    first_analyses = json.loads((run_dir / "analyses.json").read_text(encoding="utf-8"))
    first_by_action = {item["action"]: item for item in first_analyses}

    # Preserve the first pass.
    for name in ("analyses.json", "report.json", "report.md"):
        source = run_dir / name
        target = run_dir / name.replace(".", ".first_pass.", 1)
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)

    selected: list[ActionCandidate] = []
    for candidate in manifest.candidates:
        if candidate.action not in args.actions:
            continue
        first = first_by_action.get(candidate.action)
        context = [SIDE_RULE]
        if first:
            context.append(
                "First-pass findings for this clip:\n"
                + "\n".join(f"- {obs}" for obs in first.get("observations", []))
                + f"\naffected_side={first.get('affected_side')}; confidence={first.get('confidence')}; "
                + f"synkinesis_0_3={first.get('regional_scores', {}).get('synkinesis_0_3')}"
            )
        if candidate.action in {"big_smile", "gentle_smile", "raise_upper_lip", "puff_cheeks"}:
            context.append(
                "Cross-clip context: the first pass reported image-left weakness in several asymmetric clips. "
                "Verify whether THIS clip also shows image-left weakness, or whether the first pass was wrong."
            )
        elif candidate.action == "lip_pucker":
            context.append(
                "Cross-clip context: most first-pass asymmetric clips showed image-left weakness, while this clip "
                "was reported as image-right weakness. Re-watch carefully: is image-right truly weaker, or was the "
                "side misassigned? If it is truly image-right, keep it and explain."
            )
        elif candidate.action == "rest":
            context.append(
                "Cross-clip context: rest_eye was scored 1 because image-left palpebral fissure looked narrower. "
                "Re-check whether this is real or an artefact of glasses/lighting/head pose."
            )
        elif candidate.action == "forced_eye_closure":
            context.append(
                "Cross-clip context: the first pass reported synkinesis_0_3=1 (mouth corners pull down/in). "
                "Verify on the VIDEO whether this is true synkinesis or voluntary effort; compare timing with the eye closure."
            )
        elif candidate.action == "nose_wrinkle":
            context.append(
                "Cross-clip context: the first pass reported synkinesis_0_3=1 (bilateral eye narrowing). "
                "Verify on the VIDEO whether this is synkinesis or normal squint/effort during nose wrinkling."
            )
        selected.append(
            ActionCandidate(
                **{
                    **candidate.to_dict(),
                    "notes": (candidate.notes + "\n\n" + "\n\n".join(context)).strip(),
                }
            )
        )

    if not selected:
        print("error: none of the requested actions found in the manifest", file=sys.stderr)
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
        rechecked = analyze_candidates(selected, cfg, analyzer=analyzer)
    finally:
        calls = list(analyzer.call_log)
        analyzer.close()
    elapsed = round(time.time() - started, 2)

    (run_dir / "analyses.recheck.json").write_text(
        json.dumps([item.to_dict() for item in rechecked], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    recheck_by_action = {item.action: item for item in rechecked}
    merged = []
    for raw in first_analyses:
        action = raw["action"]
        merged.append(recheck_by_action.get(action).to_dict() if action in recheck_by_action else raw)

    # Rebuild report from merged analyses.
    from fp.agent.models import ExpressionAnalysis  # noqa: PLC0415

    merged_models = [ExpressionAnalysis(**item) for item in merged]
    report = aggregate_analyses(merged_models, video=manifest.video)
    report.notes.append(
        f"Cross-check re-analysis pass 2: {len(rechecked)} clips re-watched with video; "
        f"actions={', '.join(args.actions)}."
    )
    dump_json(report, run_dir / "report.json")
    (run_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    dump_json(merged, run_dir / "analyses.json")

    audit = {
        "manifest": str(manifest_path),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_sec": elapsed,
        "actions": args.actions,
        "workers": args.workers,
        "video_fps": args.video_fps,
        "api_calls": len(calls),
        "prompt_tokens": sum(int((c.get("usage") or {}).get("prompt_tokens", 0)) for c in calls),
        "completion_tokens": sum(int((c.get("usage") or {}).get("completion_tokens", 0)) for c in calls),
        "calls": calls,
        "scores": {
            key: {
                "total": (score.total if hasattr(score, "total") else None),
                "synkinesis_total": (score.synkinesis_total if hasattr(score, "synkinesis_total") else None),
            }
            for key, score in (report.scores or {}).items()
        },
        "analysis_status": [
            {"action": item.action, "status": item.status, "confidence": item.confidence, "side": item.affected_side}
            for item in report.analyses
        ],
    }
    (run_dir / "recheck_run.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"rechecked {len(rechecked)} clips in {elapsed}s, api calls={len(calls)}")
    for item in rechecked:
        print(
            f"  {item.action:22s} {item.status:15s} {item.confidence:8s} side={item.affected_side:9s} "
            f"synk={item.regional_scores.get('synkinesis_0_3')}"
        )
    for name, score in (report.scores or {}).items():
        print(f"{name}: total={getattr(score, 'total', None)} synkinesis={getattr(score, 'synkinesis_total', None)}")
    print(f"wrote {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
