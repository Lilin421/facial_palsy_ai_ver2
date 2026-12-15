"""High-fps adjudication of the lip_pucker laterality conflict (12 fps).

Does not modify the final report by itself; writes lip_pucker_highfps.json so a
clinician/lead can decide whether the conflict persists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.analyze import (  # noqa: E402
    OpenAICompatAnalyzer,
    load_action_skill,
    load_examples,
)
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.models import ActionCandidate  # noqa: E402
from fp.agent.review import load_manifest  # noqa: E402

ADJUDICATION = """
HIGH-FPS LATERALITY ADJUDICATION (12 fps video attached). Ignore previous side conclusions.
This is the repeated blow-kiss / lip pucker clip. Compare image-left vs image-right during the pursed phases:
- Which IMAGE side has reduced forward protrusion / rounding?
- Does the mouth pull toward the other (stronger) side?
Use IMAGE side for affected_side: "left" = image-left weaker, "right" = image-right weaker.
Do NOT force consistency with other clips: if image-right is truly weaker, keep it and explain.
Also check for synkinesis (eye narrowing, brow, chin/neck) during the pucker and 3 s after.
Return the ExpressionAnalysis JSON only.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "outputs" / "agent" / "qwen4_review_v3" / "manifest.json"))
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2
    run_dir = Path(args.manifest).parent
    manifest = load_manifest(args.manifest)
    candidate = next(c for c in manifest.candidates if c.action == "lip_pucker")
    candidate = ActionCandidate(
        **{**candidate.to_dict(), "notes": (candidate.notes + "\n\n" + ADJUDICATION).strip()}
    )

    cfg = AgentConfig(vlm_mode="openai_compat", vlm_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", vlm_model="qwen4-35b-a3b", vlm_api_key=key)
    analyzer = OpenAICompatAnalyzer(
        cfg,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen4-35b-a3b",
        api_key=key,
        timeout_sec=300,
        max_tokens=4096,
        seed=0,
        max_images=6,
        image_base_dir=run_dir,
        include_video=True,
        video_fps=12.0,
        reasoning_effort="none",
        retry_on_low_confidence=False,
    )
    try:
        analysis = analyzer.analyze(
            candidate,
            load_action_skill("lip_pucker"),
            load_examples("lip_pucker"),
        )
        calls = list(analyzer.call_log)
    finally:
        analyzer.close()

    output = {"analysis": analysis.to_dict(), "calls": calls}
    (run_dir / "lip_pucker_highfps.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"lip_pucker high-fps {analysis.status} {analysis.confidence} side={analysis.affected_side}")
    print("scores:", analysis.regional_scores)
    for obs in analysis.observations:
        print("-", obs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
