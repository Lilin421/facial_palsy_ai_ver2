"""Semantic LLM mapping of raw ASR segments -> canonical facial commands.

Usage:
    python scripts/qwen4_audio_map.py \
      --segments outputs/agent/mock_exam_2fps/asr_work/asr_segments.json \
      --out outputs/agent/audio_map_probe

Writes ``<out>/audio_commands.llm.json`` plus ``<out>/audio_map/run_metadata.json``
(prompt hash, raw response, usage).  This is text-only; the video clipper still
uses visual evidence as the final authority.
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

from fp.agent.audio_llm import load_asr_segments, map_audio_segments_llm  # noqa: E402

DEFAULT_PROMPT = ROOT / "agent" / "prompts" / "qwen4_audio_map_v1.txt"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments", required=True, help="raw asr_segments.json")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--prompt-file", default=str(DEFAULT_PROMPT))
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2
    segments = load_asr_segments(args.segments)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    commands, metadata = map_audio_segments_llm(
        segments,
        prompt_path=args.prompt_file,
        base_url=args.base_url,
        model=args.model,
        api_key=key,
        out_dir=out_dir,
        timeout=args.timeout,
        duration_sec=args.duration or None,
    )
    (out_dir / "audio_commands.llm.json").write_text(
        json.dumps(commands, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"audio segments: {len(segments)} -> commands: {len(commands)}")
    for command in commands:
        print(
            f"  {command['start_sec']:6.2f}-{command['end_sec']:6.2f} "
            f"{command['action']:22s} conf={command['confidence']:.2f} | {command['text']}"
        )
    if metadata.get("missing_actions"):
        print("ASR-identified missing actions:", metadata["missing_actions"])
    print("usage:", json.dumps(metadata.get("usage", {}), ensure_ascii=False))
    print(f"wrote {out_dir / 'audio_commands.llm.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
