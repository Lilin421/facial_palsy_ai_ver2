"""Convert a Qwen4 segmentation JSON into a reviewable agent manifest.

This is the bridge between the cloud video-understanding pass and the local
human-review gate: every Qwen4 segment becomes one ActionCandidate with an
exported clip and keyframes, but the manifest stays ``pending_review``.

    python scripts/import_qwen4_segments.py \
      --segments outputs/agent/qwen4_segment_pass2/qwen4_segment.json \
      --video data/video/mock_video.mp4 \
      --out outputs/agent/qwen4_review
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fp.agent.clips import export_clips
from fp.agent.models import ActionCandidate, ReviewManifest
from fp.agent.review import save_manifest

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", required=True, action="append", help="repeatable")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    raw: list[dict] = []
    sources: list[str] = []
    for path in args.segments:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        items = payload.get("segments", [])
        if not isinstance(items, list):
            raise ValueError(f"segments JSON must contain a list: {path}")
        raw.extend(item for item in items if isinstance(item, dict))
        sources.append(str(path))

    # Merge duplicate/near-duplicate attempts: same action and heavy overlap.
    merged: list[dict] = []
    for item in sorted(raw, key=lambda x: (float(x.get("start_sec", 0)), float(x.get("end_sec", 0)))):
        action = str(item.get("action", ""))
        start = float(item.get("start_sec", 0))
        end = float(item.get("end_sec", start))
        duplicate = None
        for existing in merged:
            if existing["action"] != action:
                continue
            overlap = min(end, existing["end_sec"]) - max(start, existing["start_sec"])
            shorter = min(end - start, existing["end_sec"] - existing["start_sec"])
            if shorter > 0 and overlap / shorter >= 0.6:
                duplicate = existing
                break
        if duplicate is None:
            merged.append({"action": action, "start_sec": start, "end_sec": end, "confidence": float(item.get("confidence", 0.5)), "attempt_index": int(item.get("attempt_index", 1) or 1), "evidence": str(item.get("evidence", ""))})
        elif float(item.get("confidence", 0.5)) > duplicate["confidence"]:
            duplicate.update({"start_sec": start, "end_sec": end, "confidence": float(item.get("confidence", 0.5)), "evidence": str(item.get("evidence", ""))})

    # A rest baseline is required for the later scales; add one only when the
    # video-understanding pass did not return it.
    if not any(item["action"] == "rest" for item in merged):
        merged.insert(0, {"action": "rest", "start_sec": 0.0, "end_sec": 2.5, "confidence": 0.6, "attempt_index": 1, "evidence": "heuristic rest baseline at video start; reviewer must verify"})

    candidates: list[ActionCandidate] = []
    for index, item in enumerate(merged, start=1):
        candidates.append(
            ActionCandidate(
                candidate_id=f"q{index:02d}",
                action=str(item["action"]),
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                confidence=float(item.get("confidence", 0.5)),
                visual_confidence=float(item.get("confidence", 0.5)),
                source="qwen4",
                asr_text=str(item.get("evidence", "")),
                attempt_index=max(0, int(item.get("attempt_index", 1)) - 1),
                review_status="pending",
                notes="Qwen4 video segmentation; human review required.",
            )
        )

    out = Path(args.out)
    exported = export_clips(args.video, candidates, out)
    manifest = ReviewManifest(
        video=str(Path(args.video)),
        duration_sec=49.345,
        candidates=exported,
        status="pending_review",
        notes=[
            "Qwen4-35B-A3B video understanding segmentation; not clinically validated.",
            "Every clip must be reviewed before any scoring.",
        ],
    )
    save_manifest(manifest, out / "manifest.json")
    print(f"wrote {out / 'manifest.json'} with {len(exported)} clips")
    for candidate in exported:
        print(
            f"  {candidate.candidate_id:4s} {candidate.start_sec:6.2f}-{candidate.end_sec:6.2f} "
            f"{candidate.action:22s} conf={candidate.confidence:.2f} clip={candidate.clip_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
