"""Build the corrected Qwen4 review manifest (one clip per canonical action).

Reviewer feedback applied:
- gentle_smile starts at 18.5 s (the earlier 16.0-18.5 segment is speech/prep);
- 37.4-39.6 is depress_lower_lip ("show bottom teeth"), not lip_pucker;
- 44.8-48.0 is lip_pucker ("blow kiss" x3), not puff_cheeks;
- raise_eyebrows, gentle_eye_closure, nose_wrinkle and platysma are valid;
- the duplicate depress at 34.8-36.6 is removed; 34.8-36.5 is raise_upper_lip.

Each clip carries provenance: audio coarse range, MediaPipe visual support,
and Qwen4 full-video/targeted pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fp.agent.clips import export_clips
from fp.agent.models import ActionCandidate, ReviewManifest
from fp.agent.review import save_manifest

# action, start, end, qwen confidence, evidence / correction note
TARGETS = [
    ("rest", 0.0, 2.5, 0.60, "Heuristic rest baseline at video start; reviewer must verify."),
    ("raise_eyebrows", 5.4, 7.2, 0.90, "Qwen4 full-video pass; reviewer confirmed correct."),
    ("gentle_eye_closure", 7.8, 10.8, 0.90, "Qwen4 full-video pass; reviewer confirmed correct."),
    ("forced_eye_closure", 10.8, 13.0, 0.85, "Qwen4 full-video pass; reviewer confirmed correct."),
    ("repeated_blinking", 13.2, 15.8, 0.80, "Qwen4 targeted pass; reviewer confirmed correct."),
    ("gentle_smile", 18.5, 21.6, 0.85, "Trimmed start to 18.5 s per reviewer; earlier segment is speech/prep."),
    ("big_smile", 21.8, 25.4, 0.95, "Qwen4 full-video pass; reviewer confirmed correct."),
    ("nose_wrinkle", 27.6, 29.4, 0.85, "Qwen4 full-video pass; reviewer confirmed correct."),
    ("puff_cheeks", 31.0, 33.2, 0.90, "Qwen4 targeted pass; reviewer confirmed correct."),
    ("raise_upper_lip", 34.8, 36.5, 0.72, "Qwen4 targeted pass (show upper teeth)."),
    ("depress_lower_lip", 37.4, 39.6, 0.80, "Reviewer correction: show bottom teeth / depress lower lip."),
    ("platysma", 41.0, 43.4, 0.70, "Qwen4 targeted pass; reviewer confirmed correct (neck bands)."),
    ("lip_pucker", 44.8, 48.0, 0.85, "Reviewer correction: blow-kiss x3; not puff cheeks."),
]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(root / "data" / "video" / "mock_video.mp4"))
    parser.add_argument("--out", default=str(root / "outputs" / "agent" / "qwen4_review"))
    args = parser.parse_args(argv)

    audio = _load_json(root / "outputs" / "agent" / "mock_video" / "audio_commands.json", [])
    auto = _load_json(root / "outputs" / "agent" / "mock_video" / "manifest.json", {}).get("candidates", [])

    candidates: list[ActionCandidate] = []
    for index, (action, start, end, confidence, note) in enumerate(TARGETS, start=1):
        audio_support = any(
            item.get("action") == action
            and _overlap(start, end, float(item.get("start_sec", 0)), float(item.get("end_sec", 0))) > 0.1
            for item in audio
        )
        visual_support = any(
            item.get("action") == action
            and _overlap(start, end, float(item.get("start_sec", 0)), float(item.get("end_sec", 0))) > 0.2
            for item in auto
        )
        candidates.append(
            ActionCandidate(
                candidate_id=f"q{index:02d}",
                action=action,
                start_sec=start,
                end_sec=end,
                confidence=confidence,
                audio_confidence=0.6 if audio_support else 0.0,
                visual_confidence=0.6 if visual_support else 0.0,
                source="manual" if action == "rest" else "qwen4",
                review_status="pending",
                notes=note,
                provenance=(
                    {
                        "audio": False,
                        "mediapipe": False,
                        "qwen": False,
                        "manual": True,
                        "details": {
                            "manual": "heuristic rest baseline at video start; reviewer must verify",
                        },
                    }
                    if action == "rest"
                    else {
                        "audio": audio_support,
                        "mediapipe": visual_support,
                        "qwen": True,
                        "details": {
                            "audio": "overlapping ASR command" if audio_support else "no overlapping ASR command",
                            "mediapipe": "overlapping visual candidate" if visual_support else "no overlapping visual candidate",
                            "qwen": "Qwen4-35B-A3B full-video / targeted pass",
                        },
                    }
                ),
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
            "Qwen4-35B-A3B segmentation with reviewer corrections (2026-12-14).",
            "One clip per canonical action; human approval still required.",
            "Provenance: audio = overlapping ASR command; mediapipe = overlapping visual candidate; qwen = video model pass.",
        ],
    )
    save_manifest(manifest, out / "manifest.json")
    print(f"wrote {out / 'manifest.json'} with {len(exported)} clips")
    for candidate in exported:
        p = candidate.provenance
        steps = [name for name in ("audio", "mediapipe", "qwen", "manual") if p.get(name)]
        print(
            f"  {candidate.candidate_id} {candidate.start_sec:6.2f}-{candidate.end_sec:6.2f} "
            f"{candidate.action:22s} by={'+'.join(steps)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
