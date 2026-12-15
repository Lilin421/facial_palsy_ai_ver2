"""Build a developer-reviewed demo manifest for the mock video.

This is **not** a clinical ground truth and not a substitute for the human
review gate.  It exists to demonstrate the post-review path when the
automatic detector is noisy: a developer has picked a small set of obvious
clips, exported them, and marked the manifest approved for a mock analysis run.

    python scripts/build_developer_review.py
    python -m fp.agent analyze --manifest outputs/agent/mock_reviewed/manifest.json --vlm mock
"""

from __future__ import annotations

import sys
from pathlib import Path

from fp.agent.clips import export_clips
from fp.agent.models import ActionCandidate, ReviewManifest
from fp.agent.review import approve_manifest, save_manifest

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "video" / "mock_video.mp4"
OUT = ROOT / "outputs" / "agent" / "mock_reviewed"

# Developer-picked windows from the 49 s mock exam.  The ASR (tiny.en) is noisy
# and merges instructions, so these boundaries are a manual demo annotation.
WINDOWS = [
    ("rest", 0.0, 3.5),
    ("raise_eyebrows", 4.0, 7.0),
    ("forced_eye_closure", 8.0, 12.0),
    ("gentle_smile", 15.0, 17.0),
    ("big_smile", 17.0, 22.0),
    ("puff_cheeks", 26.0, 31.0),
    ("raise_upper_lip", 32.0, 35.0),
    ("lip_pucker", 35.5, 39.5),
    ("depress_lower_lip", 42.0, 45.0),
]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    candidates = [
        ActionCandidate(
            candidate_id=f"demo-{index:02d}",
            action=action,
            start_sec=start,
            end_sec=end,
            confidence=0.6,
            source="manual",
            review_status="pending",
            notes="developer demo annotation; not clinical ground truth",
        )
        for index, (action, start, end) in enumerate(WINDOWS, start=1)
    ]
    exported = export_clips(VIDEO, candidates, OUT)
    manifest = ReviewManifest(
        video=str(VIDEO),
        duration_sec=49.345,
        candidates=exported,
        status="pending_review",
        notes=["Developer demo annotation, not clinical ground truth."],
    )
    approve_manifest(manifest, "developer-demo")
    save_manifest(manifest, OUT / "manifest.json")
    print(f"wrote {OUT / 'manifest.json'} with {len(exported)} clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
