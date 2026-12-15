"""Finalize the Qwen4 analysis report (post cross-check).

Adds review/recheck/sampling notes to the deterministic report and writes
cross_check.md with the laterality and synkinesis evidence. It never changes
scores; totals still come from fp.scales via aggregate_analyses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.aggregate import aggregate_analyses  # noqa: E402
from fp.agent.models import ExpressionAnalysis  # noqa: E402
from fp.agent.orchestrator import render_report_markdown  # noqa: E402
from fp.agent.review import load_manifest  # noqa: E402
from fp.core.jsonio import dump_json  # noqa: E402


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
    args = parser.parse_args(argv)

    run_dir = Path(args.manifest).parent
    manifest = load_manifest(args.manifest)
    analyses = [ExpressionAnalysis(**item) for item in json.loads((run_dir / "analyses.json").read_text(encoding="utf-8"))]
    first = [ExpressionAnalysis(**item) for item in json.loads((run_dir / "analyses.first_pass.json").read_text(encoding="utf-8"))]
    report = aggregate_analyses(analyses, video=manifest.video)

    by_action = {item.action: item for item in analyses}
    first_by_action = {item.action: item for item in first}
    rechecked = set()
    recheck_path = run_dir / "analyses.recheck.json"
    if recheck_path.is_file():
        rechecked = {item["action"] for item in json.loads(recheck_path.read_text(encoding="utf-8"))}

    image_left = [
        a.action
        for a in analyses
        if a.affected_side == "left"
    ]
    image_right = [
        a.action
        for a in analyses
        if a.affected_side == "right"
    ]
    synk = [
        (a.action, int(a.regional_scores.get("synkinesis_0_3", 0) or 0))
        for a in analyses
        if int(a.regional_scores.get("synkinesis_0_3", 0) or 0) > 0
    ]

    changes = []
    for action in sorted(rechecked):
        old = first_by_action.get(action)
        new = by_action.get(action)
        if old is None or new is None:
            continue
        old_r, new_r = old.regional_scores, new.regional_scores
        changes.append(
            {
                "action": action,
                "movement": [old_r.get("movement_0_5"), new_r.get("movement_0_5")],
                "asymmetry": [old_r.get("asymmetry_0_1"), new_r.get("asymmetry_0_1")],
                "affected_side": [old.affected_side, new.affected_side],
                "synkinesis": [old_r.get("synkinesis_0_3"), new_r.get("synkinesis_0_3")],
            }
        )

    notes = [
        "Review gate: 13/13 confirmed clips approved by user (chat confirmation); manifest v3.",
        "Sampling: each clip analysed as video at 8 fps (0.125 s) plus onset/peak/offset keyframes; original clip is 29 fps.",
        "Limitation: synkinesis is assessed at 8 fps; twitches shorter than ~0.125 s can be missed; keyframes alone are insufficient.",
        "Laterality: all left/right labels are image-side; camera mirroring not verified, so anatomical side is not asserted.",
        "Cross-check pass 2 re-watched 8 clips with video: rest, gentle_smile, big_smile, puff_cheeks, raise_upper_lip, lip_pucker, forced_eye_closure, nose_wrinkle.",
        "Recheck changed: rest eye asymmetry 1->0; big_smile movement 3->4; puff_cheeks 4->3; raise_upper_lip 2->3; gentle_smile asymmetry 0.3->0.2. Sunnybrook 72->78; HB III and Sydney 13 unchanged.",
        "Side conflict remains: image-left weakness in gentle_smile, big_smile, puff_cheeks and raise_upper_lip; lip_pucker reports image-right weakness. Recheck reproduced this. This mixed laterality may be a true mixed pattern, a model side error, or a non-palsy cause; side-specific conclusions are low confidence and need clinician review.",
        "Synkinesis evidence: forced_eye_closure (mouth corner pull, 1), big_smile (image-right eye narrowing, 1), nose_wrinkle (bilateral eye squint, 1; may be effort). Sydney synkinesis 1/3; Sunnybrook synk sum 2.",
        "Anatomical side, severity, and HB grade need clinician confirmation. HB and Sydney crosswalk are project-operational, not validated conversions.",
        "High-fps (12 fps) lip_pucker-only adjudication was attempted after the final report but failed with HTTP 403 insufficient_quota on the free tier; the laterality conflict is unresolved and no further API calls were possible. See lip_pucker_highfps.json.",
    ]
    for note in notes:
        if note not in report.notes:
            report.notes.append(note)

    dump_json(report, run_dir / "report.json")
    (run_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")

    cross = {
        "image_left_weak": image_left,
        "image_right_weak": image_right,
        "synkinesis": synk,
        "recheck_changes": changes,
        "conflict": "lip_pucker reports image-right weakness while four other asymmetric clips report image-left weakness; recheck persisted.",
        "scores": {
            name: {
                "total": getattr(score, "total", None),
                "synkinesis_total": getattr(score, "synkinesis_total", None),
                "confidence": getattr(score, "confidence", None),
            }
            for name, score in (report.scores or {}).items()
        },
        "data_completeness": report.consistency.get("data_completeness"),
        "isolated_abnormality": report.consistency.get("isolated_abnormality"),
        "notes": report.notes,
    }
    (run_dir / "cross_check.json").write_text(json.dumps(cross, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote report.json/report.md/cross_check.json")
    print("image-left weak:", image_left)
    print("image-right weak:", image_right)
    print("synkinesis:", synk)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
