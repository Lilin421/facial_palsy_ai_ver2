"""State machine for the facial-palsy agent.

The orchestrator is intentionally small and file-backed:

    prepare(video)  -> manifest.json (pending_review) + clips + frames
    review(...)     -> manifest.json (approved/rejected/edited)
    analyze(manifest) -> analyses/*.json + report.json + report.md

Each stage can be rerun independently.  Expensive VLM calls are blocked until a
human has approved the clip list.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from fp.core.jsonio import dump_json
from fp.ingest import probe_video

from .aggregate import aggregate_analyses
from .analyze import analyze_candidates
from .audio import transcribe_commands
from .candidates import build_candidates
from .clips import export_clips
from .config import AgentConfig
from .features import build_feature_frames
from .mediapipe import extract_landmarks
from .models import ActionCandidate, AggregatedReport, ReviewManifest
from .review import (
    ReviewError,
    approve_manifest,
    ensure_approved,
    load_manifest,
    save_manifest,
)

__all__ = [
    "prepare",
    "run_dir_for",
    "analyze",
    "render_report_markdown",
    "load_analyses",
    "save_analyses",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _video_duration(video: Path) -> float:
    """Duration from ffprobe/OpenCV; never raises for a readable video."""
    try:
        return float(probe_video(video).duration_sec)
    except Exception:
        capture = cv2.VideoCapture(str(video))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            return frames / fps if fps > 0 else 0.0
        finally:
            capture.release()


def run_dir_for(video: str | Path, out_dir: str | Path) -> Path:
    """Return the per-video run directory."""
    return Path(out_dir) / Path(video).stem


def _prune_candidates(
    candidates: list[ActionCandidate],
    *,
    min_duration_sec: float = 0.7,
    min_confidence_when_short: float = 0.6,
    merge_gap_sec: float = 0.5,
) -> list[ActionCandidate]:
    """Remove obvious short noise and merge adjacent same-action fragments.

    The detector is deliberately sensitive (a severe patient may move only a
    little), so this only drops *short, low-confidence* fragments -- the ones a
    human reviewer would reject first.  Everything else stays for review.
    """
    ordered = sorted(candidates, key=lambda c: (c.start_sec, c.end_sec))
    kept: list[ActionCandidate] = []
    for candidate in ordered:
        duration = max(0.0, candidate.end_sec - candidate.start_sec)
        if duration < min_duration_sec and candidate.confidence < min_confidence_when_short:
            continue
        if (
            kept
            and kept[-1].action == candidate.action
            and candidate.start_sec - kept[-1].end_sec <= merge_gap_sec
        ):
            previous = kept[-1]
            kept[-1] = ActionCandidate(
                candidate_id=previous.candidate_id,
                action=previous.action,
                start_sec=previous.start_sec,
                end_sec=max(previous.end_sec, candidate.end_sec),
                confidence=max(previous.confidence, candidate.confidence),
                audio_confidence=max(previous.audio_confidence, candidate.audio_confidence),
                visual_confidence=max(previous.visual_confidence, candidate.visual_confidence),
                source=previous.source if previous.source == candidate.source else "fusion",
                asr_text=previous.asr_text or candidate.asr_text,
                feature_summary={**previous.feature_summary, **candidate.feature_summary},
                attempt_index=previous.attempt_index,
                review_status=previous.review_status,
                notes="merged adjacent same-action fragments; " + (previous.notes or ""),
            )
            continue
        kept.append(candidate)
    return kept


def _add_rest_candidate(
    candidates: list[ActionCandidate],
    duration: float,
) -> list[ActionCandidate]:
    """Ensure one explicit rest clip exists for Sunnybrook resting items.

    The visual detector intentionally returns only expressions; resting
    symmetry is still required by Sunnybrook.  Pick the longest gap between
    expression candidates (fallback: the first second) so the rest clip does
    not overlap an action.
    """
    if any(candidate.action == "rest" for candidate in candidates):
        return sorted(candidates, key=lambda c: c.start_sec)

    ordered = sorted(candidates, key=lambda c: c.start_sec)
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for candidate in ordered:
        if candidate.start_sec - cursor >= 1.0:
            gaps.append((cursor, candidate.start_sec))
        cursor = max(cursor, candidate.end_sec)
    if duration - cursor >= 1.0:
        gaps.append((cursor, duration))

    if gaps:
        gap_start, gap_end = max(gaps, key=lambda item: item[1] - item[0])
        start = min(gap_start + 0.2, max(gap_start, gap_end - 1.0))
        end = min(gap_end, start + 2.0)
    else:
        start, end = 0.0, min(1.0, duration)
    if end - start < 0.5:
        return ordered

    rest = ActionCandidate(
        candidate_id="rest-01",
        action="rest",
        start_sec=round(start, 3),
        end_sec=round(end, 3),
        confidence=0.5,
        source="visual",
        notes="rest baseline selected from the longest low-action gap",
    )
    return sorted(ordered + [rest], key=lambda c: c.start_sec)


def prepare(
    video: str | Path,
    *,
    config: AgentConfig | None = None,
    out_dir: str | Path | None = None,
) -> ReviewManifest:
    """Run audio/MediaPipe/coarse fusion and export clips for human review.

    The returned manifest is ``pending_review``.  No VLM call is made here.
    """
    cfg = config or AgentConfig()
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    run_dir = run_dir_for(video_path, out_dir or cfg.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    duration = _video_duration(video_path)
    diagnostics: list[str] = []
    commands = transcribe_commands(video_path, cfg, diagnostics=diagnostics)
    dump_json([command.to_dict() for command in commands], run_dir / "audio_commands.json")

    landmarks = extract_landmarks(video_path, cfg.landmarker_path, fps=cfg.fps)
    features = build_feature_frames(landmarks, fps=cfg.fps)
    dump_json([frame.to_dict() for frame in features], run_dir / "features.json")

    # Command-first only works when the ASR produced short, one-action commands.
    # A long merged segment ("...smile... nose... puff...") would otherwise
    # create one giant clip; in that case visual-first + audio boosting is safer.
    command_first = bool(commands) and len(commands) >= 3 and all(
        (command.end_sec - command.start_sec) <= 6.0 for command in commands
    )
    candidates = build_candidates(
        features,
        commands,
        duration,
        cfg,
        command_first=command_first,
    )
    candidates = _prune_candidates(candidates)
    candidates = _add_rest_candidate(candidates, duration)
    candidates = export_clips(video_path, candidates, run_dir)

    manifest = ReviewManifest(
        video=str(video_path),
        duration_sec=round(float(duration), 3),
        candidates=candidates,
        status="pending_review",
        created_at=_now(),
        notes=diagnostics,
    )
    save_manifest(manifest, run_dir / "manifest.json")
    dump_json(
        {
            "video": str(video_path),
            "duration_sec": manifest.duration_sec,
            "audio_commands": len(commands),
            "landmark_frames": len(landmarks),
            "feature_frames": len(features),
            "candidates": len(candidates),
            "diagnostics": diagnostics,
            "config": cfg.to_dict(),
        },
        run_dir / "prepared.json",
    )
    return manifest


def save_analyses(analyses: list[Any], run_dir: str | Path) -> Path:
    """Persist one JSON per analysis plus an aggregate ``analyses.json``."""
    root = Path(run_dir) / "analyses"
    root.mkdir(parents=True, exist_ok=True)
    for analysis in analyses:
        name = f"{analysis.action}_{len(list(root.glob(f'{analysis.action}_*.json'))) + 1:02d}.json"
        dump_json(analysis, root / name)
    target = Path(run_dir) / "analyses.json"
    dump_json(analyses, target)
    return target


def load_analyses(run_dir: str | Path) -> list[dict[str, Any]]:
    """Load ``analyses.json`` (list of dicts)."""
    path = Path(run_dir) / "analyses.json"
    if not path.is_file():
        raise FileNotFoundError(f"analyses.json not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"analyses.json must contain a list: {path}")
    return payload


def analyze(
    manifest: ReviewManifest | str | Path,
    *,
    config: AgentConfig | None = None,
    run_dir: str | Path | None = None,
    analyzer: Any | None = None,
) -> AggregatedReport:
    """Analyse approved clips, save per-clip analyses, and build the report."""
    cfg = config or AgentConfig()
    if isinstance(manifest, (str, Path)):
        manifest = load_manifest(manifest)
    ensure_approved(manifest)

    base = Path(run_dir) if run_dir is not None else Path(cfg.out_dir) / Path(manifest.video).stem
    base.mkdir(parents=True, exist_ok=True)
    analyses = analyze_candidates(manifest.candidates, cfg, analyzer=analyzer)
    save_analyses(analyses, base)

    report = aggregate_analyses(analyses, video=manifest.video)
    approved = [c for c in manifest.candidates if c.review_status in ("approved", "edited")]
    rejected = [c for c in manifest.candidates if c.review_status == "rejected"]
    report.notes.append(
        f"Review gate: {len(approved)} approved / {len(rejected)} rejected; "
        f"reviewer={manifest.reviewer or 'unknown'}; reviewed_at={manifest.reviewed_at or 'unknown'}."
    )
    dump_json(report, base / "report.json")
    (base / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    return report


def _format_scale(score: Any) -> list[str]:
    lines = [f"### {score.scale}", ""]
    total = "—" if score.total is None else f"{score.total:g}"
    lines.append(f"**Total: {total}**  ·  confidence: {score.confidence}")
    if score.synkinesis_total is not None:
        lines.append(f"**Synkinesis (separate): {score.synkinesis_total:g}/3**")
    lines.append("")
    lines.append("| item | value | confidence | missing |")
    lines.append("|---|---:|---|---|")
    for item in score.items:
        value = "—" if item.value is None else f"{item.value:g}"
        lines.append(
            f"| {item.item_id} | {value} | {item.confidence} | {'yes' if item.missing else 'no'} |"
        )
    if score.notes:
        lines.extend(["", f"_{score.notes}_"])
    lines.append("")
    return lines


def render_report_markdown(report: AggregatedReport) -> str:
    """Render a human-readable report from an AggregatedReport."""
    lines = [
        "# Facial nerve function — agent report",
        "",
        f"- Video: `{report.video}`",
        f"- Generated: {report.created_at or _now()}",
        f"- Confidence: **{report.confidence}**",
        "- Decision support only; not a diagnosis. A clinician must review every score.",
        "",
        "## Scale scores",
        "",
    ]
    for key in ("HB", "Sunnybrook", "Sydney"):
        score = report.scores.get(key) if isinstance(report.scores, dict) else None
        if score is not None:
            lines.extend(_format_scale(score))

    lines.extend(["## Per-expression findings", ""])
    for analysis in report.analyses:
        lines.append(f"### {analysis.action}  ({analysis.status}, {analysis.confidence})")
        if analysis.affected_side and analysis.affected_side != "unknown":
            lines.append(f"Affected side: **{analysis.affected_side}**")
        for observation in analysis.observations:
            lines.append(f"- {observation}")
        clinical_uncertainties = [
            note
            for note in analysis.uncertainties
            if not note.startswith(
                ("Model response named model", "Model response named prompt version")
            )
        ]
        if clinical_uncertainties:
            lines.append("- Uncertainties: " + "; ".join(clinical_uncertainties))
        lines.append("")

    lines.extend(["## Consistency checks", ""])
    for key, value in report.consistency.items():
        lines.append(f"- **{key}**: {value}")
    if report.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in report.notes)
    lines.append("")
    return "\n".join(lines)


def auto_approve_for_demo(manifest: ReviewManifest, reviewer: str = "demo-reviewer") -> ReviewManifest:
    """Approve a manifest for a local demo/test run (never for clinical use)."""
    if not manifest.candidates:
        raise ReviewError("no candidates to approve")
    return approve_manifest(manifest, reviewer)
