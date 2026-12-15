"""T7 orchestration: video -> segments -> VLM -> deterministic scores -> JSON."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fp.core.config import AppConfig
from fp.core.jsonio import dump_json, load_json
from fp.core.models import CaseResult, ScaleScore
from fp.ingest import probe_video, run_qc, sample_frames
from fp.scales import (
    build_hb_score,
    build_sunnybrook_score,
    build_sydney_score,
    compare_gt,
    validate_scores,
)
from fp.segment import segment_video
from fp.vlm import VLMError, create_vlm_client, to_scale_score

from .evidence import build_evidence

SCALES = ("HB", "Sunnybrook", "Sydney")


def _build_scores(payloads: Mapping[str, Mapping[str, Any]]) -> list[ScaleScore]:
    """Turn validated VLM payloads into the three rule-engine score sets."""
    hb_items = to_scale_score(payloads["HB"]).items
    sb_items = to_scale_score(payloads["Sunnybrook"]).items
    syd_items = to_scale_score(payloads["Sydney"]).items
    return [
        build_hb_score(hb_items, notes=str(payloads["HB"].get("notes", ""))),
        build_sunnybrook_score(sb_items, notes=str(payloads["Sunnybrook"].get("notes", ""))),
        build_sydney_score(syd_items, notes=str(payloads["Sydney"].get("notes", ""))),
    ]


def _missing_scores(reason: str) -> list[ScaleScore]:
    """Fail soft: emit three provisional score sets when the VLM is unavailable."""
    note = f"VLM unavailable: {reason}"
    return [
        build_hb_score(None, notes=note),
        build_sunnybrook_score(None, notes=note),
        build_sydney_score(None, notes=note),
    ]


def run_case(
    video_path: str | Path,
    *,
    out_dir: str | Path = "outputs",
    config: AppConfig | None = None,
    gt_path: str | Path | None = None,
    vlm_client: Any | None = None,
    scenario: str | None = None,
    sample_fps: float = 2.0,
    max_frames: int = 120,
    use_head_pose: bool = False,
) -> CaseResult:
    """Run the smoke-test pipeline on one video and persist ``case.json``.

    Parameters are deliberately explicit so the CLI, tests and a future batch
    runner share the same code path.  ``scenario`` is only meaningful for the
    mock client (normal / abnormal / severe / missing).
    """
    cfg = config or AppConfig()
    video = Path(video_path)
    out_root = Path(out_dir)
    case_dir = out_root / video.stem
    case_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(video)
    qc = run_qc(meta, use_head_pose=use_head_pose)

    frames = sample_frames(video, fps=sample_fps, max_frames=max_frames)
    segments = segment_video(meta, frames=frames)
    evidence = build_evidence(video, segments, case_dir / "evidence")

    client = vlm_client or create_vlm_client(cfg)
    context = {
        "segments": [segment.to_dict() for segment in segments],
        "video": meta.to_dict(),
        "qc": qc.to_dict(),
    }
    if scenario:
        context["scenario"] = scenario

    payloads: dict[str, Mapping[str, Any]] = {}
    vlm_error: str | None = None
    try:
        for scale in SCALES:
            payloads[scale] = client.score(scale, context)
        scores = _build_scores(payloads)
    except VLMError as exc:  # fail soft: the report still exists, marked provisional
        vlm_error = f"{type(exc).__name__}: {exc}"
        scores = _missing_scores(vlm_error)

    validation_issues = validate_scores(scores)

    gt_comparisons = []
    if gt_path is not None:
        gt = load_json(gt_path)
        if not isinstance(gt, dict):
            raise ValueError(f"GT file must contain a JSON object: {gt_path}")
        gt_comparisons = compare_gt(scores, gt)

    case = CaseResult(
        meta=meta,
        qc=qc,
        segments=segments,
        evidence=evidence,
        scores=scores,
        gt_comparisons=gt_comparisons,
        model_version=getattr(client, "model_id", cfg.vlm_model),
        prompt_version=getattr(client, "prompt_version", "unknown"),
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    dump_json(case, case_dir / "case.json")
    dump_json(
        {
            "video": meta.to_dict(),
            "qc": qc.to_dict(),
            "scale_count": len(scores),
            "segment_count": len(segments),
            "evidence_count": len(evidence),
            "validation_issues": validation_issues,
            "vlm_error": vlm_error,
            "model_version": case.model_version,
            "prompt_version": case.prompt_version,
        },
        case_dir / "run_meta.json",
    )
    if payloads:
        dump_json(payloads, case_dir / "vlm_payloads.json")

    return case
