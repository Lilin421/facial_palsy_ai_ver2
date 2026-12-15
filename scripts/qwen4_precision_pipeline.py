"""Precision-first Qwen4 pipeline: analysis -> critic -> cross-check -> report.

Rules (2026-12-14):
- only movement_0_5 = 5 is normal; 4 is mild but definite abnormality;
- clinical-significance gate (normal-first);
- critic pass on every flagged clip (movement < 5, asymmetry >= 0.3, synk >= 1,
  low confidence, failed);
- normalized MediaPipe evidence is supplied to the critic for flagged clips;
- synkinesis is unilateral + ipsilateral; bilateral effort / contralateral -> 0;
- cross-expression side consensus: >=2 clear same-side votes, no opposite side;
  otherwise none/mixed;
- thresholds: abnormal if movement <= 4 or asymmetry >= 0.3.

Writes a NEW run directory; never overwrites the v3 analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.agent.aggregate import aggregate_analyses  # noqa: E402
from fp.agent.analyze import OpenAICompatAnalyzer, analyze_candidates  # noqa: E402
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.critic import run_critic  # noqa: E402
from fp.agent.mediapipe_evidence import build_mediapipe_evidence  # noqa: E402
from fp.agent.models import ExpressionAnalysis  # noqa: E402
from fp.agent.orchestrator import render_report_markdown  # noqa: E402
from fp.agent.review import load_manifest  # noqa: E402
from fp.core.jsonio import dump_json  # noqa: E402

EXCLUDE_SIDE_ACTIONS = {"rest", "nose_wrinkle", "platysma", "repeated_blinking"}
VALID_SIDES = {"left", "right", "bilateral", "none", "unknown"}


def _normal_analysis(first: ExpressionAnalysis, reason: str, confidence: str = "high") -> ExpressionAnalysis:
    if first.action == "rest":
        scores = {"rest_eye_0_2": 0, "rest_cheek_0_2": 0, "rest_mouth_0_2": 0, "asymmetry_0_1": 0.0}
    else:
        scores = {"movement_0_5": 5, "asymmetry_0_1": 0.0, "synkinesis_0_3": 0}
    return replace(
        first,
        status="ok",
        affected_side="none",
        regional_scores=scores,
        confidence=confidence if confidence in {"high", "moderate", "low"} else "moderate",
        observations=[f"Critic override to normal: {reason}"],
        uncertainties=list(first.uncertainties) + ["Critic pass downgraded this clip to normal (clinically not significant)."],
    )


def _apply_critic(first: ExpressionAnalysis, critic: dict[str, Any]) -> ExpressionAnalysis:
    verdict = str(critic.get("verdict", "insufficient")).lower()
    reason = str(critic.get("reason", "")).strip() or "critic gave no reason"
    if verdict == "agree":
        return first
    if verdict == "insufficient":
        return replace(
            first,
            status="low_confidence",
            confidence="low",
            uncertainties=list(first.uncertainties) + [f"Critic: insufficient evidence ({reason}); needs human/higher-fps review."],
        )
    if verdict == "downgrade":
        if not critic.get("clinically_significant", False) or critic.get("normal_variant", False):
            return _normal_analysis(first, reason, str(critic.get("confidence", "moderate")))
        scores = dict(first.regional_scores)
        try:
            if "suggested_movement_0_5" in critic and critic["suggested_movement_0_5"] is not None:
                scores["movement_0_5"] = max(1, min(5, int(critic["suggested_movement_0_5"])))
            if "suggested_asymmetry_0_1" in critic and critic["suggested_asymmetry_0_1"] is not None:
                scores["asymmetry_0_1"] = max(0.0, min(1.0, float(critic["suggested_asymmetry_0_1"])))
            if "suggested_synkinesis_0_3" in critic and critic["suggested_synkinesis_0_3"] is not None:
                scores["synkinesis_0_3"] = max(0, min(3, int(critic["suggested_synkinesis_0_3"])))
        except (TypeError, ValueError):
            return replace(first, uncertainties=list(first.uncertainties) + [f"Critic suggested invalid scores ({reason}); kept first pass."])
        side = str(critic.get("suggested_affected_side", first.affected_side)).lower()
        if side not in VALID_SIDES:
            side = first.affected_side
        observations = critic.get("suggested_observations")
        if not isinstance(observations, list) or not observations:
            observations = list(first.observations) + [f"Critic downgrade: {reason}"]
        else:
            observations = [str(item) for item in observations]
        return replace(
            first,
            affected_side=side,
            regional_scores=scores,
            observations=observations,
            confidence=str(critic.get("confidence", "moderate")) if critic.get("confidence") in {"high", "moderate", "low"} else "moderate",
            uncertainties=list(first.uncertainties) + [f"Critic downgrade: {reason}"],
        )
    return first


def _apply_synk_rule(
    analysis: ExpressionAnalysis,
    critic: dict[str, Any] | None,
    final_side: str,
) -> tuple[ExpressionAnalysis, str | None]:
    """Enforce unilateral + ipsilateral synkinesis; return changed analysis + note."""
    synk = int(analysis.regional_scores.get("synkinesis_0_3", 0) or 0)
    if synk <= 0:
        return analysis, None
    critic = critic or {}
    note = None
    if final_side not in {"left", "right"}:
        note = f"synkinesis_0_3 {synk}->0: no confirmed unilateral affected side ({final_side})"
    elif critic.get("is_bilateral_effort") or critic.get("is_contralateral"):
        note = f"synkinesis_0_3 {synk}->0: bilateral effort / contralateral, not unilateral ipsilateral synkinesis"
    else:
        cside = str(critic.get("synkinesis_side", "")).lower()
        if cside in {"bilateral", "none", "unknown"} and cside != "":
            note = f"synkinesis_0_3 {synk}->0: critic side={cside}"
        elif cside in {"left", "right"} and cside != final_side:
            note = f"synkinesis_0_3 {synk}->0: critic side={cside} != affected side={final_side}"
        else:
            text = " ".join(analysis.observations).lower()
            if "bilateral" in text or "both eyes" in text or "both mouth" in text or "both corners" in text:
                note = f"synkinesis_0_3 {synk}->0: observation says bilateral effort"
            elif final_side == "left" and "image-right" in text and "image-left" not in text:
                note = f"synkinesis_0_3 {synk}->0: observation is image-right (contralateral)"
            elif final_side == "right" and "image-left" in text and "image-right" not in text:
                note = f"synkinesis_0_3 {synk}->0: observation is image-left (contralateral)"
    if note is None:
        return analysis, None
    scores = dict(analysis.regional_scores)
    scores["synkinesis_0_3"] = 0
    uncertainties = list(analysis.uncertainties) + [note]
    return replace(analysis, regional_scores=scores, uncertainties=uncertainties), note


def _side_consensus(analyses: list[ExpressionAnalysis]) -> dict[str, Any]:
    votes = []
    for item in analyses:
        if item.action in EXCLUDE_SIDE_ACTIONS:
            continue
        movement = item.regional_scores.get("movement_0_5")
        asym = item.regional_scores.get("asymmetry_0_1")
        if item.affected_side in {"left", "right"} and movement is not None and asym is not None:
            if movement <= 4 and asym >= 0.3 and item.confidence in {"high", "moderate"}:
                votes.append({"action": item.action, "side": item.affected_side, "movement": movement, "asymmetry": asym})
    left = [v for v in votes if v["side"] == "left"]
    right = [v for v in votes if v["side"] == "right"]
    if left and right:
        side = "mixed"
    elif len(left) >= 2:
        side = "left"
    elif len(right) >= 2:
        side = "right"
    else:
        all_normal = all(
            item.action == "rest"
            or (
                item.regional_scores.get("movement_0_5") == 5
                and float(item.regional_scores.get("asymmetry_0_1", 0) or 0) < 0.3
            )
            for item in analyses
        )
        side = "none" if all_normal else "unknown"
    return {"affected_side": side, "votes": votes, "left_count": len(left), "right_count": len(right)}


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
    parser.add_argument("--out", default=str(ROOT / "outputs" / "agent" / "qwen4_precision_v4"))
    parser.add_argument("--features", default=str(ROOT / "outputs" / "agent" / "mock_video" / "features.json"))
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--video-fps", type=float, default=8.0)
    parser.add_argument("--critic-fps", type=float, default=10.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--critic-max-tokens", type=int, default=2048)
    parser.add_argument("--no-copy-manifest", action="store_true", help="keep the run-dir manifest.json (do not copy model_manifest over it)")
    args = parser.parse_args(argv)

    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("error: DASHSCOPE_API_KEY is not set", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    run_dir = manifest_path.parent
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    candidates = {c.candidate_id: c for c in manifest.candidates}
    cid_by_action = {c.action: c.candidate_id for c in manifest.candidates}
    features = json.loads(Path(args.features).read_text(encoding="utf-8")) if Path(args.features).is_file() else []

    cfg = AgentConfig(vlm_mode="openai_compat", vlm_base_url=args.base_url, vlm_model=args.model, vlm_api_key=key, max_workers=args.workers)
    analyzer = OpenAICompatAnalyzer(
        cfg,
        base_url=args.base_url,
        model=args.model,
        api_key=key,
        timeout_sec=300,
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
        first = analyze_candidates(manifest.candidates, cfg, analyzer=analyzer)
        first_calls = list(analyzer.call_log)
    finally:
        analyzer.close()
    first_elapsed = round(time.time() - started, 2)
    (out / "analyses.first_pass.json").write_text(json.dumps([a.to_dict() for a in first], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"first pass: {len(first)} clips in {first_elapsed}s; calls={len(first_calls)}")

    def flagged(a: ExpressionAnalysis) -> bool:
        # Any non-high confidence is worth an independent look, in addition to
        # the explicit score thresholds below.
        if a.status != "ok" or a.confidence != "high":
            return True
        if a.action == "rest":
            return float(a.regional_scores.get("asymmetry_0_1", 0) or 0) >= 0.3 or int(a.regional_scores.get("rest_eye_0_2", 0) or 0) > 0
        movement = a.regional_scores.get("movement_0_5")
        asym = a.regional_scores.get("asymmetry_0_1")
        synk = a.regional_scores.get("synkinesis_0_3")
        return (
            (movement is not None and int(movement) < 5)
            or (asym is not None and float(asym) >= 0.3)
            or (synk is not None and int(synk) >= 1)
        )

    targets = [a for a in first if flagged(a)]
    print(f"flagged for critic: {len(targets)} -> {[a.action for a in targets]}")
    mediapipe: dict[str, Any] = {}
    for a in targets:
        candidate = next(c for c in manifest.candidates if c.action == a.action)
        if features:
            mediapipe[candidate.candidate_id] = build_mediapipe_evidence(features, candidate.action, candidate.start_sec, candidate.end_sec)
    (out / "mediapipe_evidence.json").write_text(json.dumps(mediapipe, ensure_ascii=False, indent=2), encoding="utf-8")

    def critic_one(a: ExpressionAnalysis, fps: float, extra: str = "") -> dict[str, Any]:
        candidate = next(c for c in manifest.candidates if c.action == a.action)
        return run_critic(
            candidate,
            a,
            mediapipe_evidence=mediapipe.get(candidate.candidate_id),
            base_url=args.base_url,
            model=args.model,
            api_key=key,
            run_dir=run_dir,
            video_fps=fps,
            timeout_sec=300,
            max_tokens=args.critic_max_tokens,
            extra_instruction=extra,
        )

    critic_results: dict[str, dict[str, Any]] = {}
    if targets:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(critic_one, a, args.critic_fps): a
                for a in targets
            }
            for future in as_completed(futures):
                a = futures[future]
                candidate = next(c for c in manifest.candidates if c.action == a.action)
                try:
                    critic_results[candidate.candidate_id] = future.result()
                except Exception as exc:  # noqa: BLE001
                    critic_results[candidate.candidate_id] = {"verdict": "insufficient", "error": str(exc)}
    (out / "critic_results.pass1.json").write_text(json.dumps(list(critic_results.values()), ensure_ascii=False, indent=2), encoding="utf-8")

    # One high-fps critic retry for verdict == recheck.
    rechecks = {
        cid: result
        for cid, result in critic_results.items()
        if result.get("verdict") == "recheck"
    }
    if rechecks:
        print(f"critic recheck: {len(rechecks)} clips")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for cid, result in rechecks.items():
                action = candidates[cid].action
                a = next(item for item in first if item.action == action)
                extra = (
                    "Previous critic verdict was recheck. Re-watch this clip at 12 fps and make a final decision: "
                    "is it normal (5) or pathologically abnormal (4 or worse)? Is any synkinesis truly unilateral and "
                    "ipsilateral? Prefer normal when it is not clinically significant. " + str(result.get("reason", ""))
                )
                futures[pool.submit(critic_one, a, 12.0, extra)] = cid
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    critic_results[cid] = future.result()
                except Exception as exc:  # noqa: BLE001
                    critic_results[cid] = {"verdict": "insufficient", "error": str(exc)}
    (out / "critic_results.json").write_text(json.dumps(list(critic_results.values()), ensure_ascii=False, indent=2), encoding="utf-8")

    # Apply critic results.
    after_critic: list[ExpressionAnalysis] = []
    critic_notes = []
    for a in first:
        cid = cid_by_action.get(a.action, a.action)
        result = critic_results.get(cid)
        updated = _apply_critic(a, result) if result else a
        if result:
            critic_notes.append(
                {
                    "candidate_id": cid,
                    "action": a.action,
                    "verdict": result.get("verdict"),
                    "clinically_significant": result.get("clinically_significant"),
                    "reason": result.get("reason"),
                    "before": {k: a.regional_scores.get(k) for k in ("movement_0_5", "asymmetry_0_1", "synkinesis_0_3")},
                    "after": {k: updated.regional_scores.get(k) for k in ("movement_0_5", "asymmetry_0_1", "synkinesis_0_3")},
                }
            )
        after_critic.append(updated)

    # Cross-expression consistency.
    consensus = _side_consensus(after_critic)
    final_side = consensus["affected_side"]
    synk_notes = []
    final: list[ExpressionAnalysis] = []
    for a in after_critic:
        cid = cid_by_action.get(a.action, a.action)
        updated, note = _apply_synk_rule(a, critic_results.get(cid), final_side)
        if note:
            synk_notes.append({"action": a.action, "note": note})
        final.append(updated)

    report = aggregate_analyses(final, video=manifest.video)
    report.notes.extend(
        [
            "Precision-first run: analysis prompt v3 + independent critic + normalized MediaPipe evidence for flagged clips + cross-expression consistency.",
            "Movement rule: only 5 is normal; 4 is mild but definite abnormality; abnormal if movement <=4 or asymmetry >=0.3.",
            f"Cross-expression side consensus: {final_side} (left_votes={consensus['left_count']}, right_votes={consensus['right_count']}, votes={len(consensus['votes'])}).",
            "Synkinesis rule: unilateral + ipsilateral only; bilateral effort/contralateral = 0; not attributable without a confirmed side = 0.",
            f"Critic flags: {len(targets)}; critic verdicts: " + ", ".join(f"{n['action']}={n['verdict']}" for n in critic_notes),
            "MediaPipe evidence was normalized, supportive only; not a standalone score or diagnosis.",
            "These are precision-first research outputs, not a diagnosis; clinician confirmation is required.",
        ]
    )
    dump_json(report, out / "report.json")
    (out / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    dump_json([a.to_dict() for a in final], out / "analyses.json")
    dump_json([n for n in critic_notes], out / "critic_summary.json")
    dump_json({"side_consensus": consensus, "synk_notes": synk_notes}, out / "cross_check.json")
    if not args.no_copy_manifest:
        try:
            shutil.copy2(manifest_path, out / "manifest.json")
        except OSError:
            pass

    audit = {
        "manifest": str(manifest_path),
        "run_dir": str(out),
        "first_elapsed_sec": first_elapsed,
        "workers": args.workers,
        "video_fps": args.video_fps,
        "critic_fps": args.critic_fps,
        "first_calls": len(first_calls),
        "first_prompt_tokens": sum(int((c.get("usage") or {}).get("prompt_tokens", 0) or 0) for c in first_calls),
        "first_completion_tokens": sum(int((c.get("usage") or {}).get("completion_tokens", 0) or 0) for c in first_calls),
        "flagged": [a.action for a in targets],
        "critic_summary": critic_notes,
        "side_consensus": consensus,
        "synk_notes": synk_notes,
        "scores": {
            name: {"total": getattr(score, "total", None), "synkinesis_total": getattr(score, "synkinesis_total", None), "confidence": getattr(score, "confidence", None)}
            for name, score in (report.scores or {}).items()
        },
        "critic_usage": [
            {"candidate_id": r.get("candidate_id"), "action": r.get("action"), "verdict": r.get("verdict"), "usage": r.get("usage"), "response_id": r.get("response_id"), "elapsed_sec": r.get("elapsed_sec")}
            for r in critic_results.values()
        ],
    }
    (out / "precision_run.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"side consensus: {final_side} (votes={len(consensus['votes'])})")
    for item in final:
        print(f"  {item.action:22s} mv={item.regional_scores.get('movement_0_5')} asym={item.regional_scores.get('asymmetry_0_1')} synk={item.regional_scores.get('synkinesis_0_3')} side={item.affected_side}")
    for name, score in (report.scores or {}).items():
        print(f"{name}: total={getattr(score, 'total', None)} synkinesis={getattr(score, 'synkinesis_total', None)} confidence={getattr(score, 'confidence', None)}")
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
