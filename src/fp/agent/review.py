"""Human review gate for the facial-palsy agent.

The agent is not allowed to run expensive VLM analysis until a clinician has
approved the clip list.  This module implements the file-backed review state:
load/save a :class:`ReviewManifest`, edit one candidate's label/boundaries,
reject a candidate, and approve the manifest.

The CLI in :mod:`fp.agent.cli` is a thin wrapper around these functions so the
same logic can be used from a notebook or a web review page later.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from fp.core.jsonio import dump_json, load_json
from fp.core.labels import is_valid_label

from .models import ActionCandidate, ReviewManifest

__all__ = [
    "ReviewError",
    "load_manifest",
    "save_manifest",
    "format_table",
    "edit_candidate",
    "reject_candidate",
    "approve_manifest",
    "ensure_approved",
]


class ReviewError(ValueError):
    """Raised when a review action would create an invalid manifest."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_manifest(path: str | Path) -> ReviewManifest:
    """Load and validate a review manifest from JSON."""
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ReviewError(f"manifest must be a JSON object: {path}")
    candidates = []
    for raw in payload.get("candidates", []):
        if not isinstance(raw, dict):
            raise ReviewError("each candidate must be a JSON object")
        candidates.append(ActionCandidate(**raw))
    return ReviewManifest(
        video=str(payload.get("video", "")),
        duration_sec=float(payload.get("duration_sec", 0.0)),
        candidates=candidates,
        status=str(payload.get("status", "pending_review")),
        reviewer=payload.get("reviewer"),
        reviewed_at=payload.get("reviewed_at"),
        created_at=str(payload.get("created_at", "")),
        notes=list(payload.get("notes", [])),
    )


def save_manifest(manifest: ReviewManifest, path: str | Path) -> Path:
    """Persist a manifest and return the written path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dump_json(manifest, target)
    return target


def _find(manifest: ReviewManifest, candidate_id: str) -> int:
    for index, candidate in enumerate(manifest.candidates):
        if candidate.candidate_id == candidate_id:
            return index
    raise ReviewError(f"unknown candidate id: {candidate_id}")


def edit_candidate(
    manifest: ReviewManifest,
    candidate_id: str,
    *,
    label: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    notes: str | None = None,
) -> ReviewManifest:
    """Edit one candidate and mark it ``edited``.

    Times are clamped to the video duration; ``start < end`` is enforced.
    """
    index = _find(manifest, candidate_id)
    candidate = manifest.candidates[index]
    new_label = candidate.action if label is None else label.strip()
    if not is_valid_label(new_label):
        raise ReviewError(f"invalid action label: {new_label!r}")

    new_start = candidate.start_sec if start_sec is None else float(start_sec)
    new_end = candidate.end_sec if end_sec is None else float(end_sec)
    if manifest.duration_sec > 0:
        new_start = max(0.0, min(new_start, manifest.duration_sec))
        new_end = max(0.0, min(new_end, manifest.duration_sec))
    if new_end <= new_start:
        raise ReviewError(f"end_sec ({new_end}) must be greater than start_sec ({new_start})")

    updated = replace(
        candidate,
        action=new_label,
        start_sec=round(new_start, 3),
        end_sec=round(new_end, 3),
        notes=(candidate.notes if notes is None else notes),
        review_status="edited",
        source="manual",
    )
    manifest.candidates[index] = updated
    # Any edit invalidates a previous approval: the clinician must re-approve.
    manifest.status = "pending_review"
    manifest.reviewer = None
    manifest.reviewed_at = None
    return manifest


def reject_candidate(
    manifest: ReviewManifest, candidate_id: str, *, notes: str | None = None
) -> ReviewManifest:
    """Mark one candidate as rejected (kept in the manifest for audit)."""
    index = _find(manifest, candidate_id)
    candidate = manifest.candidates[index]
    manifest.candidates[index] = replace(
        candidate,
        review_status="rejected",
        notes=(candidate.notes if notes is None else notes),
    )
    manifest.status = "pending_review"
    manifest.reviewer = None
    manifest.reviewed_at = None
    return manifest


def approve_manifest(
    manifest: ReviewManifest, reviewer: str, *, notes: Iterable[str] | None = None
) -> ReviewManifest:
    """Approve the manifest after human review.

    At least one non-rejected candidate is required.  Pending candidates are
    treated as approved by the reviewer's explicit approval of the list.
    """
    if not reviewer.strip():
        raise ReviewError("reviewer is required")
    usable = [c for c in manifest.candidates if c.review_status != "rejected"]
    if not usable:
        raise ReviewError("cannot approve a manifest with no usable candidates")

    for index, candidate in enumerate(manifest.candidates):
        if candidate.review_status == "pending":
            manifest.candidates[index] = replace(candidate, review_status="approved")
    manifest.status = "approved"
    manifest.reviewer = reviewer.strip()
    manifest.reviewed_at = _now()
    if notes:
        manifest.notes.extend(str(note) for note in notes)
    return manifest


def ensure_approved(manifest: ReviewManifest) -> None:
    """Raise if the manifest has not been approved by a human."""
    if manifest.status != "approved":
        raise ReviewError(
            "manifest is not approved; run `python -m fp.agent review --approve` first"
        )
    if not any(c.review_status != "rejected" for c in manifest.candidates):
        raise ReviewError("manifest has no usable candidates after review")


def format_table(manifest: ReviewManifest) -> str:
    """Return a compact plain-text table for terminal review."""
    lines = [
        f"video: {manifest.video}",
        f"status: {manifest.status}  reviewer: {manifest.reviewer or '-'}  candidates: {len(manifest.candidates)}",
        "",
        f"{'id':8s} {'action':22s} {'start':>7s} {'end':>7s} {'conf':>5s} {'source':8s} {'review':10s} notes",
        "-" * 108,
    ]
    for c in manifest.candidates:
        lines.append(
            f"{c.candidate_id:8s} {c.action:22s} {c.start_sec:7.2f} {c.end_sec:7.2f} "
            f"{c.confidence:5.2f} {c.source:8s} {c.review_status:10s} {c.notes[:34]}"
        )
    return "\n".join(lines)
