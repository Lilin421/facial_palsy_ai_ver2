# Facial-Palsy Grading Agent -- Handbook

**Status:** P1 agent knowledge base. This file is the entry point for any agent
or engineer operating the pipeline. Everything here is English; canonical
labels, item ids and file contracts are frozen by `src/fp/core/labels.py` and
`src/fp/scales/items.py`.

**Scope:** research / clinical decision support for **standardised frontal
facial-nerve examination videos** (rest + 12 expressions, 40-90 s). The agent
locates attempts, measures what it can, analyses one clip per action, and
assembles three scale reports **for a clinician to review**. It does not
diagnose, does not recommend treatment, and never publishes a final score
without a human sign-off.

---

## 1. Architecture

```
video
  -> QC / probe (duration, fps, audio, single-face check)
  -> audio branch: 16 kHz WAV -> ASR (optional) -> LLM semantic alias map -> command label
  -> visual branch: 478 landmarks @ ~10 fps -> normalised features -> motion
  -> fusion: overlapping audio command + visual motion -> ActionCandidate
  -> clips: <action>_<attempt>.mp4 + onset/peak/offset keyframes
  -> HUMAN REVIEW GATE  (approve / edit / reject candidate list)
  -> per-action analysis (parallel, one ExpressionAnalysis per approved clip)
  -> aggregation + cross-check (deterministic rule engine)
  -> report.json / report.md + evidence
```

The two-stage design is deliberate: cheap geometry (landmarks/motion) decides
*where* to look; the VLM decides *what it sees* and gives per-item observations;
a deterministic rule engine does all arithmetic. Do not collapse the stages and
do not let the VLM compute totals.

**Canonical entrypoint:** `python scripts/run_workflow.py prepare|analyze|run|status`
(see `docs/18_unified_workflow.md`). It runs audio/MediaPipe + low-fps Qwen4
clipping, stops at the review gate, builds 448px face-crop model inputs (full
frame for platysma), then runs analysis + critic + cross-expression checks and
the deterministic report. Web views: `agent-review.html` and `agent-flow.html`.

The audio branch now uses a **semantic LLM alias map** by default
(`agent/prompts/qwen4_audio_map_v1.txt`, `audio_llm.py`), not regex-only: raw
ASR segments are mapped to canonical actions with aliases such as
`wrinkle nose` / `screw up nose`, `raise top lip` / `show top lip`, and a
sequence/duplicate guard. Deterministic `audio.py` mapping remains as fallback.
See `docs/19_audio_semantic_mapping.md`.

| Stage | Responsibility | Module (status) |
|---|---|---|
| prepare | probe, audio extraction, ASR, landmarks, features, candidates, clips, manifest | `audio.py`, `asr_worker.py`, `mediapipe.py`, `features.py`, `candidates.py`, `clips.py` (**implemented**) |
| review | human gate; edit/reject/approve; persistence | `review.py` and `orchestrator.py` (**implemented**) |
| analyze | one analysis per approved clip, parallel, retry/escalate | `analyze.py` (**implemented**) |
| critic | precision-first re-review of flagged clips with video + MediaPipe evidence + examples; agree/downgrade/recheck/insufficient | `critic.py`, `skills/critic/SKILL.md`, `qwen4_precision_pipeline.py` (**implemented**) |
| report | map observations to scale items, deterministic totals, consistency checks | `aggregate.py` (**implemented**), `fp/scales/` (**implemented**) |
| config | run configuration | `src/fp/agent/config.py` (**implemented**) |
| CLI | `python -m fp.agent prepare/review/analyze/report` | `cli.py`/`orchestrator.py` (**implemented**; see section 5) |

The shared dataclasses in `src/fp/agent/models.py` are the stage-to-stage
contract: `AudioCommand`, `LandmarkFrame`, `FeatureFrame`, `ActionCandidate`,
`ReviewManifest`, `ExpressionAnalysis`, `AggregatedReport`. JSON shapes are in
[`reference/schemas.md`](reference/schemas.md).

## 2. State machine

```
prepared -> pending_review -> approved -> analyzed -> reported
                 |                |
                 +-- rejected ----+ (stop; do not analyse)
```

State is persisted, per video, under `outputs/agent/<video_id>/`:

```
manifest.json     # ReviewManifest: candidates, status, reviewer, reviewed_at (append-only decisions live here)
clips/            # <action>_<attempt>.mp4
frames/           # <candidate_id>/onset.jpg | peak.jpg | offset.jpg
analyses/         # <action>_<attempt>.json : ExpressionAnalysis
report.json       # AggregatedReport
report.md         # human-readable version
```

Invariants:

1. `analyze` refuses to run unless `manifest.status == "approved"` and at least
   one non-rejected candidate exists (`review.ensure_approved`). This is a hard
   gate, not a warning.
2. Review decisions are explicit in the manifest; edits set
   `source="manual"` and `review_status="edited"` rather than silently changing
   the original detector output (the previous state remains in run artifacts).
3. A run is resumable: if it stops at the review gate, restarting `prepare`
   reuses existing artifacts or writes a fresh manifest; `review` then resumes.
4. `report` may be re-run from `analyses/` + `manifest.json` without calling the
   VLM again; totals must be identical (deterministic rule engine).
5. Every scored item must point at a clip and evidence frame(s) or be explicitly
   `missing`.

## 3. Stage contracts

### 3.1 prepare

**Preconditions:** input video exists; `face_landmarker.task` present (or an
ASCII cache copy); ffmpeg available for clip export / audio (optional for
visual-only runs).

**Must do:**

1. Probe metadata (duration, fps, size, audio track) and run QC. A `warn`
   proceeds with a note; a `fail` refuses unless a human override is recorded.
2. Extract audio if present (16 kHz mono WAV) and run ASR **only** if configured.
   ASR failure is a degradation, never a crash.
3. Extract 478 landmarks at `config.fps` with the ASCII-path fix (see
   `skills/mediapipe_landmarks/SKILL.md`).
4. Derive normalised features against a rest baseline and compute motion energy.
5. Build `ActionCandidate`s by fusing audio commands (weak prior) with visual
   motion; assign `attempt_index` per action; keep every attempt. **Optional
   Qwen4 pass:** when local evidence is incomplete, send the whole video once at
   fps 4-6 (`reasoning_effort=none`) or only the relevant trimmed window; never
   re-send the full video per action. Record `provenance` = which stage found
   the clip (`audio` / `mediapipe` / `qwen`).
6. Export one clip per candidate (around the attempt, padded 0.4 s, re-encoded)
   plus onset/peak/offset keyframes.
7. Write `manifest.json` with `status="pending_review"` and stop.

**Output:** `manifest.json`, `clips/`, `frames/`.
**Never:** invent a missing action, merge repeated attempts, or mark a weak
attempt as "not performed" -- a one-sided or small movement is still an attempt.

### 3.2 review (human gate)

**Preconditions:** `manifest.json` exists with `status="pending_review"`.

The reviewer sees candidate id, action, start/end, confidence, provenance
(`audio` / `mediapipe` / `qwen`), ASR text, clip path, notes. They may:

- approve the whole list;
- edit a label and/or boundaries;
- reject a candidate (kept in the manifest for audit);
- add free-text notes.

`--approve` requires a reviewer identity. Pending candidates are treated as
approved only when the reviewer explicitly approves the list.
**Output:** `manifest.status="approved"`, `reviewer`, `reviewed_at`, plus
`review.json` audit entries.

### 3.3 analyze

**Preconditions:** manifest approved; every candidate used has `clip_path` and
keyframes.

**Must do:**

1. Analyse only approved, non-rejected candidates.
2. For each clip, load the action skill, the rest reference, the scale
   references and the relevant synthetic examples.
3. Produce exactly one `ExpressionAnalysis` per candidate: status, affected
   side, observations (feature + side + action), `regional_scores` (core keys
   only, fixed ranges), evidence frames, uncertainties, confidence, model,
   prompt version.
4. Run clips concurrently (`max_workers`); isolate per-clip failures so one bad
   clip cannot abort the batch.
5. Retry once with examples/reference when confidence is low; if still low mark
   `status="low_confidence"`. Never fabricate movement, never guess a score.
6. Never compute scale totals here.
7. **Normal-first:** `movement_0_5` is primarily a symmetry/reduced-excursion
   grade. **Only 5 is normal; 4 is mild but definite abnormality.** Default to 5
   when there is no reproducible asymmetry. A single frame, glasses/lighting,
   head turn, or natural asymmetry is not `4/3`; if a clinician would say
   "normal", score 5.
8. **Synkinesis is unilateral and ipsilateral to the affected side.** Bilateral
   effort (both eyes narrowing during smile/nose wrinkle, both mouth corners
   during forced closure) is 0; contralateral movement is not synkinesis.
9. Side labels are image-side; camera mirroring is not assumed. A conflicting
   side across clips becomes `mixed/unknown`, not a unilateral diagnosis. See
   `skills/cross_expression_consistency/SKILL.md` for the cross-expression
   consensus and synkinesis-type rules.

**Output:** `analyses/<action>_<attempt>.json`.

### 3.4 report

**Preconditions:** all analyses for approved candidates exist (individual
failures represented as `status="failed"`).

**Must do:**

1. Map per-action observations to Sunnybrook items, Sydney branches and HB
   supporting findings using [`reference/scales.md`](reference/scales.md) and
   [`skills/score_aggregation/SKILL.md`](skills/score_aggregation/SKILL.md).
2. Compute all totals **only** with `fp.scales` builders; validate with
   `fp.scales.validate_scores`.
3. Apply the isolated-abnormality rule and the missing-data rules.
4. Emit `AggregatedReport` (`report.json`) + `report.md` with per-item values,
   evidence links, confidence, missing items, consistency notes and version
   metadata.
5. Mark the report `provisional` whenever any required item is missing. When
   the isolated-abnormality rule fires, cap confidence at `moderate` and add the
   review note instead of upgrading severity.

**Never:** interpolate a missing item, trust a model-provided total, add Sydney
synkinesis into the 0-15 movement total, or publish without human review.

## 4. What is human-reviewed vs automated

| Decision | Automated? | Human review required |
|---|---|---|
| Video QC (pass/warn/fail) | yes | override a `fail` with a recorded reason |
| Candidate boundaries / labels | proposed by fusion | **yes** (approve/edit/reject) |
| Whether one noisy clip is an artefact | flagged by rule | **yes** |
| Per-item observations and raw item scores | VLM proposal | yes, before final sign-off |
| Scale totals | deterministic rule engine | yes (approve/reject/amend) |
| HB grade | deterministic P1 rule table | **yes** (always confirm) |
| Report publication | blocked until approval | **yes** |

The agent's job is to make human review fast and auditable, not to replace it.

## 5. How to run

Prerequisites:

- Python 3.11+; `PYTHONPATH=src` (or an installed package).
- `face_landmarker.task` in the repo root (do not download it at runtime).
- Optional: ffmpeg on PATH; a separate Python env with `faster-whisper` for ASR;
  a reachable vLLM endpoint for `--vlm openai_compat`.
- `--vlm mock` mode must always work offline without GPU.

### 5.1 CLI contract (one video at a time)

```bash
# Stage 0: environment check (ffmpeg, model, ASR, skills, optional endpoint)
python -m fp.agent doctor --asr-python <HOME>/fp_asr_venv/Scripts/python.exe

# Stage 1: prepare (writes outputs/agent/<video_id>/manifest.json, then stops)
python -m fp.agent prepare --video data/video/mock_video.mp4 --out outputs/agent

# Stage 2: human review
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json --list
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --edit c001 --label big_smile --start 14.2 --end 20.8
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --reject c003 --note "not a real attempt"
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --approve --reviewer "reviewer initials/ID"

# Stage 3: analyse approved clips (parallel; mock or vLLM endpoint)
python -m fp.agent analyze --manifest outputs/agent/<video_id>/manifest.json --vlm mock
python -m fp.agent analyze --manifest outputs/agent/<video_id>/manifest.json \
    --vlm openai_compat --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen4-35B-A3B-FP8

# Stage 4: rebuild the report from existing analyses (deterministic; no network)
python -m fp.agent report --manifest outputs/agent/<video_id>/manifest.json
```

`python -m fp.agent ...` is the implemented agent CLI (`src/fp/agent/cli.py` +
`orchestrator.py`). `analyze` already writes `report.json` and `report.md`;
`report` is only for rebuilding them after a manual edit.

### 5.1b Visual review gate

```powershell
python web/serve.py
# http://127.0.0.1:8080/agent-review.html
```

The page lists `outputs/agent/*/manifest.json`, plays each exported clip, shows
keyframes, and writes edits/rejections/approval through
`POST /api/agent/review`. Editing or rejecting a candidate resets the manifest
to `pending_review`; the clinician must re-approve before analysis.

### 5.2 Python API

```python
from pathlib import Path

from fp.agent.review import (
    approve_manifest, edit_candidate, format_table,
    load_manifest, reject_candidate, save_manifest,
)

path = Path("outputs/agent/<video_id>/manifest.json")
manifest = load_manifest(path)
print(format_table(manifest))

edit_candidate(manifest, "c001", label="big_smile", start_sec=14.2, end_sec=20.8)
reject_candidate(manifest, "c003", notes="not a real attempt")
approve_manifest(manifest, reviewer="reviewer initials/ID")
save_manifest(manifest, path)
```

Planned functions (same stage contracts): `fp.agent.orchestrator.run_agent`,
`fp.agent.audio.transcribe_commands`, `fp.agent.mediapipe.extract_landmarks`,
`fp.agent.candidates.build_candidates`, `fp.agent.analyze.analyze_candidates`,
`fp.agent.aggregate.aggregate_analyses`.

### 5.3 Configuration

Use `fp.agent.config.AgentConfig`:

```python
from fp.agent.config import AgentConfig

cfg = AgentConfig(video="data/video/mock_video.mp4")
print(cfg.to_dict())
# enable ASR (separate env with faster-whisper):
cfg = AgentConfig(asr_python="<HOME>/fp_asr_venv/Scripts/python.exe", asr_model="tiny.en")
# call the self-hosted endpoint:
cfg = AgentConfig(
    vlm_mode="openai_compat",
    vlm_base_url="http://127.0.0.1:8000/v1",
    vlm_model="Qwen/Qwen4-35B-A3B-FP8",
)
```

| Field | Default | Meaning |
|---|---|---|
| `video` | `data/video/mock_video.mp4` | input examination video |
| `out_dir` | `outputs/agent` | artifact root (`<out_dir>/<video_id>/`) |
| `landmarker_path` | `face_landmarker.task` | MediaPipe model (copied to ASCII cache) |
| `asr_python` | `""` (disabled) | interpreter with `faster-whisper`; `FP_ASR_PYTHON` may override |
| `asr_model` | `tiny.en` | faster-whisper model name (cached locally) |
| `vlm_mode` | `mock` | `mock` or `openai_compat` |
| `vlm_base_url` | `http://localhost:8000/v1` | OpenAI-compatible endpoint |
| `vlm_model` | `Qwen/Qwen4-35B-A3B-FP8` | served model name |
| `vlm_api_key` | `EMPTY` | bearer token (vLLM accepts `EMPTY`) |
| `fps` | `10.0` | landmark sampling rate |
| `max_workers` | `4` | concurrent analyses |
| `review_required` | `true` | hard human gate |
| `language` | `en` | command / output language |

## 6. Reading order for an agent

1. This handbook.
2. `skills/exam_segmentation/SKILL.md` -- how candidates are found and reviewed.
3. `skills/mediapipe_landmarks/SKILL.md` -- how landmarks are extracted.
4. `skills/expression_analysis/SKILL.md` -- how one clip is analysed.
5. `skills/score_aggregation/SKILL.md` -- how items become scale reports.
6. `skills/actions/<action>.md` -- the only action-specific scoring guide.
7. `reference/action_definitions.md` -- operational definitions, confusions.
8. `reference/scales.md` -- item ids, ranges, formulas, directions.
9. `reference/asr_commands.md` -- command lexicon and fuzzy mapping.
10. `reference/mediapipe_api.md` -- runnable landmark/feature code.
11. `reference/schemas.md` -- JSON contracts for every stage.
12. `examples/README.md` + the five synthetic examples.

## 7. Safety limits (hard rules)

1. **Not a diagnosis.** No aetiology, prognosis, treatment or severity claims
   beyond the observable scale items. Output is "observations + item scores for
   review".
2. **No invented validated scores.** Every number comes from an observation or a
   deterministic formula. Mapping rules that are not validated (e.g. the P1
   1-5 to 0-3 Sydney crosswalk) must be labelled as a project operational
   mapping and capped in confidence.
3. **No arithmetic by the model.** The VLM reports raw item observations only;
   `fp.scales` computes totals. A model-provided total is overridden and the
   override is recorded.
4. **Missing is not normal, and "not captured" is not "not performed".**
   Distinguish `attempted but no movement`, `attempted but reduced`,
   `not performed`, `not captured`, and `unreadable`. Never fill a missing item
   silently.
5. **Attempt first.** A small, one-sided, deformed or partial movement still
   counts as an attempt (severity-adapted). Severe cases (HB IV-VI) are in
   scope and must not be excluded.
6. **No normal-face template.** Compare with the patient's own rest baseline and
   contralateral side; left/right means the patient's anatomical side, not
   camera position.
7. **Isolated-abnormality rule.** One abnormal action + normal rest + no
   synkinesis must not drive a severe grade: flag `isolated_abnormality`, cap
   confidence at `moderate`, note it, and let the reviewer decide.
8. **Human sign-off required.** The agent never publishes final scores on its
   own. Any override is recorded with reviewer, time and reason.
9. **Privacy.** No patient videos, names, hospital IDs or derived full-face
   images are committed. Examples in this directory are synthetic.
10. **Network.** No network calls except the explicitly configured VLM endpoint
    (and only in `openai_compat` mode). ASR runs locally.
11. **Determinism.** Same video + same config + same model/prompt versions must
    reproduce the same item scores and totals. Record model id, prompt version
    and rule version in every report.

## 8. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| MediaPipe raises "Unable to open file" | non-ASCII path to model or cwd | copy model to ASCII cache, `chdir` there (see mediapipe skill) |
| No face / <478 points | occlusion, profile, small face | candidate quality 0; skip clip, record "not captured" |
| ASR empty | no audio, no faster-whisper, wrong `asr_python` | visual-only run; never invented commands |
| No candidate for an action | weak/unusual movement, missing command | missing data by action, not an error |
| `manifest is not approved` | review gate not completed | run review `--approve` with reviewer |
| VLM timeout / bad JSON | endpoint/GPU issue, prompt drift | retry once, then mark clip failed; batch continues |
| Score mismatch in validation | invalid item value or 0-18 confusion | inspect `fp.scales.validate_scores` issues; never auto-fix |

## 9. Related, already-implemented code

- `src/fp/core/labels.py` -- 13 canonical labels, Sydney branch names.
- `src/fp/core/models.py` -- `VideoMeta`, `QcReport`, `Segment`, `ItemScore`,
  `ScaleScore`, `GTComparison`, `CaseResult`.
- `src/fp/scales/` -- HB / Sunnybrook / Sydney builders, `validate_scores`,
  `compare_gt`.
- `src/fp/agent/review.py` -- review gate logic used by the agent CLI.
- `docs/11_agent_architecture.md` -- original architecture and task split.
- `docs/03_requirements_v0.3.md` sections 4.3 (action definitions) and 4.4
  (scale facts) -- the clinical source of truth for this knowledge base.
