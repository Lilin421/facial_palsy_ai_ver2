# Agentic Facial-Palsy Grading: Architecture and Task Split

**Status**: implemented in `src/fp/agent/` + `agent/` (mock video run: `docs/12_agent_run_report.md`)  
**Input**: `data/video/mock_video.mp4` (49.3 s, 1280x720, 29 fps, AAC audio)  
**Landmarker**: `face_landmarker.task` (MediaPipe Tasks, 478 points)  
**Model**: `Qwen/Qwen4-35B-A3B-FP8` (ModelScope cloud GPU; OpenAI-compatible vLLM)
**Reference code**: `<reference-project>` (read-only inspiration; do not copy patient data)

---

## 1. Product shape

The deliverable is a runnable agent, not a single script:

```
video
  -> audio commands + MediaPipe features + coarse motion
  -> fused action candidates
  -> clips named by action
  -> HUMAN REVIEW GATE
  -> per-action analysis in parallel (skills + references + examples)
  -> aggregation and cross-check
  -> report + evidence
```

The agent must be able to stop at the review gate, persist state, and resume
after a clinician edits/approves the clip list.

## 2. Repository layout

```
agent/
  AGENT.md                         # how the agent works; stage/state contract
  skills/
    exam_segmentation/SKILL.md     # audio + MediaPipe + coarse review
    mediapipe_landmarks/SKILL.md   # exact MediaPipe API/code usage
    expression_analysis/SKILL.md   # how to analyze one clip
    actions/<action>.md            # 12 action-specific skills
    score_aggregation/SKILL.md     # final scoring + cross-check
  reference/
    action_definitions.md
    scales.md
    asr_commands.md
    mediapipe_api.md
    schemas.md
  examples/
    README.md
    normal_rest.json
    normal_smile.json
    reduced_left_smile.json
    incomplete_left_eye_closure.json
    normal_pucker.json

src/fp/agent/
  models.py          # shared dataclasses (already created)
  config.py          # AgentConfig
  audio.py           # ASR + command mapping
  asr_worker.py      # standalone faster-whisper worker
  mediapipe.py       # 478-point extraction with ASCII path fix
  features.py        # normalised features + motion
  candidates.py      # audio/visual fusion -> ActionCandidate
  clips.py           # ffmpeg clip export + keyframes
  review.py          # human review gate
  analyze.py         # per-action parallel analysis
  aggregate.py       # three-scale scoring + consistency checks
  orchestrator.py    # state machine
  cli.py             # python -m fp.agent ...
```

## 3. State machine

```
prepared -> pending_review -> approved -> analyzed -> reported
                 |                |
                 +-- rejected ----+ (stop)
```

State is stored in `outputs/agent/<video_id>/manifest.json` and
`review.json`. `run` refuses to analyze unless review status is `approved`.

## 4. Candidate fusion rules

- **Audio**: ASR segments -> command text -> action label via keyword/fuzzy
  mapping (`audio.py`). ASR is a weak prior, never a hard label.
- **MediaPipe**: 478 landmarks at 10 fps -> normalised features.
  Feature families: brow height, EAR, mouth width, lip gap, mouth area,
  lip-corner lift, upper/lower lip height, cheek width, face width.
- **Visual**: baseline from low-motion frames; z-score deviations; action
  templates define primary features/direction; contiguous windows above a
  threshold become candidates.
- **Fusion**:
  - **command-first mode**: when ASR yields short, one-action commands
    (each <= 6 s), each command becomes the candidate spine, with visual
    scores refining its boundaries; strong visual-only candidates for actions
    the doctor did not command are kept as extras;
  - **visual-first fallback**: if ASR merges several instructions into a long
    segment (common with tiny.en), command-first is disabled and overlapping
    audio only boosts/penalises visual candidates;
  - visual candidate + overlapping audio command -> label boosted, source
    `fusion`;
  - audio label only -> candidate with low visual confidence;
  - conflict -> keep visual label, lower confidence, record both in notes;
  - no candidate -> no clip (missing action is data, not an error).
- Every candidate keeps `audio_confidence`, `visual_confidence`, `notes`.
- Severity-adapted: a small/one-sided attempt still counts as an attempt.

## 5. Human review contract

`review.py` commands:

```bash
python -m fp.agent review --manifest outputs/agent/<id>/manifest.json --list
python -m fp.agent review --manifest ... --approve
python -m fp.agent review --manifest ... --edit c001 --label big_smile --start 14.2 --end 20.8
python -m fp.agent review --manifest ... --reject c003 --note "not a real attempt"
```

Review must show: candidate id, action, start/end, confidence, source, ASR text,
clip path, notes. Approval sets `status=approved`, `reviewer`, `reviewed_at`.

## 6. Per-action analysis contract

Each approved clip is analysed by one `ExpressionAnalysis`:

```json
{
  "action": "big_smile",
  "clip_path": "clips/big_smile_01.mp4",
  "status": "ok",
  "affected_side": "left",
  "observations": [
    "Reduced left mouth-corner excursion during Big Smile.",
    "Left nasolabial fold is flatter than the right during Big Smile."
  ],
  "regional_scores": {
    "movement_0_5": 4.0,
    "symmetry_0_1": 0.75,
    "synkinesis_0_3": 1.0
  },
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 17.2, "path": "...jpg", "phase": "peak"}],
  "uncertainties": ["Left eye partially obscured by glasses glare."],
  "model": "Qwen/Qwen4-35B-A3B-FP8",
  "prompt_version": "actions/big_smile@v1"
}
```

`analyze.py` runs approved clips concurrently (`ThreadPoolExecutor`), retries
once with examples/references if confidence is low, and never lets one failed
clip abort the batch.

## 7. Aggregation and cross-check contract

`aggregate.py` maps per-action observations to deterministic scale items:
- Sunnybrook: resting symmetry, 5 voluntary movements, 5 synkinesis items.
- Sydney: 5 branches (0-15) + separate synkinesis (0-3).
- HB: global grade with an explicit rule table + supporting findings.

**Isolated-abnormality rule** (important):
- If exactly one action is abnormal, all others normal, resting normal, and
  no synkinesis -> mark `isolated_abnormality=true`, cap confidence at
  `moderate`, and emit a review note. Do not let one noisy clip alone drive a
  severe HB grade.
- If >=2 regions are abnormal, or resting/synkinesis is abnormal, the finding
  is consistent; no cap.
- Human review can override the rule; the override is recorded.

## 8. Inputs / outputs

Input video: `data/video/mock_video.mp4`  
Landmarker: `face_landmarker.task` (copy to ASCII cache at runtime; MediaPipe
native library cannot open Chinese paths).

Outputs:

```
outputs/agent/<video_id>/
  manifest.json
  review.json
  clips/<action>_<attempt>.mp4
  frames/<candidate_id>/*.jpg
  analyses/<action>.json
  report.json
  report.md
```

## 9. Engineering constraints

- **All new skills, code comments, docstrings and agent-facing docs in English.**
- No network at analysis time except the configured OpenAI-compatible VLM.
- MediaPipe model path must be ASCII at native-load time; the code copies
  `face_landmarker.task` to `~/.cache/fp_agent/face_landmarker.task`.
- ASR is optional: `faster-whisper` may live in a separate venv and be called
  via `FP_ASR_PYTHON`; if unavailable, audio is skipped and visual-only runs.
- Do not commit model weights, patient videos, or `.env`.
- The agent must run in `--mock` mode without GPU/network for tests.
