# Skill: Exam Segmentation (locate rest + 12 expression attempts)

**Use when:** turning one examination video into reviewable action candidates.
**Produce:** `manifest.json` (a `ReviewManifest`) + one clip and 3 keyframes per
candidate. Then stop for human review.

**Do not:** score expressions here, invent attempts, merge repeated attempts, or
continue past the review gate.

---

## 1. Inputs

| Input | Required | Notes |
|---|---|---|
| video path | yes | single frontal face, 20 s-5 min, ideally 40-90 s |
| `AgentConfig` | yes | `fps=10.0`, `landmarker_path=face_landmarker.task`, optional `asr_python` |
| face_landmarker.task | yes for visual branch | copied to ASCII cache before load |
| ffmpeg | for clips/audio | if missing: no clips -> cannot review -> stop with a clear error |
| faster-whisper env | optional | ASR is a weak prior; absence is normal |
| affected side / severity | optional | context only; never used to label clips |

Canonical labels (13 states, `rest` + 12 actions, frozen):
`rest`, `raise_eyebrows`, `gentle_eye_closure`, `forced_eye_closure`,
`repeated_blinking`, `gentle_smile`, `big_smile`, `puff_cheeks`,
`nose_wrinkle`, `raise_upper_lip`, `depress_lower_lip`, `platysma`, `lip_pucker`.

## 2. Pipeline steps

1. **Probe + QC.** Duration, fps, resolution, audio track, face count, face
   box, blur, brightness, head pose. `warn` proceeds with a note; `fail` stops
   unless a human override is recorded. Never analyse a `fail` silently.
2. **Audio branch (optional).**
   - Extract 16 kHz mono WAV (`ffmpeg -vn -ac 1 -ar 16000 -c:a pcm_s16le`).
   - If `asr_python` is configured, run `asr_worker.py` in that interpreter and
     read its JSON segments (`start`, `end`, `text`, optional `speaker`).
   - Map command text to a canonical action using
     [`reference/asr_commands.md`](../../reference/asr_commands.md). Keep the raw
     text, mapped action and confidence in every `AudioCommand`.
   - No audio / no ASR / no match are normal outcomes, not errors.
3. **Visual branch.** Extract 478 landmarks at `config.fps` (see
   [`../mediapipe_landmarks/SKILL.md`](../mediapipe_landmarks/SKILL.md)), build
   normalised features, and derive a rest baseline from low-motion frames.
4. **Action detection.** For each action template, compute the deviation of its
   primary features from baseline; contiguous windows above threshold become
   candidate intervals. Repeated bursts of the same action become separate
   attempts (`attempt_index` 1, 2, ...).
5. **Fusion.** Combine visual and audio evidence (rules in section 4).
6. **Qwen4 video pass (optional, only when local evidence is incomplete).**
   Send the whole video once at low fps (4-6) with `reasoning_effort=none`, a
   canonical action list and a strict JSON schema. Use it to find missed actions
   or split crowded windows, not to re-label every clip. For a missing action or
   a boundary dispute, send only the relevant **trimmed window** in a second
   call; never send the full video once per action. Store the pass name in
   `notes` and set `provenance.qwen=true`.
7. **Clip export.** Pad 0.4 s each side, re-encode (`libx264`, `yuv420p`,
   `-movflags +faststart`) to `clips/<action>_<attempt>.mp4`; export
   `frames/<candidate_id>/onset.jpg|peak.jpg|offset.jpg`.
8. **Write `manifest.json`** with `status="pending_review"` and **stop**.

## 3. Candidate schema (`ActionCandidate`)

Every candidate must satisfy this shape (mirrors `src/fp/agent/models.py`):

```json
{
  "candidate_id": "c001",
  "action": "gentle_smile",
  "start_sec": 12.1,
  "end_sec": 17.4,
  "confidence": 0.78,
  "audio_confidence": 0.91,
  "visual_confidence": 0.74,
  "source": "fusion",
  "asr_text": "give me a gentle smile",
  "feature_summary": {"mouth_width_delta": 0.18, "lip_corner_lift_left": 0.05},
  "attempt_index": 1,
  "review_status": "pending",
  "clip_path": "clips/gentle_smile_01.mp4",
  "keyframes": ["frames/c001/onset.jpg", "frames/c001/peak.jpg", "frames/c001/offset.jpg"],
  "notes": "",
  "provenance": {
    "audio": true,
    "mediapipe": true,
    "qwen": true,
    "details": {
      "audio": "overlapping ASR command",
      "mediapipe": "overlapping visual candidate",
      "qwen": "full-video pass / targeted window"
    }
  }
}
```

Rules:

- `action` must be one of the 13 canonical labels.
- `start_sec < end_sec`; both inside the video duration.
- `confidence` is the fused confidence; keep `audio_confidence` and
  `visual_confidence` separately so reviewers can see the evidence mix.
- `source` is `audio`, `visual`, `fusion` or `manual`.
- `attempt_index` starts at 1 within each action; never dedupe attempts.
- `clip_path`/`keyframes` may be empty only if clip export failed, and then a
  note is mandatory.
- `provenance` records **which stage found/refined the clip**: `audio` (coarse
  ASR range), `mediapipe` (local visual candidate) and `qwen` (video-model pass).
  The review page shows these as `audio + mediapipe + qwen`. Do not omit it when
  a cloud model was used.

## 4. Fusion and priority rules

Audio is a **weak prior**; visual movement is the primary evidence.

| Situation | Label | Confidence | Notes |
|---|---|---|---|
| visual candidate + overlapping audio command, same action | visual label | raise visual, keep audio | `source="fusion"` |
| visual candidate + overlapping audio, different actions | **visual** label | lower both; cap at 0.6 | record both labels + times |
| audio command only, no visual window | audio label | cap at 0.4 | `source="audio"`, note "audio-only candidate" |
| visual window only, no audio | visual label | as measured | `source="visual"` |
| neither | no candidate | -- | missing data, not an error |
| two events closer than 1 s for the same action | one attempt | -- | widen interval instead of splitting |
| overlapping different actions | keep both only if different regions; else keep stronger | lower confidence | note the ambiguity |

Additional priority/tie-breakers:

1. **Forced vs gentle closure:** "tight/squeeze/hard/force/maximum" -> forced;
   "gently/soft/relax" -> gentle; if both present, choose forced and note.
2. **Big vs gentle smile:** teeth visible + broad corner excursion -> big;
   closed-lip moderate lift -> gentle. If unclear, keep the two states
   separate and let review decide.
3. **Nose wrinkle vs raise upper lip:** nasal-dominant motion -> nose wrinkle;
   upper-lip-dominant with little nasal involvement -> raise upper lip.
4. **Puff cheeks vs lip pucker:** cheek inflation + lip seal -> puff; lip
   protrusion with no inflation -> pucker.
5. **Repeated blinking vs single blink:** repeated requires >=3 complete
   open-close cycles within 5 s and must be measured at native frame rate.
6. Contiguous same-action windows separated by <0.5 s are merged; attempts
   separated by a return to rest are kept separate.
7. **Reviewer-confirmed corrections (2026-12-14):**
   - `gentle_smile` starts at the first visible commissure/cheek lift. Long
     neutral/speech lead-ins must be trimmed (e.g. 16.0-18.5 s was speech in the
     mock video; start at 18.5 s).
   - "Show bottom tooth / bottom teeth" is `depress_lower_lip`, **not**
     `lip_pucker`.
   - "Blow kiss" repeated (e.g. 3 kisses) is `lip_pucker`, **not**
     `puff_cheeks`.
   - Subtle attempts (raise eyebrows, eye closure, nose wrinkle, platysma) are
     valid clips; do not reject them because a single peak frame looks neutral.

### Token-saving escalation ladder

Cheapest evidence first; only escalate when the previous step cannot decide:

1. **ASR coarse range** (local; essentially free): gives a command interval and
   an action prior. Never treat a long merged ASR segment as one action.
2. **MediaPipe localisation** (local): action templates + motion find the
   visually active window and distinguish rest from movement.
3. **Qwen4 full-video pass** (one call, fps 4-6, `reasoning_effort=none`, Base64
   local file): use only to recover actions missing from 1-2, or split crowded
   windows. Keep the prompt tight and require JSON only.
4. **Qwen4 targeted window** (crop ±2 s, fps 6-8): use only for a missing
   action or a boundary dispute. Never re-send the full video per action.
5. **Qwen4 per-clip verification** (3-5 frames): use only when full-video label
   and local evidence conflict; it is a tie-breaker, not the first pass.
6. **Human review** is the final authority. Record the stage in `provenance`.

Severity-adapted: a small, one-sided or deformed movement still counts as an
attempt. Do not require symmetry or full amplitude. The only "not performed"
case is absence of any attempt in a window where a command was given and no
movement of the target region occurred at all -- and even then it is a
`not performed` note, not a deleted candidate.

Rest windows: prefer >=3 low-motion windows (start, middle, end); choose the
most neutral as the baseline. Do not treat speaking/transition frames as rest.

## 5. Clip naming and attempt indexing

- Clip: `clips/<action>_<attempt_index:02d>.mp4`
  e.g. `clips/big_smile_01.mp4`, `clips/big_smile_02.mp4`.
- Candidate id: `c001`, `c002`, ... in chronological order.
- Keyframe folder: `frames/<candidate_id>/`.
- Never reuse a clip path for two candidates; never overwrite an approved clip
  after review.

## 6. Stop for human review (hard gate)

After writing the manifest:

```bash
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json --list
```

The reviewer checks each row (id, action, start/end, confidence, source, ASR
text, clip path) and:

```bash
# fix a wrong label or boundaries
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --edit c001 --label big_smile --start 14.2 --end 20.8

# drop a non-attempt (kept for audit)
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --reject c003 --note "not a real attempt"

# approve the reviewed list (reviewer identity required)
python -m fp.agent review --manifest outputs/agent/<video_id>/manifest.json \
    --approve --reviewer "reviewer initials/ID"
```

Reviewer must verify with the clips: the label matches the movement, boundaries
include onset/peak/return to rest, no real attempt was rejected, and no
non-attempt (speech, preparation, swallow) was approved as an action.

**Do not run `analyze` before `manifest.status == "approved"`.** The orchestrator
enforces this; treat a bypass as a safety incident.

## 7. Failure / fallback matrix

| Failure | Behaviour | Reviewer sees |
|---|---|---|
| no audio track | visual-only candidates | note "audio branch skipped: no audio" |
| ASR unavailable / no text | visual-only | note "ASR unavailable: <reason>" |
| ASR text unmatched | action `None`, no candidate from audio | retained raw text in audio log |
| no face in some frames | landmarks `None`, quality 0 | "not captured" note; affected windows dropped |
| <478 landmarks (no iris) | fall back to eye-corner IOD | note "iris landmarks unavailable" |
| non-ASCII path error | copy model to ASCII cache, chdir | note "ASCII model cache used" |
| ffmpeg missing | stop after manifest? no clips | hard error: "ffmpeg required for clip export" |
| QC fail | stop | QC report + required override |
| very long video (>5 min) | process first N minutes, note truncation | note with original duration |

## 8. Self-check before writing the manifest

- [ ] Every non-rest canonical action appears at least once, or is explicitly
      listed as missing with a reason.
- [ ] No two candidates overlap in time.
- [ ] Every candidate has `clip_path` + onset/peak/offset keyframes (or a note).
- [ ] Every candidate's `attempt_index` is unique per action and starts at 1.
- [ ] Every candidate has `provenance` showing audio / mediapipe / qwen stages.
- [ ] `manifest.status == "pending_review"`.
- [ ] No scores, observations or diagnoses are written at this stage.
