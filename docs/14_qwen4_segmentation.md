# Qwen4-35B-A3B clipping review: corrected manifest + provenance

**Date**: 2026-12-14  
**API**: Alibaba Cloud Model Studio, OpenAI-compatible endpoint  
**Model**: `qwen4-35b-a3b` (open-source model, **not** `qwen4-max`)  
**Input**: `data/video/mock_video.mp4` (49.3s, 1280x720, 29fps, audio)  
**Scope**: clip segmentation only. **No per-expression clinical analysis.**

> **Update:** the clean reproducible rerun (prompt v2.1, calibrated with the
> reviewer-confirmed anchors) is in [`15_reproducible_clipping_run.md`](15_reproducible_clipping_run.md).
> `qwen4_review_v3` is the current clean rerun; the original `qwen4_review` was
> not overwritten.

---

## 1. What was run

```powershell
$env:DASHSCOPE_API_KEY = "..."
python scripts/qwen4_video_segment.py `
  --video data/video/mock_video.mp4 `
  --transcript outputs/agent/mock_video/audio_commands.json `
  --out outputs/agent/qwen4_segment_pass2 --fps 6

# targeted pass for a missing action (raise_upper_lip)
python scripts/qwen4_video_segment.py `
  --video data/video/mock_video.mp4 `
  --out outputs/agent/qwen4_segment_upperlip --fps 8 --focus "..."

# one targeted smile window (privacy/cost: only 8.5s, not the full video)
python scripts/qwen4_video_segment.py `
  --video outputs/agent/qwen4_review/smile_window.mp4 `
  --out outputs/agent/qwen4_segment_smile --fps 8 --focus "..."
```

The whole video was sent once at fps 6; later passes were targeted at one
missing action or one 8.5s window. That is the token-saving pattern: **ASR
coarse range -> MediaPipe localization -> one Qwen4 full-video pass -> targeted
window only for missing/ambiguous actions**.

## 2. Reviewer corrections applied

The reviewer confirmed that `raise_eyebrows`, `gentle_eye_closure`,
`nose_wrinkle` and `platysma` were labeled correctly (subtle movements count).
The following corrections were applied:

| item | before | after |
|---|---|---|
| gentle smile lead-in | 16.0-21.6 | **18.5-21.6** (16.0-18.5 is speech/prep) |
| 37.4-39.6 | `lip_pucker` | **`depress_lower_lip`** ("show bottom teeth") |
| 44.8-48.0 | `puff_cheeks` | **`lip_pucker`** ("blow kiss" x3) |
| 34.8-36.6 duplicate depress | kept | removed; 34.8-36.5 = `raise_upper_lip` |

Result: **13 clips = rest + 12 canonical actions**, exactly one attempt per
action, all in `outputs/agent/qwen4_review/`.

## 3. Provenance per clip (also shown on the review page)

`audio` = overlapping ASR command; `mediapipe` = overlapping local visual
candidate; `qwen` = Qwen4 full-video or targeted pass.

| clip | time | action | found by |
|---|---|---|---|
| q01 | 0.00-2.50 | rest | manual (heuristic baseline) |
| q02 | 5.40-7.20 | raise_eyebrows | audio + mediapipe + qwen |
| q03 | 7.80-10.80 | gentle_eye_closure | mediapipe + qwen |
| q04 | 10.80-13.00 | forced_eye_closure | audio + qwen |
| q05 | 13.20-15.80 | repeated_blinking | audio + mediapipe + qwen |
| q06 | 18.50-21.60 | gentle_smile | audio + qwen |
| q07 | 21.80-25.40 | big_smile | audio + mediapipe + qwen |
| q08 | 27.60-29.40 | nose_wrinkle | audio + qwen |
| q09 | 31.00-33.20 | puff_cheeks | audio + qwen |
| q10 | 34.80-36.50 | raise_upper_lip | mediapipe + qwen |
| q11 | 37.40-39.60 | depress_lower_lip | qwen |
| q12 | 41.00-43.40 | platysma | audio + qwen |
| q13 | 44.80-48.00 | lip_pucker | qwen |

The review page displays these as `audio + mediapipe + qwen` under **FOUND BY**:

_Local screenshot omitted from the repository: it contains the mock subject's
face. Run the review page locally to see the corrected manifest._

Open it at:

```text
http://127.0.0.1:8080/agent-review.html?run=outputs/agent/qwen4_review/manifest.json
```

The manifest is still `pending_review`; no automatic approval was applied.

## 4. Why not every clip is from all three stages

- **audio** cannot resolve labels reliably with `tiny.en`; it only provides a
  coarse interval and a weak action prior (e.g. it merged "smile / nose / puff").
- **MediaPipe** finds visual motion windows but action templates can miss subtle
  or fast attempts; it provides the local boundary support where available.
- **Qwen4** finds the missing/subtle actions and refined split points. It is
  used only where local evidence is insufficient or conflicting.
- **Human review** is the final authority.

## 5. Strategy captured in the skill

The escalation ladder is documented in
[`agent/skills/exam_segmentation/SKILL.md`](../agent/skills/exam_segmentation/SKILL.md):

1. ASR coarse range (local, free).
2. MediaPipe visual localization (local).
3. One Qwen4 full-video pass at fps 4-6, `reasoning_effort=none`, strict JSON.
4. Qwen4 targeted window (crop Â±2s, fps 6-8) only for missing/ambiguous actions.
5. Qwen4 per-clip verification only when label evidence conflicts.
6. Human review; record each stage in `provenance`.

Action-specific corrections are in:

- `agent/skills/actions/gentle_smile.md` (trim speech lead-in; split at visible
  transition)
- `agent/skills/actions/depress_lower_lip.md` ("show bottom teeth")
- `agent/skills/actions/lip_pucker.md` (blow-kiss sequence; not puff cheeks)
- `agent/skills/actions/puff_cheeks.md` (blow kiss is pucker, not puff)

## 6. Next step

Review the 13 clips, edit any remaining boundary problem, and approve. Do not
run expression analysis yet; the current scope stops at clipping.
