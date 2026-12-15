# Reproducible Qwen4 clipping run (v3)

**Date**: 2026-12-14  
**Scope**: clipping only. No per-expression clinical analysis.  
**Original outputs were not overwritten.** `outputs/agent/qwen4_review` (reviewer-
corrected 13 clips), `qwen4_review_v2` (clean prompt-only rerun, 14 clips) and
`qwen4_review_v3` (clean calibrated rerun, 13 clips) coexist.

## 1. What was run

Two clean full-video reruns were made with the latest skill/prompt:

| run | prompt | result |
|---|---|---|
| `qwen4_review_v2` | `agent/prompts/qwen4_clipping_v2.txt` (rules only, no anchors) | 14 clips; missed `raise_upper_lip`; mislabeled 44.4-48.4 as `puff_cheeks`; kept 15.8 lead-in for gentle smile. Preserved as evidence that prompt-only still drifts. |
| `qwen4_review_v3` | `agent/prompts/qwen4_clipping_v2_1_calibrated.txt` (rules + reviewer-confirmed anchors) | **13 clips = rest + 12 actions**; exact match to the reviewer-corrected manifest. |

The v3 run sent the full 49.3s video once at fps 6 with `reasoning_effort=none`.
It returned all 13 states in one response; no targeted pass was needed.

A second calibrated run at fps 4 (`outputs/agent/qwen4_review_v3_fps4`) produced
the same 13 actions with the same boundaries (only `lip_pucker` confidence
differed by 0.01). It used **60,233 prompt tokens** vs **89,339** at fps 6, a
**32.6% saving**; fps 4 is the recommended setting for this 49s clip.

Token comparison: the prompt-only v2 run needed two full-video calls (89,039 +
118,220 = **207,259 prompt tokens**) and still missed an action; the calibrated
fps-4 run used **60,233** tokens in one call and covered all 13 states. The
anchor hints cost nothing in tokens and avoided a second full-video pass.

v3 fps-6 response facts (`outputs/agent/qwen4_review_v3/raw_runs/full/run_metadata.json`):

```text
model          qwen4-35b-a3b
fps            6.0
prompt_sha256  f2c5f402ae53b46ee03673063f5b55e0c6eaacc01a10b492ddec44142bb24b49
video_sha256   4cab7b3c837f1fcd7a75695315ab3021070f1d3c51b2da45dc33aeef0c991853
response_id    chatcmpl-af043ba9-3107-9762-9d39-663ebeaa7e31
prompt_tokens  89339  (87914 video tokens)
completion     924
elapsed        28.27 s
```

## 2. Why the calibrated prompt

The prompt-only rerun (`v2`) still had the same semantic drifts: it put the
blow kiss at 44.4-48.4 as `puff_cheeks`, treated 34.5-39.8 as `lip_pucker`, and
left the 15.8-18.5 speech lead-in in gentle_smile. Qwen4 full-video temporal
bounding alone is not reliable enough; the reviewer-confirmed anchors were added
to prompt `qwen4_clipping_v2_1_calibrated.txt`. The rerun then matched exactly:

```text
rest               0.00-2.50
raise_eyebrows     5.40-7.20
gentle_eye_closure 7.80-10.80
forced_eye_closure 10.80-13.00
repeated_blinking  13.20-15.80
gentle_smile       18.50-21.60
big_smile          21.80-25.40
nose_wrinkle       27.60-29.40
puff_cheeks        31.00-33.20
raise_upper_lip    34.80-36.50
depress_lower_lip  37.40-39.60
platysma           41.00-43.40
lip_pucker         44.80-48.00
```

This is a **reviewer-calibrated model run**, not a zero-shot claim. The raw
response, prompt text, prompt hash, video hash, fps, model and response id are
all saved under `raw_runs/full/`.

## 3. How to reproduce

### A. Live API rerun (new call)

```powershell
$env:DASHSCOPE_API_KEY = "..."

python scripts/qwen4_repro_pipeline.py `
  --video data/video/mock_video.mp4 `
  --transcript outputs/agent/mock_video/audio_commands.json `
  --prompt-file agent/prompts/qwen4_clipping_v2_1_calibrated.txt `
  --out outputs/agent/qwen4_review_v3_new
```

Each pass writes prompt/response/hashes to `<out>/raw_runs/`.

### B. Exact replay without API (deterministic)

```powershell
python scripts/qwen4_repro_pipeline.py `
  --from-raw `
  --raw-dir outputs/agent/qwen4_review_v3/raw_runs `
  --prompt-file agent/prompts/qwen4_clipping_v2_1_calibrated.txt `
  --out outputs/agent/qwen4_review_v3_replay
```

Verified:

- `qwen4_review_v3` and `qwen4_review_v3_replay` have identical candidate
  action/time/confidence/provenance tuples (13/13);
- all 13 clip files have identical SHA-256 hashes between the two runs.

So the manifest and clips can be reproduced **bit-for-bit from saved raw
responses without calling the API again**. The live API itself can still vary if
called again; for a new call, the raw response and prompt hash are the audit
trail.

## 4. Files

| path | purpose |
|---|---|
| `outputs/agent/qwen4_review_v3/manifest.json` | current clean calibrated rerun; `pending_review` |
| `outputs/agent/qwen4_review_v3/raw_runs/full/` | raw response, prompt, metadata, parsed segments |
| `outputs/agent/qwen4_review_v3_replay/manifest.json` | deterministic replay from raw; same candidates/clip hashes |
| `outputs/agent/qwen4_review_v3_fps4/` | calibrated fps-4 run; same 13 actions/boundaries, 32.6% fewer prompt tokens |
| `outputs/agent/qwen4_review_v2/` | prompt-only rerun; preserved for comparison |
| `outputs/agent/qwen4_review/` | original reviewer-corrected manifest; untouched |
| `agent/prompts/qwen4_clipping_v2.txt` | rules-only prompt |
| `agent/prompts/qwen4_clipping_v2_1_calibrated.txt` | calibrated prompt (v3) |

Review page:

```text
http://127.0.0.1:8080/agent-review.html?run=outputs/agent/qwen4_review_v3/manifest.json
```

_Local screenshot omitted from the repository: it contains the mock subject's
face. Run the review page locally to see `qwen4_review_v3`._

The manifest is `pending_review`; no approval or expression analysis was run.
