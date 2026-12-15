# Unified workflow: full video → clips → review → analysis → critic → report

**Date**: 2026-12-15  
**Canonical entrypoint**: `python scripts/run_workflow.py`  
**Current demo run**: `outputs/agent/mock_exam/` (13 clips, 12 expressions + rest)

---

## 1. What the unified pipeline does

```text
full video
  -> audio/ASR + LLM semantic alias mapping + MediaPipe 478 + features (local/cloud)
  -> Qwen4 low-fps clipping: raw audio map + 2 fps full video  (cloud API)
  -> manifest + clips + 3 keyframes -> HUMAN REVIEW GATE
  -> face-crop 448 model inputs (platysma: full frame)         (token reduction)
  -> Qwen4 per-clip analysis: video 8 fps + 3 keyframes
       + action skill + reference + examples
  -> independent critic on flagged clips: video 10 fps
       + first analysis + normalized MediaPipe + examples
       -> agree / downgrade / recheck / insufficient
       -> recheck at 12 fps when needed
  -> cross-expression side consensus + unilateral synkinesis rule
  -> deterministic HB / Sunnybrook / Sydney (fp.scales)
  -> report.md / report.json + workflow.json + web flow page
```

Hard gate: `analyze` refuses a pending manifest. `--auto-approve` exists for
demos only and is recorded as reviewer `auto-demo`.

### Commands

```powershell
$env:DASHSCOPE_API_KEY = "..."
$env:FP_ASR_PYTHON = "<HOME>\fp_asr_venv\Scripts\python.exe"   # optional, for ASR

# 1) prepare: audio + MediaPipe + low-fps Qwen4 clips; stops for human review
python scripts/run_workflow.py prepare --video data/video/mock_exam.mp4 --out outputs/agent

# 2) open http://127.0.0.1:8080/agent-review.html?run=outputs/agent/mock_exam/manifest.json
#    verify labels/times; approve

# 3) analyze approved clips
python scripts/run_workflow.py analyze --run outputs/agent/mock_exam

# demo only: prepare + auto-approve + analyze
python scripts/run_workflow.py run --video data/video/mock_exam.mp4 --auto-approve
```

Useful flags: `--clip-fps 2` (default), `--video-fps 8`, `--critic-fps 10`,
`--workers 4`, `--audio-mapper llm` (default; `rules` fallback),
`--clipping-prompt agent/prompts/qwen4_clipping_v2_2_aliases.txt`.
Use `--clip-fps 4` for exams with very short/fast actions or if 2 fps misses
boundaries.
For the mock video, the reviewer-calibrated clipping prompt
`agent/prompts/qwen4_clipping_v2_1_calibrated.txt` gives exact anchors; for a new
video use the generic alias prompt + LLM semantic audio mapping (or a
reviewer-calibrated one after review). See
[`docs/19_audio_semantic_mapping.md`](19_audio_semantic_mapping.md) for why the
deterministic audio rules were replaced as the default.

---

## 2. Web views

Start the local server:

```powershell
python web/serve.py                  # default http://127.0.0.1:8080/
python web/serve.py --port 8090      # if 8080 is occupied
```

- **Workflow view**: `/agent-flow.html?run=mock_exam`
  - stages with status/detail/metrics;
  - HB / Sunnybrook / Sydney score cards;
  - critic verdicts + before/after scores + reasons;
  - token/time breakdown and artifacts;
  - per-expression table.
- **Clip review gate**: `/agent-review.html?run=outputs/agent/mock_exam/manifest.json`
  - play clips, inspect keyframes, edit/reject/approve.
  - Editing/rejecting resets approval; the workflow view updates the review stage.
- **Review station**: `/` (legacy case UI + links to clip review and agent flow).

API endpoints (all confined to `outputs/agent`):

```text
GET  /api/agent/manifests
GET  /api/agent/manifest?path=...
GET  /api/agent/runs
GET  /api/agent/run?run=<run_id>
POST /api/agent/review
```

---

## 3. Token/time optimization in this run

| Step | Before (v5) | Unified 4 fps (`mock_exam`) | Unified 2 fps (`mock_exam_2fps`) |
|---|---:|---:|---:|
| Clipping prompt | 89,339 (6 fps) | **60,233** | **30,533** |
| First-pass analysis prompt | 291,664 | **210,480** | **193,906** |
| Critic prompt | 52,317 | **25,995** | **19,870** |
| Total prompt | 343,981 | **296,708** | **244,309** |
| Total completion | 8,372 | 9,695 | 9,339 |
| Clipping call time | — | 18.57 s | 17.89 s |

2 fps clipping cuts clipping prompt by **49.3%** (30,533 vs 60,233), video tokens
by **50.5%** (29,108 vs 58,808), and total prompt by **17.7%** (244,309 vs
296,708; −29.0% vs the old v5 total). Clipping wall time was nearly unchanged (17.9 vs 18.6 s), so the
saving is tokens/latency headroom rather than a large wall-time win.

**Accuracy (mock video, reviewer-calibrated clipping prompt):** 2 fps returned
the same **13/13 actions, 0 missing, 0 extra, and identical start/end times** as
4 fps. The calibrated prompt anchors the expected events; this tests low-fps
robustness for this exam (actions 1.8–3.6 s), not zero-shot accuracy.

**Generic-prompt control (no anchors, 2 fps):** 13 clips but **missing
`raise_upper_lip`**, duplicate `gentle_eye_closure`, and wrong labels/times at
34.5–39.8 s and 44.0–47.5 s; gentle smile still starts at 16.0 s. So 2 fps alone
does **not** fix generic clipping; the reviewer-calibrated anchors/commands are
what made the 2 fps run exact. Use 4 fps for short/fast actions and always keep
the human review gate.

The first pass sent 12 face-cropped clips at 448x448; platysma stayed full-frame
because 478 face landmarks do not include the neck, and neck bands are the
clinical target. This is a deliberate accuracy-over-token trade-off for one clip. This is a deliberate accuracy-over-token trade-off for one clip.

The ASR branch produced 10 commands, used only as a weak clipping prior;
MediaPipe features/landmarks are local and cost no API tokens.

---

## 4. Current demo result

`outputs/agent/mock_exam/`:

- 13 clips = rest + 12 expressions; human review auto-approved in this demo run;
- 12/13 clips face-cropped; platysma full frame;
- first pass: 16 calls, 210,480 prompt / 7,909 completion, 25.25 s;
- critic: 2 flagged (`gentle_smile`, `platysma`), 25,995 prompt / 693 completion;
- side consensus: **none** (0 votes);
- final: all movement 5, asymmetry <=0.1, synkinesis 0;
- **HB I / Sunnybrook 100 / Sydney 15/15 + synkinesis 0/3**;
- report confidence moderate (project rules/crosswalk cap); decision support only.

**2 fps experiment (`outputs/agent/mock_exam_2fps`)**: same 13 clips and
boundaries; first pass 15 calls, 193,906 prompt / 7,306 completion; critic 2
flagged (`gentle_smile`, `big_smile`), both downgraded, 19,870 prompt / 894
completion; final scores identical (HB I / Sunnybrook 100 / Sydney 15 + synk 0);
total prompt 244,309, completion 9,339.

`workflow.json` records stages, tokens, timing, scores, artifacts, and the
review URL. `model_inputs.json` records the original clip, model clip, bbox, and
whether cropping was applied.

---

## 5. Code map

| Path | Role |
|---|---|
| `scripts/run_workflow.py` | canonical prepare / analyze / run / status orchestration |
| `scripts/qwen4_repro_pipeline.py` | low-fps Qwen4 clipping + raw audit |
| `scripts/qwen4_audio_map.py` | LLM semantic mapping of raw ASR segments (aliases + sequence guard) |
| `src/fp/agent/audio_llm.py` | text-only audio-map call, validation, audit |
| `scripts/qwen4_precision_pipeline.py` | first pass → critic → cross-check → aggregate |
| `src/fp/agent/face_inputs.py` | face+neck crop 448, platysma full-frame exception |
| `src/fp/agent/critic.py` | independent critic call + verdict parsing |
| `src/fp/agent/mediapipe_evidence.py` | normalized MediaPipe evidence for flagged clips |
| `src/fp/agent/analyze.py` | per-expression analyzer + prompt v3 |
| `src/fp/agent/aggregate.py` | deterministic scores; abnormal = movement<=4 or asym>=0.3 |
| `web/agent-flow.html/css/js` | workflow visualization |
| `web/agent-review.html/css/js` | human review gate |
| `web/serve.py` | static server + agent APIs + path confinement |
| `agent/skills/`, `agent/reference/`, `agent/examples/` | knowledge base |
| `agent/prompts/` | versioned Qwen4 clipping prompts |

Legacy experiment scripts remain in `scripts/` for audit:
`qwen4_video_segment.py`, `qwen4_analyze_v3.py`, `qwen4_recheck.py`,
`qwen4_classify_clips.py`, `import_qwen4_segments.py`,
`make_qwen4_review_v2.py`, `finalize_qwen4_analysis.py`.
Use `run_workflow.py` for new runs.

---

## 6. Safety and repository hygiene

- No API keys in source: the key was moved to
  `~/.cache/facial_palsy/api_key.txt` and `api_key.txt` is gitignored.
- No patient videos, model weights, or `outputs/` in git; `data/video/`,
  `models/`, `outputs/`, `.venv-*`, `.tmp*`, `.agents/`, `_ref/`, `zz-*/` are
  ignored.
- Review screenshots contain the mock subject's face and are gitignored.
  `web/screenshots/agent-flow.png` also stays local; the flow page itself
  contains no patient imagery.
- `web/serve.py` confines manifest/run access to `outputs/agent` and validates
  run ids with a strict regex.
- The workflow and scoring are decision support only; clinician confirmation is
  mandatory.

---

## 7. Known limits / next

1. One normal demo video only; validate on known abnormal videos (sensitivity).
2. Critic can be wrong; human review remains final.
3. Face crop reduces tokens but can lose subtle periorbital/neck context;
   platysma uses full frame; 448px may be borderline for very subtle findings.
4. Example library remains 5 synthetic examples; expand normal/mild/synk/artefact
   cases.
5. The generic alias prompt + LLM audio map now finds all 13 mock clips, but
   `gentle_smile` starts ~2.5 s early and generic runs can trigger analysis
   retries; human review and reference timings remain important. See
   [`docs/19_audio_semantic_mapping.md`](19_audio_semantic_mapping.md).
6. Local DGX Spark performance still needs benchmarking; estimated 3–10 minutes
   for the old 13-clip run; face crop/4fps should lower prefill.
