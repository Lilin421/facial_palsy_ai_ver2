# é¢ç¥žç»åŠŸèƒ½ AI è‡ªåŠ¨è¯„åˆ†ç³»ç»Ÿï¼ˆFacial Palsy AI Scoringï¼‰

æŠŠåŒ»ç”Ÿå£ä»¤å¼•å¯¼ä¸‹çš„æ ‡å‡†é¢ç¥žç»æ£€æŸ¥è§†é¢‘ï¼Œè‡ªåŠ¨åˆ‡æˆ `rest` + 12 ç§è¡¨æƒ…çš„æ¯æ¬¡å°è¯•ï¼ˆattemptï¼‰ï¼Œ
åšå…³é”®ç‚¹/å‡ ä½•æµ‹é‡ï¼Œç”± VLMï¼ˆQwen4-35B-A3Bï¼Œå¯ mockï¼‰é€é¡¹è¯„åˆ†ï¼Œå†ç”±ç¡®å®šæ€§è§„åˆ™å¼•æ“Žåˆæˆ
**Houseâ€“Brackmann / Sunnybrook / Sydney** ä¸‰ä¸ªé‡è¡¨ï¼Œè¾“å‡ºå¯å›žæº¯è¯æ®çš„ `CaseResult` JSONã€‚

å½“å‰é˜¶æ®µï¼ˆP0 smoke testï¼‰ç›®æ ‡ï¼š**ç”¨ 2 æ¡è§†é¢‘è·‘é€šæœ€å°é“¾è·¯**ï¼Œä¸åšç»Ÿè®¡éªŒè¯ã€ä¸åšå®Œæ•´å‰ç«¯ã€‚
éœ€æ±‚ä¸Žä»»åŠ¡æ‹†è§£è§ [`docs/03_requirements_v0.3.md`](docs/03_requirements_v0.3.md)ã€
[`docs/04_task_breakdown.md`](docs/04_task_breakdown.md)ã€‚
ä¸‰ä»¶äº‹ï¼ˆæ¨¡åž‹ä¸‹è½½ / äº‘ GPU / å‰ç«¯ï¼‰çš„å½“å‰çŠ¶æ€ä¸Žå‘½ä»¤è§
[`docs/09_setup_status.md`](docs/09_setup_status.md)ã€‚

## Unified agent workflow (canonical, 2026-12-15)

The current end-to-end path is a staged, human-reviewed agent:

```text
full video -> audio/MediaPipe -> Qwen4 low-fps clipping -> HUMAN REVIEW
 -> face-crop 448 model inputs -> Qwen4 per-expression analysis
 -> independent critic / 12 fps recheck -> cross-expression consistency
 -> deterministic HB / Sunnybrook / Sydney -> report + web workflow view
```

```powershell
$env:DASHSCOPE_API_KEY = "<workspace API key>"
$env:FP_ASR_PYTHON = "<HOME>\fp_asr_venv\Scripts\python.exe"

# prepare only; then approve in the review page
python scripts/run_workflow.py prepare --video data/video/mock_exam.mp4 --out outputs/agent
# demo only: prepare + auto-approve + analyze
python scripts/run_workflow.py run --video data/video/mock_exam.mp4 --auto-approve

python web/serve.py   # http://127.0.0.1:8080/agent-flow.html?run=mock_exam
```

- **Workflow view**: `/agent-flow.html?run=<run_id>` (stages, scores, critic, tokens/time, per-expression table).
- **Clip review**: `/agent-review.html?run=outputs/agent/<run_id>/manifest.json`.
- **Current demo**: `outputs/agent/mock_exam` â€” 13 clips, **HB I / Sunnybrook 100 /
  Sydney 15 + synk 0**, 296,708 prompt + 9,695 completion tokens, ~94 s prepare+analyze.
- Face-crop 448 + 4 fps clipping cut prompt tokens by ~33% (clipping) / ~28%
  (first pass) versus the previous run; platysma stays full-frame for the neck.
- Details, code map, safety, and limits:
  [`docs/18_unified_workflow.md`](docs/18_unified_workflow.md).
- Knowledge base: [`agent/AGENT.md`](agent/AGENT.md), [`agent/skills/`](agent/skills/),
  [`agent/reference/`](agent/reference/), [`agent/examples/`](agent/examples/).

The older P0 smoke-test/VLM sections below are kept for history and for the
legacy `fp` CLI; the agent uses the `fp.agent` package and the workflow above.

## ç›®å½•

```text
src/fp/
  core/       # å…±äº«å¥‘çº¦ï¼ˆT1ï¼‰ï¼š13 ç±»æ ‡ç­¾ã€dataclass æ¨¡åž‹ã€é…ç½®ã€JSON è¯»å†™
  ingest/     # T2ï¼šè§†é¢‘è¯»å–ã€è´¨æŽ§
  segment/    # T3ï¼š13 ç±»æ—¶é—´å®šä½
  measure/    # T4ï¼šå…³é”®ç‚¹/æµ‹é‡ï¼ˆæœ¬è½®è·³è¿‡ï¼›pipeline ç”¨æœ€å°å…³é”®å¸§è¯æ®ï¼‰
  vlm/        # T5ï¼šVLM å®¢æˆ·ç«¯ã€promptã€JSON schema
  scales/     # T6ï¼šä¸‰é‡è¡¨è§„åˆ™ã€æ ¡éªŒã€GT å¯¹æ¯”
  pipeline/   # T7ï¼šç¼–æŽ’
  cli.py      # T7ï¼šå‘½ä»¤è¡Œå…¥å£
prompts/      # T5ï¼šprompt åº“
tests/        # å„æ¨¡å—å•æµ‹
```

## çŽ¯å¢ƒä¸Žå®‰è£…

è¦æ±‚ **Python â‰¥ 3.11**ï¼ˆå·²åœ¨ 3.12 ä¸ŠéªŒè¯ï¼‰ã€‚è¿è¡Œä¾èµ–ï¼š`numpy`ã€`opencv-python-headless`ã€
`mediapipe`ã€`httpx`ï¼ˆè§ `pyproject.toml`ï¼‰ã€‚

```powershell
# åœ¨ä»“åº“æ ¹ç›®å½•ï¼ˆéœ€è¦ç½‘ç»œå¯è®¿é—®åŒ…æºï¼‰
py -m pip install -e .
```

> å½“å‰æœºå™¨æ— æ³•ä»ŽåŒ…æºå®‰è£…ç¬¬ä¸‰æ–¹åŒ…ï¼Œä¸” **pytest ä¸å¯ç”¨**ã€‚å› æ­¤å…±äº«å¥‘çº¦çš„æµ‹è¯•åªç”¨
> æ ‡å‡†åº“ `unittest` ç¼–å†™ï¼š**ä¸å®‰è£…ä»»ä½•ä¾èµ–ä¹Ÿèƒ½è·‘é€š**ï¼ˆ`fp.core` ä»…ç”¨æ ‡å‡†åº“ï¼‰ã€‚

## è¿è¡Œæµ‹è¯•

åœ¨ä»“åº“æ ¹ç›®å½•æ‰§è¡Œï¼ˆæµ‹è¯•æ–‡ä»¶ä¼šè‡ªè¡ŒæŠŠ `src/` åŠ å…¥ `sys.path`ï¼Œæ— éœ€å…ˆå®‰è£…ï¼‰ï¼š

```powershell
py -m unittest discover -s tests -p "test_core.py" -v
```

å…¶ä»–æ¨¡å—çš„æµ‹è¯•åˆ°ä½åŽå¯ä»¥è·‘å…¨éƒ¨ï¼š

```powershell
py -m unittest discover -s tests -p "test_*.py" -v
```

ï¼ˆ`pyproject.toml` ä¸­ä¿ç•™äº† `pytest` ä½œä¸ºå¯é€‰çš„å¼€å‘ä¾èµ–ï¼Œæœªæ¥æœ‰ç½‘ç»œæ—¶å¯
`py -m pip install pytest && py -m pytest tests/`ã€‚ï¼‰


## smoke testï¼ˆT7ï¼‰

å½“å‰ T7 å·²èƒ½è·‘é€š mock æ¨¡å¼ï¼ˆä¸éœ€è¦ GPU / ç½‘ç»œï¼‰ï¼š

```powershell
$env:PYTHONPATH="src"
python -m fp.cli run --video data/videos/case.mp4 --out outputs --vlm mock --scenario normal
```

è¾“å‡ºï¼š

```text
outputs/<video_id>/case.json        # ä¸‰é‡è¡¨é€é¡¹åˆ† + æ€»åˆ† + è¯æ® + ç‰ˆæœ¬
outputs/<video_id>/run_meta.json    # è´¨æŽ§ã€åˆ†æ®µæ•°ã€æ ¡éªŒé—®é¢˜ã€æ¨¡åž‹ç‰ˆæœ¬
outputs/<video_id>/vlm_payloads.json
outputs/<video_id>/evidence/        # æ¯ä¸ª segment çš„å…³é”®å¸§
```

æŽ¥è‡ªæ‰˜ç®¡ vLLM æ—¶æŠŠ `--vlm mock` æ¢æˆï¼š

```powershell
python -m fp.cli run --video <path> --out outputs --vlm openai_compat `
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen4-35B-A3B
```

> T4 æœ¬è½®æŒ‰ç”¨æˆ·è¦æ±‚è·³è¿‡ï¼›`measure/` ä»£ç ä¿ç•™ä½† pipeline ä¸ä¾èµ–å®ƒï¼Œå½“å‰åªä¿è¯æ¯ä¸ª
> segment æœ‰ä¸€ä¸ªçœŸå®žå…³é”®å¸§ï¼Œä¸åš MediaPipe å‡ ä½•æµ‹é‡ã€‚

## Agentic pipeline (skills / references / examples)

The agent is a staged, human-reviewed pipeline, not a single VLM call:

```text
audio commands + MediaPipe features + coarse motion
  -> fused candidates -> clips -> HUMAN REVIEW
  -> parallel per-action analysis (skills/reference/examples)
  -> deterministic HB/Sunnybrook/Sydney report + isolated-abnormality check
```

Knowledge base:

- [`agent/AGENT.md`](agent/AGENT.md)
- [`agent/skills/`](agent/skills/) â€” 12 action skills + segmentation/analysis/aggregation
- [`agent/reference/`](agent/reference/) â€” action definitions, scales, ASR lexicon, MediaPipe API, schemas
- [`agent/examples/`](agent/examples/) â€” synthetic few-shot examples

Run on the mock video (no GPU required for the mock mode):

```powershell
$env:PYTHONPATH="src"
python -m fp.agent doctor --asr-python <HOME>\fp_asr_venv\Scripts\python.exe
python -m fp.agent prepare --video data/video/mock_video.mp4 --out outputs/agent `
  --landmarker face_landmarker.task `
  --asr-python <HOME>\fp_asr_venv\Scripts\python.exe --asr-model tiny.en

python -m fp.agent review --manifest outputs/agent/mock_video/manifest.json --list
python -m fp.agent review --manifest outputs/agent/mock_video/manifest.json --approve --reviewer "Dr X"
python -m fp.agent analyze --manifest outputs/agent/mock_video/manifest.json --vlm mock
```

Visual review gate (clip player + edit/reject/approve):

```powershell
python web/serve.py
# http://127.0.0.1:8080/agent-review.html
```

Real Qwen4 mode:

```powershell
python -m fp.agent analyze --manifest outputs/agent/mock_video/manifest.json `
  --vlm openai_compat --base-url http://127.0.0.1:8000/v1 `
  --model Qwen/Qwen4-35B-A3B-FP8
```

See [`docs/12_agent_run_report.md`](docs/12_agent_run_report.md) for the actual mock-video run and limitations, and
[`docs/13_modelscope_gpu_quickstart.md`](docs/13_modelscope_gpu_quickstart.md) for serving Qwen4 on ModelScope GPU.

## Qwen4 cloud segmentation (Alibaba Model Studio)

Use the open-source `qwen4-35b-a3b` model with the OpenAI-compatible endpoint:

```powershell
$env:DASHSCOPE_API_KEY = "<workspace API key>"

# clean full-video re-run with the current prompt; writes raw response + hashes
python scripts/qwen4_repro_pipeline.py `
  --video data/video/mock_video.mp4 `
  --transcript outputs/agent/mock_video/audio_commands.json `
  --prompt-file agent/prompts/qwen4_clipping_v2_1_calibrated.txt `
  --out outputs/agent/qwen4_review_v3_new

# exact deterministic replay from saved raw responses (no API call)
python scripts/qwen4_repro_pipeline.py --from-raw `
  --raw-dir outputs/agent/qwen4_review_v3/raw_runs `
  --out outputs/agent/qwen4_review_v3_replay
```

The current clean run is `outputs/agent/qwen4_review_v3` (13 clips = rest + 12
actions, `pending_review`). An fps-4 run (`qwen4_review_v3_fps4`) gives the same
boundaries with 32.6% fewer prompt tokens. The original
`outputs/agent/qwen4_review` was not overwritten; the prompt-only v2 run is
preserved separately as evidence. Details, hashes, and replay evidence:
[`docs/15_reproducible_clipping_run.md`](docs/15_reproducible_clipping_run.md);
reviewer corrections and token-saving ladder:
[`docs/14_qwen4_segmentation.md`](docs/14_qwen4_segmentation.md).

## Qwen4 analysis + scoring (v3, 13 confirmed clips)

```powershell
$env:DASHSCOPE_API_KEY = "<workspace API key>"
python scripts/qwen4_analyze_v3.py --manifest outputs/agent/qwen4_review_v3/manifest.json
python scripts/qwen4_recheck.py --manifest outputs/agent/qwen4_review_v3/manifest.json
python scripts/finalize_qwen4_analysis.py --manifest outputs/agent/qwen4_review_v3/manifest.json
```

Precision-first run (normal-first + critic + normalized MediaPipe evidence +
cross-expression consistency; only movement 5 is normal, 4 is mild abnormal):

```powershell
python scripts/qwen4_precision_pipeline.py `
  --manifest outputs/agent/qwen4_review_v3/manifest.json `
  --out outputs/agent/qwen4_precision_v5
```

Current v5 result: **HB I**, **Sunnybrook 100**, **Sydney 15/15 + synkinesis
0/3** for this normal video. It replaced the earlier over-called result
(HB III / 78 / 13). Details:
[`docs/17_precision_first_run.md`](docs/17_precision_first_run.md).

The older analysis report (old rules, pre-critic):
[`docs/16_analysis_report.md`](docs/16_analysis_report.md).

## å¯è§†å‰ç«¯ v1

æ— éœ€ npm / CDNï¼Œçº¯é™æ€ï¼š

```powershell
python web/serve.py
# http://127.0.0.1:8080/
```

æ•°æ®æ¥è‡ª `web/data/cases.json`ï¼ˆnormal + abnormal ä¸¤ä¸ª mock caseï¼‰ã€‚æ¢çœŸå®ž caseï¼š

```powershell
python scripts/build_web_cases.py --case patient01=outputs/patient01/case.json
```

## æ¨¡åž‹ä¸‹è½½ä¸Žäº‘ GPU

- ä¸‹è½½è„šæœ¬ï¼š[`scripts/download_qwen4.py`](scripts/download_qwen4.py)ï¼ˆå½“å‰çŽ¯å¢ƒæ²¡æœ‰å¤–ç½‘ï¼ŒåªéªŒè¯äº† `--dry-run`ï¼‰
  ```powershell
  python scripts/download_qwen4.py --dry-run
  python scripts/download_qwen4.py --endpoint hf-mirror
  ```
- æ¨¡åž‹æ¸…å•ï¼š[`deploy/model/model_manifest.json`](deploy/model/model_manifest.json)
- ä¸‹è½½æ–‡æ¡£ï¼š[`docs/06_model_download.md`](docs/06_model_download.md)
- vLLM éƒ¨ç½²åŒ…ï¼š[`deploy/vllm/`](deploy/vllm/)ï¼ˆDocker Compose / serve è„šæœ¬ / healthcheck / systemd / nginx ç¤ºä¾‹ï¼‰
- äº‘ GPU æ‰‹å†Œï¼š[`docs/07_cloud_gpu.md`](docs/07_cloud_gpu.md)

## å…±äº«å¥‘çº¦ï¼ˆT1ï¼Œå­—æ®µåä¸å¯æ”¹ï¼‰

- `fp.core.labels.LABELS` â€” 13 ç±»çŠ¶æ€ï¼š`rest` + 12 ç§è¡¨æƒ…ï¼ˆgentle/big smile åˆ†å¼€ï¼‰ã€‚
- `fp.core.models` â€” `VideoMeta`ã€`QcReport`ã€`Segment`ã€`Measurement`ã€`Evidence`ã€
  `ItemScore`ã€`ScaleScore`ã€`GTComparison`ã€`CaseResult`ï¼Œå‡å¸¦ `to_dict()`ã€‚
- `fp.core.config.AppConfig` â€” è¿è¡Œé…ç½®ï¼ˆ`vlm_mode="mock"` é»˜è®¤ï¼‰ã€‚
- `fp.core.jsonio` â€” `dump_json(obj, path)` / `load_json(path)`ï¼Œæ”¯æŒåµŒå¥— dataclass ä¸Ž `Path`ã€‚

## è¯´æ˜Ž

ç ”ç©¶ç”¨é€”ï¼ˆresearch use onlyï¼‰ï¼Œä¸å®£ç§°è¯Šæ–­ç»“è®ºï¼›å½“å‰åªæœ‰å•è¯„åˆ†è€… GT ä¸Žå°‘é‡è§†é¢‘ï¼Œ
åªåš smoke test å’Œé€é¡¹æè¿°ï¼Œä¸è®¡ç®—ç»Ÿè®¡æŒ‡æ ‡ã€‚
