# 面神经功能 AI 自动评分系统（Facial Palsy AI Scoring）

> **Repository:** <https://github.com/Lilin421/facial_palsy_ai_ver2>
>
> Code, skills/prompts, references, synthetic examples, and docs are committed.
> Videos, model weights, API keys, `outputs/`, and review screenshots containing
> the subject's face are intentionally excluded.

把医生口令引导下的标准面神经检查视频，自动切成 `rest` + 12 种表情的每次尝试（attempt），
做关键点/几何测量，由 VLM（Qwen4-35B-A3B，可 mock）逐项评分，再由确定性规则引擎合成
**House–Brackmann / Sunnybrook / Sydney** 三个量表，输出可回溯证据的 `CaseResult` JSON。

当前主入口是下面的 **Unified agent workflow**：整段视频 → audio+低 fps 分段 → 人工审核
→ 逐表情分析 → critic → 跨片段一致性 → HB/Sunnybrook/Sydney + 网页流程视图。
早期 P0 smoke-test / 旧 `fp` CLI 的内容保留在仓库下半部分作历史与兼容参考。

需求与任务拆解见 [`docs/03_requirements_v0.3.md`](docs/03_requirements_v0.3.md)、
[`docs/04_task_breakdown.md`](docs/04_task_breakdown.md)；当前统一流程见
[`docs/18_unified_workflow.md`](docs/18_unified_workflow.md)。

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
# (for the validated mock run, pass the reviewer-calibrated clipping prompt)
python scripts/run_workflow.py run --video data/video/mock_exam.mp4 --auto-approve `
  --clipping-prompt agent/prompts/qwen4_clipping_v2_1_calibrated.txt

python web/serve.py   # http://127.0.0.1:8080/agent-flow.html?run=mock_exam_2fps
```

- **Workflow view**: `/agent-flow.html?run=<run_id>` (stages, scores, critic, tokens/time, per-expression table).
- **Clip review**: `/agent-review.html?run=outputs/agent/<run_id>/manifest.json`.
- **Current 2 fps demo**: `outputs/agent/mock_exam_2fps` — 13 clips, **HB I /
  Sunnybrook 100 / Sydney 15 + synk 0**, 244,309 prompt + 9,339 completion tokens.
  2 fps clipping used 30,533 prompt tokens vs 60,233 at 4 fps (−49.3%);
  total prompt fell 17.7% (296,708 -> 244,309).
- **Audio semantic mapping (default)**: raw ASR is now mapped by the text LLM
  with an alias table (`agent/prompts/qwen4_audio_map_v1.txt`), not regex-only.
  On the mock it recovered all 12 expressions (including `raise_upper_lip`,
  `depress_lower_lip`, `lip_pucker`) from 5 noisy ASR segments; generic 2 fps
  clipping then returned **13/13 correct action labels**. Audio map cost was
  only 1,967 prompt / 1,301 completion; the full generic run cost 366,872 prompt
  because of analysis retries (20 calls). Details:
  [`docs/19_audio_semantic_mapping.md`](docs/19_audio_semantic_mapping.md).
- **Accuracy**: with the reviewer-calibrated prompt, 2 fps returned the same
  13/13 actions and boundaries as 4 fps. With the generic alias prompt + LLM
  audio map, labels are 13/13; `gentle_smile` still starts ~2.5 s early.
- Face-crop 448 stays; platysma remains full-frame for the neck. Clipping defaults
  to 2 fps now (`--clip-fps 2`); use `--clip-fps 4` for short/fast actions.
- **Multi-run experiment report (Word, English, 8 pages, 10 tables):**
  [`reports/Facial_Palsy_Agent_Experiment_Report_2026-12-17.docx`](reports/Facial_Palsy_Agent_Experiment_Report_2026-12-17.docx)
  — R0–R8: clipping agreement, token consumption, runtime, critic verdicts,
  per-clip boundaries and reproducibility. Source data:
  [`reports/experiment_data.json`](reports/experiment_data.json).
- **Latest workflow specification (Word, English, 6 pages):**
  [`reports/Facial_Palsy_Agent_Workflow_Specification_2026-12-17.docx`](reports/Facial_Palsy_Agent_Workflow_Specification_2026-12-17.docx)
  — stage contract, decision rules, failure paths, artifacts, commands and the
  latest verified run.
- **Editable workflow flowchart (PowerPoint, 4 slides):**
  [`reports/Facial_Palsy_Agent_Workflow_Flowchart_2026-12-17.pptx`](reports/Facial_Palsy_Agent_Workflow_Flowchart_2026-12-17.pptx)
  — native PowerPoint shapes and arrows; main flow, gates/loops, and R8 KPI view.
- Details, code map, safety, and limits:
  [`docs/18_unified_workflow.md`](docs/18_unified_workflow.md).
- Knowledge base: [`agent/AGENT.md`](agent/AGENT.md), [`agent/skills/`](agent/skills/),
  [`agent/reference/`](agent/reference/), [`agent/examples/`](agent/examples/).

The older P0 smoke-test/VLM sections below are kept for history and for the
legacy `fp` CLI; the agent uses the `fp.agent` package and the workflow above.

## 目录

```text
src/fp/
  core/       # 共享契约（T1）：13 类标签、dataclass 模型、配置、JSON 读写
  ingest/     # T2：视频读取、质控
  segment/    # T3：13 类时间定位
  measure/    # T4：关键点/测量（本轮跳过；pipeline 用最小关键帧证据）
  vlm/        # T5：VLM 客户端、prompt、JSON schema
  scales/     # T6：三量表规则、校验、GT 对比
  pipeline/   # T7：编排
  cli.py      # T7：命令行入口
prompts/      # T5：prompt 库
tests/        # 各模块单测
```

## 环境与安装

要求 **Python ≥ 3.11**（已在 3.12 上验证）。运行依赖：`numpy`、`opencv-python-headless`、
`mediapipe`、`httpx`（见 `pyproject.toml`）。

```powershell
# 在仓库根目录（需要网络可访问包源）
py -m pip install -e .
```

> 当前机器无法从包源安装第三方包，且 **pytest 不可用**。因此共享契约的测试只用
> 标准库 `unittest` 编写：**不安装任何依赖也能跑通**（`fp.core` 仅用标准库）。

## 运行测试

在仓库根目录执行（测试文件会自行把 `src/` 加入 `sys.path`，无需先安装）：

```powershell
py -m unittest discover -s tests -p "test_core.py" -v
```

其他模块的测试到位后可以跑全部：

```powershell
py -m unittest discover -s tests -p "test_*.py" -v
```

（`pyproject.toml` 中保留了 `pytest` 作为可选的开发依赖，未来有网络时可
`py -m pip install pytest && py -m pytest tests/`。）


## smoke test（T7）

当前 T7 已能跑通 mock 模式（不需要 GPU / 网络）：

```powershell
$env:PYTHONPATH="src"
python -m fp.cli run --video data/videos/case.mp4 --out outputs --vlm mock --scenario normal
```

输出：

```text
outputs/<video_id>/case.json        # 三量表逐项分 + 总分 + 证据 + 版本
outputs/<video_id>/run_meta.json    # 质控、分段数、校验问题、模型版本
outputs/<video_id>/vlm_payloads.json
outputs/<video_id>/evidence/        # 每个 segment 的关键帧
```

接自托管 vLLM 时把 `--vlm mock` 换成：

```powershell
python -m fp.cli run --video <path> --out outputs --vlm openai_compat `
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen4-35B-A3B
```

> T4 本轮按用户要求跳过；`measure/` 代码保留但 pipeline 不依赖它，当前只保证每个
> segment 有一个真实关键帧，不做 MediaPipe 几何测量。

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
- [`agent/skills/`](agent/skills/) — 12 action skills + segmentation/analysis/aggregation
- [`agent/reference/`](agent/reference/) — action definitions, scales, ASR lexicon, MediaPipe API, schemas
- [`agent/examples/`](agent/examples/) — synthetic few-shot examples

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

## 可视前端 v1

无需 npm / CDN，纯静态：

```powershell
python web/serve.py
# http://127.0.0.1:8080/
```

数据来自 `web/data/cases.json`（normal + abnormal 两个 mock case）。换真实 case：

```powershell
python scripts/build_web_cases.py --case patient01=outputs/patient01/case.json
```

## 模型下载与云 GPU

- 下载脚本：[`scripts/download_qwen4.py`](scripts/download_qwen4.py)（当前环境没有外网，只验证了 `--dry-run`）
  ```powershell
  python scripts/download_qwen4.py --dry-run
  python scripts/download_qwen4.py --endpoint hf-mirror
  ```
- 模型清单：[`deploy/model/model_manifest.json`](deploy/model/model_manifest.json)
- 下载文档：[`docs/06_model_download.md`](docs/06_model_download.md)
- vLLM 部署包：[`deploy/vllm/`](deploy/vllm/)（Docker Compose / serve 脚本 / healthcheck / systemd / nginx 示例）
- 云 GPU 手册：[`docs/07_cloud_gpu.md`](docs/07_cloud_gpu.md)

## 共享契约（T1，字段名不可改）

- `fp.core.labels.LABELS` — 13 类状态：`rest` + 12 种表情（gentle/big smile 分开）。
- `fp.core.models` — `VideoMeta`、`QcReport`、`Segment`、`Measurement`、`Evidence`、
  `ItemScore`、`ScaleScore`、`GTComparison`、`CaseResult`，均带 `to_dict()`。
- `fp.core.config.AppConfig` — 运行配置（`vlm_mode="mock"` 默认）。
- `fp.core.jsonio` — `dump_json(obj, path)` / `load_json(path)`，支持嵌套 dataclass 与 `Path`。

## 说明

研究用途（research use only），不宣称诊断结论；当前只有单评分者 GT 与少量视频，
只做 smoke test 和逐项描述，不计算统计指标。
