# Smoke Test 报告 v0.1

**日期**：2026-12-07  
**范围**：P0，2 条视频跑通前的工程验证  
**结论**：核心链路已跑通 **mock 模式**；T4（MediaPipe 几何测量）按用户要求跳过；尚未接真实视频、尚未接真实 vLLM 端点。

---

## 1. 已完成模块

| 任务 | 内容 | 状态 |
|---|---|---|
| T1 | 仓库骨架 + 13 类标签 + 共享 dataclass + JSON | 完成 |
| T2 | 视频 probe / 抽帧 / QC / 可选音频 | 完成 |
| T3 | rest + 12 表情时间定位（启发式，支持多次 attempt） | 完成 |
| T4 | MediaPipe 关键点/几何测量/证据 | **跳过**（代码留在 `src/fp/measure/`，pipeline 不依赖） |
| T5 | VLM 客户端（mock + OpenAI-compatible vLLM）+ prompt + JSON schema | 完成 |
| T6 | HB / Sunnybrook / Sydney 规则 + 校验 + 逐项 GT 对比 | 完成 |
| T7 | 编排 + CLI + 最小关键帧证据 | 完成 |

## 2. 跑通链路

```text
视频
 → probe_video / run_qc
 → sample_frames
 → segment_video（13 类，多次 attempt）
 → build_evidence（每个 segment 一个关键帧）
 → MockVLMClient 或 OpenAICompatVLMClient（HB/Sunnybrook/Sydney 逐项 JSON）
 → build_hb_score / build_sunnybrook_score / build_sydney_score
 → validate_scores + compare_gt
 → outputs/<video_id>/case.json
```

## 3. 测试结果

```text
python -m unittest discover -s tests -q
Ran 260 tests in 14.859s
OK
```

其中：

- `test_pipeline.py`：3 个用例，8 秒合成视频，mock 模式端到端，`case.json` 生成成功。
- `test_core.py`：19 个用例。
- `test_ingest.py`：24 个用例。
- `test_segment.py`：33 个用例。
- `test_vlm.py`：73 个用例。
- `test_scales.py`：50 个用例。
- `test_measure.py`：58 个用例（T4 代码存在，测试通过；本轮不纳入 pipeline）。

## 4. 输出样例

```text
outputs/<video_id>/
  case.json            # CaseResult：meta/qc/segments/evidence/scores/gt_comparisons
  run_meta.json        # 分段数、证据数、validation issues、模型/prompt 版本
  vlm_payloads.json    # 三量表原始 VLM JSON（便于审计）
  evidence/<segment_id>/<segment_id>__peak.jpg
```

## 5. 当前限制

1. **没有跑真实视频**：用户只说了“暂时只有两个视频”，尚未提供路径/元数据/GT。
2. **VLM 是 mock**：真实 Qwen4-35B-A3B 的 JSON 遵循率、评分质量、耗时都未验证。
3. **T4 跳过**：当前证据只有关键帧，没有关键点叠加和几何测量；`measure/` 代码保留但未接入。
4. **T3 是启发式**：没有音频 ASR；真实视频的动作切分精度未验证。
5. **没有统计**：2 条视频 + 单评分者，不计算 kappa/ICC/MAE，不宣称验证通过。
6. **环境坑**：中文路径下 `mediapipe` 的原生库可能 abort；T4 若启用，需要 ASCII cwd 或修 import 路径。

## 6. 下一步（需要用户输入）

1. 给 **2 条视频路径** + 最小元数据（患侧、严重度、病因；是否含正常）。
2. 给 **逐项 GT**（三个量表 item + 理由）；没有的项标 missing。
3. 选 **第一个优化动作**（smile / eye closure / 其他）。
4. 给 **自托管 vLLM 端点**（base_url + model），或先继续 mock。

拿到 1–2 后，直接跑：

```powershell
$env:PYTHONPATH="src"
python -m fp.cli run --video <video1> --out outputs/real --vlm mock
python -m fp.cli run --video <video2> --out outputs/real --vlm mock
```

然后做：
- 逐项 GT vs AI 对比；
- 分段/证据人工检查；
- 失败模式记录；
- 再决定下一步是修 T3、接 T4，还是接真实 VLM。
