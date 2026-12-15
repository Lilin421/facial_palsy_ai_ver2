# 任务拆解 v0.1：2 条视频 smoke test

> 目标：把 `03_requirements_v0.3.md` 拆成可并行执行的工程任务，交给其他 agent 实现；本轮只做“能跑通”的最小链路，不做统计验证、不做完整 UI。
>
> 角色：lead 负责接口/任务板/集成/验收；各 agent 只改自己 write scope 内的文件。

## 1. 本次要跑通的最小链路

```text
视频文件
  → 读取元数据/质控
  → 切出 rest + 12 类表情的 attempt
  → 关键点/几何测量 + 证据关键帧
  → VLM（Qwen4-35B-A3B 自托管，或 mock）逐项评分
  → 规则引擎合成 HB / Sunnybrook / Sydney
  → 输出 CaseResult JSON（含逐项分、证据、版本）
```

**不做**：完整前端、PDF、统计检验、纵向、eFACE、真实 GPU 集群调度。

## 2. 目录与写入范围

```text
facial_palsy/
  pyproject.toml                  # T1
  README.md                       # T1
  src/fp/
    __init__.py                   # T1
    core/                         # T1：契约、标签、配置、JSON
    ingest/                       # T2：视频读取、质控
    segment/                      # T3：时间定位
    measure/                      # T4：关键点、测量、证据
    vlm/                          # T5：VLM 客户端、prompt、schema
    scales/                       # T6：三量表规则、校验、GT 对比
    pipeline/                     # T7：编排（lead）
    cli.py                        # T7（lead）
  prompts/                        # T5
  tests/
    test_core.py                  # T1
    test_ingest.py                # T2
    test_segment.py               # T3
    test_measure.py               # T4
    test_vlm.py                   # T5
    test_scales.py                # T6
    test_pipeline.py              # T7
  web/                            # T8（后续）
  docs/                           # lead
```

**规则**：每个 agent 只写自己范围内的文件；需要改别人的接口，先在任务里留言/报告，不要直接改。

## 3. 共享契约（T1 必须实现）

`src/fp/core/labels.py`：

```python
LABELS = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
]
```

`src/fp/core/models.py`：用 dataclass，提供 `to_dict()`，字段如下（可加默认值，不要改字段名）：

```python
@dataclass
class VideoMeta:
    video_id: str
    path: str
    duration_sec: float
    fps: float
    width: int
    height: int
    has_audio: bool
    study_id: str | None = None
    affected_side: str = "unknown"   # left/right/bilateral/unknown
    severity: str | None = None      # e.g. "HB IV"
    etiology: str | None = None

@dataclass
class QcReport:
    status: str                       # pass/warn/fail
    issues: list[str]
    metrics: dict[str, float]

@dataclass
class Segment:
    segment_id: str
    label: str                        # LABELS 之一
    start_sec: float
    end_sec: float
    confidence: float                 # 0-1
    source: str                       # audio/visual/fusion/manual
    attempt_index: int = 0
    quality: float = 1.0

@dataclass
class Measurement:
    name: str
    value: float | None
    unit: str = ""
    side: str = "bilateral"
    quality: float = 1.0

@dataclass
class Evidence:
    evidence_id: str
    segment_id: str
    time_sec: float
    keyframe_path: str | None = None
    overlay_path: str | None = None
    measurements: list[Measurement] = field(default_factory=list)
    note: str = ""

@dataclass
class ItemScore:
    item_id: str
    value: float | None
    confidence: str = "moderate"      # high/moderate/low
    rationale: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    missing: bool = False

@dataclass
class ScaleScore:
    scale: str                        # HB/Sunnybrook/Sydney
    total: float | None
    items: list[ItemScore]
    confidence: str = "moderate"
    notes: str = ""
    synkinesis_total: float | None = None   # 仅 Sydney 用

@dataclass
class GTComparison:
    item_id: str
    scale: str
    gt_value: float | None
    ai_value: float | None
    delta: float | None
    agree: bool | None

@dataclass
class CaseResult:
    meta: VideoMeta
    qc: QcReport
    segments: list[Segment]
    evidence: list[Evidence]
    scores: list[ScaleScore]
    gt_comparisons: list[GTComparison] = field(default_factory=list)
    model_version: str = "mock"
    prompt_version: str = "v0.1"
    created_at: str = ""
```

`src/fp/core/config.py`：

```python
@dataclass
class AppConfig:
    data_dir: str = "data"
    out_dir: str = "outputs"
    vlm_mode: str = "mock"            # mock/openai_compat
    vlm_base_url: str = "http://localhost:8000/v1"
    vlm_model: str = "Qwen/Qwen4-35B-A3B"
    vlm_api_key: str = "EMPTY"
    max_frames_per_clip: int = 16
```

`src/fp/core/jsonio.py`：`dump_json(obj, path)`、`load_json(path)`，处理 dataclass 嵌套和 `Path`。

### 3.1 统一 item_id（T5/T6 必须一致）

- **HB**：`hb.grade`（1–6）、`hb.rest_symmetry`、`hb.voluntary_motion`、`hb.synkinesis`
- **Sunnybrook**：`sb.rest_eye`、`sb.rest_cheek`、`sb.rest_mouth`、`sb.vol_forehead`、`sb.vol_eye_closure`、`sb.vol_smile`、`sb.vol_snarl`、`sb.vol_lip_pucker`、`sb.synk_forehead`、`sb.synk_eye_closure`、`sb.synk_smile`、`sb.synk_snarl`、`sb.synk_lip_pucker`、`sb.composite`
- **Sydney**：`syd.temporal`、`syd.zygomatic`、`syd.buccal`、`syd.marginal_mandibular`、`syd.cervical`、`syd.synkinesis`、`syd.movement_total`

`ScaleScore.total`：HB 为 1–6；Sunnybrook 为 composite 0–100；Sydney 为 movement_total 0–15，`synkinesis_total` 单独 0–3。

## 4. 任务板

| ID | 任务 | 写入范围 | 依赖 | 交付/验收 |
|---|---|---|---|---|
| T1 | 仓库骨架 + 共享契约 | `pyproject.toml`, `README.md`, `src/fp/__init__.py`, `src/fp/core/`, `tests/test_core.py` | 无 | 可 import；`pytest tests/test_core.py` 通过；字段名不变 |
| T2 | 视频读取 + 质控 | `src/fp/ingest/`, `tests/test_ingest.py` | T1 | `probe_video` / `run_qc` 对合成视频可用；缺失文件报错清晰 |
| T3 | 13 类时间定位 | `src/fp/segment/`, `tests/test_segment.py` | T1 | 输出 `list[Segment]`，排序、不重叠、attempt_index 正确；有边界用例 |
| T4 | 关键点/测量/证据 | `src/fp/measure/`, `tests/test_measure.py` | T1 | **本轮跳过**；pipeline 用 T7 最小关键帧证据，不依赖 T4 |
| T5 | VLM 适配 + prompt + JSON schema | `src/fp/vlm/`, `prompts/`, `tests/test_vlm.py` | T1 | `MockVLMClient` 返回 schema 合法 JSON；`OpenAICompatVLMClient` 可指向 vLLM；超时/重试有处理 |
| T6 | 三量表规则 + GT 对比 | `src/fp/scales/`, `tests/test_scales.py` | T1 | 正常/严重/缺失/Sydney 分开的边界用例通过；总分公式正确 |
| T7 | 编排 + CLI + 2 条视频跑通 | `src/fp/pipeline/`, `src/fp/cli.py`, `tests/test_pipeline.py` | T1–T6 | `python -m fp.cli run --video ... --out ...` 产出 `CaseResult` JSON；mock 模式可跑 |
| T8 | 前端可视化 | `web/` | T7 | 后续：时间轴、逐项分、证据跳转、PDF |
| T9 | PDF 报告 | `src/fp/report/` | T7 | 后续：三量表总分+细分+理由 |

## 5. 并行顺序

1. T1 已完成。
2. T2/T3/T5/T6 已完成；**T4 按用户要求跳过**。
3. T7 已完成（mock 模式 + 合成视频端到端）。
4. T8/T9 等真实 2 条视频跑通后再做。

## 6. 需要你提供

- **2 条视频的路径**（以及患侧、严重度、病因；有没有正常视频）。
- **逐项 GT**：三个量表的 item 分 + 理由；没有的项标 missing。
- **VLM 端点**：自托管 vLLM 的 `base_url` + model 名称；没有就先跑 mock。
- **先优化哪个动作**：smile / eye closure / 其他。

## 7. 完成定义（DoD）

- 当前环境没有 pytest，测试统一用标准库 `unittest`（或纯 assert + runner）；命令：`python -m unittest discover -s tests -v`。pyproject 里保留 pytest 作为未来可选依赖。
- 全部 `unittest` 通过（mock 模式）。
- 2 条视频能产出 `outputs/<video_id>/case.json`。
- `case.json` 含：segments、evidence、三量表逐项分、总分、model/prompt 版本、GT 对比（如有）。
- 每个 item 都能回跳到证据时间/关键帧。
- 不宣称统计验证；只写 smoke test 结果和错误分析。
