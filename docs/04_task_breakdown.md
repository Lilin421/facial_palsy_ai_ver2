# ä»»åŠ¡æ‹†è§£ v0.1ï¼š2 æ¡è§†é¢‘ smoke test

> ç›®æ ‡ï¼šæŠŠ `03_requirements_v0.3.md` æ‹†æˆå¯å¹¶è¡Œæ‰§è¡Œçš„å·¥ç¨‹ä»»åŠ¡ï¼Œäº¤ç»™å…¶ä»– agent å®žçŽ°ï¼›æœ¬è½®åªåšâ€œèƒ½è·‘é€šâ€çš„æœ€å°é“¾è·¯ï¼Œä¸åšç»Ÿè®¡éªŒè¯ã€ä¸åšå®Œæ•´ UIã€‚
>
> è§’è‰²ï¼šlead è´Ÿè´£æŽ¥å£/ä»»åŠ¡æ¿/é›†æˆ/éªŒæ”¶ï¼›å„ agent åªæ”¹è‡ªå·± write scope å†…çš„æ–‡ä»¶ã€‚

## 1. æœ¬æ¬¡è¦è·‘é€šçš„æœ€å°é“¾è·¯

```text
è§†é¢‘æ–‡ä»¶
  â†’ è¯»å–å…ƒæ•°æ®/è´¨æŽ§
  â†’ åˆ‡å‡º rest + 12 ç±»è¡¨æƒ…çš„ attempt
  â†’ å…³é”®ç‚¹/å‡ ä½•æµ‹é‡ + è¯æ®å…³é”®å¸§
  â†’ VLMï¼ˆQwen4-35B-A3B è‡ªæ‰˜ç®¡ï¼Œæˆ– mockï¼‰é€é¡¹è¯„åˆ†
  â†’ è§„åˆ™å¼•æ“Žåˆæˆ HB / Sunnybrook / Sydney
  â†’ è¾“å‡º CaseResult JSONï¼ˆå«é€é¡¹åˆ†ã€è¯æ®ã€ç‰ˆæœ¬ï¼‰
```

**ä¸åš**ï¼šå®Œæ•´å‰ç«¯ã€PDFã€ç»Ÿè®¡æ£€éªŒã€çºµå‘ã€eFACEã€çœŸå®ž GPU é›†ç¾¤è°ƒåº¦ã€‚

## 2. ç›®å½•ä¸Žå†™å…¥èŒƒå›´

```text
facial_palsy/
  pyproject.toml                  # T1
  README.md                       # T1
  src/fp/
    __init__.py                   # T1
    core/                         # T1ï¼šå¥‘çº¦ã€æ ‡ç­¾ã€é…ç½®ã€JSON
    ingest/                       # T2ï¼šè§†é¢‘è¯»å–ã€è´¨æŽ§
    segment/                      # T3ï¼šæ—¶é—´å®šä½
    measure/                      # T4ï¼šå…³é”®ç‚¹ã€æµ‹é‡ã€è¯æ®
    vlm/                          # T5ï¼šVLM å®¢æˆ·ç«¯ã€promptã€schema
    scales/                       # T6ï¼šä¸‰é‡è¡¨è§„åˆ™ã€æ ¡éªŒã€GT å¯¹æ¯”
    pipeline/                     # T7ï¼šç¼–æŽ’ï¼ˆleadï¼‰
    cli.py                        # T7ï¼ˆleadï¼‰
  prompts/                        # T5
  tests/
    test_core.py                  # T1
    test_ingest.py                # T2
    test_segment.py               # T3
    test_measure.py               # T4
    test_vlm.py                   # T5
    test_scales.py                # T6
    test_pipeline.py              # T7
  web/                            # T8ï¼ˆåŽç»­ï¼‰
  docs/                           # lead
```

**è§„åˆ™**ï¼šæ¯ä¸ª agent åªå†™è‡ªå·±èŒƒå›´å†…çš„æ–‡ä»¶ï¼›éœ€è¦æ”¹åˆ«äººçš„æŽ¥å£ï¼Œå…ˆåœ¨ä»»åŠ¡é‡Œç•™è¨€/æŠ¥å‘Šï¼Œä¸è¦ç›´æŽ¥æ”¹ã€‚

## 3. å…±äº«å¥‘çº¦ï¼ˆT1 å¿…é¡»å®žçŽ°ï¼‰

`src/fp/core/labels.py`ï¼š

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

`src/fp/core/models.py`ï¼šç”¨ dataclassï¼Œæä¾› `to_dict()`ï¼Œå­—æ®µå¦‚ä¸‹ï¼ˆå¯åŠ é»˜è®¤å€¼ï¼Œä¸è¦æ”¹å­—æ®µåï¼‰ï¼š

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
    label: str                        # LABELS ä¹‹ä¸€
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
    synkinesis_total: float | None = None   # ä»… Sydney ç”¨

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

`src/fp/core/config.py`ï¼š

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

`src/fp/core/jsonio.py`ï¼š`dump_json(obj, path)`ã€`load_json(path)`ï¼Œå¤„ç† dataclass åµŒå¥—å’Œ `Path`ã€‚

### 3.1 ç»Ÿä¸€ item_idï¼ˆT5/T6 å¿…é¡»ä¸€è‡´ï¼‰

- **HB**ï¼š`hb.grade`ï¼ˆ1â€“6ï¼‰ã€`hb.rest_symmetry`ã€`hb.voluntary_motion`ã€`hb.synkinesis`
- **Sunnybrook**ï¼š`sb.rest_eye`ã€`sb.rest_cheek`ã€`sb.rest_mouth`ã€`sb.vol_forehead`ã€`sb.vol_eye_closure`ã€`sb.vol_smile`ã€`sb.vol_snarl`ã€`sb.vol_lip_pucker`ã€`sb.synk_forehead`ã€`sb.synk_eye_closure`ã€`sb.synk_smile`ã€`sb.synk_snarl`ã€`sb.synk_lip_pucker`ã€`sb.composite`
- **Sydney**ï¼š`syd.temporal`ã€`syd.zygomatic`ã€`syd.buccal`ã€`syd.marginal_mandibular`ã€`syd.cervical`ã€`syd.synkinesis`ã€`syd.movement_total`

`ScaleScore.total`ï¼šHB ä¸º 1â€“6ï¼›Sunnybrook ä¸º composite 0â€“100ï¼›Sydney ä¸º movement_total 0â€“15ï¼Œ`synkinesis_total` å•ç‹¬ 0â€“3ã€‚

## 4. ä»»åŠ¡æ¿

| ID | ä»»åŠ¡ | å†™å…¥èŒƒå›´ | ä¾èµ– | äº¤ä»˜/éªŒæ”¶ |
|---|---|---|---|---|
| T1 | ä»“åº“éª¨æž¶ + å…±äº«å¥‘çº¦ | `pyproject.toml`, `README.md`, `src/fp/__init__.py`, `src/fp/core/`, `tests/test_core.py` | æ—  | å¯ importï¼›`pytest tests/test_core.py` é€šè¿‡ï¼›å­—æ®µåä¸å˜ |
| T2 | è§†é¢‘è¯»å– + è´¨æŽ§ | `src/fp/ingest/`, `tests/test_ingest.py` | T1 | `probe_video` / `run_qc` å¯¹åˆæˆè§†é¢‘å¯ç”¨ï¼›ç¼ºå¤±æ–‡ä»¶æŠ¥é”™æ¸…æ™° |
| T3 | 13 ç±»æ—¶é—´å®šä½ | `src/fp/segment/`, `tests/test_segment.py` | T1 | è¾“å‡º `list[Segment]`ï¼ŒæŽ’åºã€ä¸é‡å ã€attempt_index æ­£ç¡®ï¼›æœ‰è¾¹ç•Œç”¨ä¾‹ |
| T4 | å…³é”®ç‚¹/æµ‹é‡/è¯æ® | `src/fp/measure/`, `tests/test_measure.py` | T1 | **æœ¬è½®è·³è¿‡**ï¼›pipeline ç”¨ T7 æœ€å°å…³é”®å¸§è¯æ®ï¼Œä¸ä¾èµ– T4 |
| T5 | VLM é€‚é… + prompt + JSON schema | `src/fp/vlm/`, `prompts/`, `tests/test_vlm.py` | T1 | `MockVLMClient` è¿”å›ž schema åˆæ³• JSONï¼›`OpenAICompatVLMClient` å¯æŒ‡å‘ vLLMï¼›è¶…æ—¶/é‡è¯•æœ‰å¤„ç† |
| T6 | ä¸‰é‡è¡¨è§„åˆ™ + GT å¯¹æ¯” | `src/fp/scales/`, `tests/test_scales.py` | T1 | æ­£å¸¸/ä¸¥é‡/ç¼ºå¤±/Sydney åˆ†å¼€çš„è¾¹ç•Œç”¨ä¾‹é€šè¿‡ï¼›æ€»åˆ†å…¬å¼æ­£ç¡® |
| T7 | ç¼–æŽ’ + CLI + 2 æ¡è§†é¢‘è·‘é€š | `src/fp/pipeline/`, `src/fp/cli.py`, `tests/test_pipeline.py` | T1â€“T6 | `python -m fp.cli run --video ... --out ...` äº§å‡º `CaseResult` JSONï¼›mock æ¨¡å¼å¯è·‘ |
| T8 | å‰ç«¯å¯è§†åŒ– | `web/` | T7 | åŽç»­ï¼šæ—¶é—´è½´ã€é€é¡¹åˆ†ã€è¯æ®è·³è½¬ã€PDF |
| T9 | PDF æŠ¥å‘Š | `src/fp/report/` | T7 | åŽç»­ï¼šä¸‰é‡è¡¨æ€»åˆ†+ç»†åˆ†+ç†ç”± |

## 5. å¹¶è¡Œé¡ºåº

1. T1 å·²å®Œæˆã€‚
2. T2/T3/T5/T6 å·²å®Œæˆï¼›**T4 æŒ‰ç”¨æˆ·è¦æ±‚è·³è¿‡**ã€‚
3. T7 å·²å®Œæˆï¼ˆmock æ¨¡å¼ + åˆæˆè§†é¢‘ç«¯åˆ°ç«¯ï¼‰ã€‚
4. T8/T9 ç­‰çœŸå®ž 2 æ¡è§†é¢‘è·‘é€šåŽå†åšã€‚

## 6. éœ€è¦ä½ æä¾›

- **2 æ¡è§†é¢‘çš„è·¯å¾„**ï¼ˆä»¥åŠæ‚£ä¾§ã€ä¸¥é‡åº¦ã€ç—…å› ï¼›æœ‰æ²¡æœ‰æ­£å¸¸è§†é¢‘ï¼‰ã€‚
- **é€é¡¹ GT**ï¼šä¸‰ä¸ªé‡è¡¨çš„ item åˆ† + ç†ç”±ï¼›æ²¡æœ‰çš„é¡¹æ ‡ missingã€‚
- **VLM ç«¯ç‚¹**ï¼šè‡ªæ‰˜ç®¡ vLLM çš„ `base_url` + model åç§°ï¼›æ²¡æœ‰å°±å…ˆè·‘ mockã€‚
- **å…ˆä¼˜åŒ–å“ªä¸ªåŠ¨ä½œ**ï¼šsmile / eye closure / å…¶ä»–ã€‚

## 7. å®Œæˆå®šä¹‰ï¼ˆDoDï¼‰

- å½“å‰çŽ¯å¢ƒæ²¡æœ‰ pytestï¼Œæµ‹è¯•ç»Ÿä¸€ç”¨æ ‡å‡†åº“ `unittest`ï¼ˆæˆ–çº¯ assert + runnerï¼‰ï¼›å‘½ä»¤ï¼š`python -m unittest discover -s tests -v`ã€‚pyproject é‡Œä¿ç•™ pytest ä½œä¸ºæœªæ¥å¯é€‰ä¾èµ–ã€‚
- å…¨éƒ¨ `unittest` é€šè¿‡ï¼ˆmock æ¨¡å¼ï¼‰ã€‚
- 2 æ¡è§†é¢‘èƒ½äº§å‡º `outputs/<video_id>/case.json`ã€‚
- `case.json` å«ï¼šsegmentsã€evidenceã€ä¸‰é‡è¡¨é€é¡¹åˆ†ã€æ€»åˆ†ã€model/prompt ç‰ˆæœ¬ã€GT å¯¹æ¯”ï¼ˆå¦‚æœ‰ï¼‰ã€‚
- æ¯ä¸ª item éƒ½èƒ½å›žè·³åˆ°è¯æ®æ—¶é—´/å…³é”®å¸§ã€‚
- ä¸å®£ç§°ç»Ÿè®¡éªŒè¯ï¼›åªå†™ smoke test ç»“æžœå’Œé”™è¯¯åˆ†æžã€‚
