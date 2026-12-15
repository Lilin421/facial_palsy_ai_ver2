# Qwen4-35B-A3B æ¨¡åž‹ä¸‹è½½ä¸Žéƒ¨ç½²å‡†å¤‡ï¼ˆT8ï¼‰

**çŠ¶æ€**ï¼šè„šæœ¬/æ¸…å•/æ–‡æ¡£å·²å°±ç»ªï¼›**å°šæœªä¸‹è½½ä»»ä½•æƒé‡**ã€‚
**é€‚ç”¨**ï¼šP0 smoke test çš„è‡ªæ‰˜ç®¡ vLLMï¼ˆ`--vlm openai_compat`ï¼‰ï¼›mock æ¨¡å¼ä¸éœ€è¦æœ¬æ–‡ä»¶ã€‚

> **å½“å‰è¿™å° Windows æœºå™¨æ²¡æœ‰å¤–ç½‘ï¼Œä¹Ÿæ²¡æœ‰ NVIDIA GPU**ï¼šHF / HF-mirror / ModelScope éƒ½è¿žä¸ä¸Šã€‚
> å› æ­¤æœ¬ä»»åŠ¡çš„äº¤ä»˜ç‰©æ˜¯ **å¯ç§»æ¤çš„ä¸‹è½½è„šæœ¬ + æ¨¡åž‹æ¸…å• + æ“ä½œæ–‡æ¡£**ï¼Œå®žé™…ä¸‹è½½åœ¨**æœ‰ç½‘ç»œçš„
> Linux äº‘ GPU**ï¼ˆæŽ¨èï¼‰æˆ–ä¸€å°æœ‰ç½‘ã€æœ‰è¶³å¤Ÿç£ç›˜çš„æœºå™¨ä¸Šæ‰§è¡Œã€‚æœ¬æ–‡æ¡£é‡Œæ‰€æœ‰ä½“ç§¯éƒ½æ˜¯**ä¼°ç®—**ï¼Œ
> ä¸æ˜¯å®žæµ‹å€¼ã€‚

---

## 1. äº¤ä»˜ç‰©ä¸ŽèŒè´£

| æ–‡ä»¶ | ä½œç”¨ |
|---|---|
| `scripts/download_qwen4.py` | å°è£… `huggingface_hub.snapshot_download`ï¼šå‚æ•°è§£æžã€`--dry-run`ã€ç£ç›˜æ£€æŸ¥ã€endpoint è®¾ç½®ã€ä¸‹è½½åŽæ ¡éªŒ |
| `deploy/model/model_manifest.json` | å”¯ä¸€äº‹å®žæ¥æºï¼šrepoã€licenseã€BF16/FP8/4-bit ä½“ç§¯ä¼°ç®—ã€æœ€å° GPU å»ºè®®ã€å¿…éœ€æ–‡ä»¶ã€æ ¡éªŒæ–¹å¼ |
| `tests/test_model_download.py` | 47 ä¸ª `unittest` ç”¨ä¾‹ï¼Œ**ä¸è”ç½‘**ï¼Œè¦†ç›– dry-run / å‚æ•° / ç£ç›˜ / manifest / å‡ hub ä¸‹è½½è·¯å¾„ |
| `docs/06_model_download.md` | æœ¬æ–‡æ¡£ |

è„šæœ¬**ä¸æŽ¥å—ä¹Ÿä¸è®°å½• token**ï¼šè®¤è¯èµ° `hf auth login` ç¼“å­˜æˆ– `HF_TOKEN` çŽ¯å¢ƒå˜é‡ï¼Œ
è„šæœ¬é‡Œæ²¡æœ‰ token å­—æ®µï¼Œä¹Ÿä¸ä¼šæŠŠå®ƒå†™è¿›æ—¥å¿—æˆ–æ–‡ä»¶ã€‚

---

## 2. å¿«é€Ÿå¼€å§‹ï¼ˆä»»ä½•æœºå™¨éƒ½èƒ½è·‘ï¼Œä¸è”ç½‘ï¼‰

åœ¨ä»“åº“æ ¹ç›®å½•ï¼š

```powershell
python scripts/download_qwen4.py --dry-run
```

æœ¬æœºå®žæµ‹è¾“å‡ºï¼ˆèŠ‚é€‰ï¼Œ2026-12-08ï¼ŒWindows / æ—  GPU / æ— å¤–ç½‘ï¼‰ï¼š

```text
========================================================================
Qwen4 model download - DRY RUN (no network, nothing is downloaded)
========================================================================
  repo          : Qwen/Qwen4-35B-A3B
  revision      : <default branch> (pin a commit sha for reproducibility)
  local dir     : C:\Users\<user>\Desktop\å®žä¹ \facial_palsy\models\Qwen4-35B-A3B
  endpoint      : <unset> -> https://huggingface.co
  max workers   : 8
  manifest      : ...\deploy\model\model_manifest.json
------------------------------------------------------------------------
  variant       : bf16  (safetensors (BF16))
  license       : Apache-2.0
  model         : Qwen4-35B-A3B (BF16)
  params        : 35B total / 3B active
  modalities    : text, image, video
  est. size     : 74 GB (range 70-80 GB) [ESTIMATE, not measured]
  min GPU VRAM  : 80 GB (recommendation, verify on real clips)
  centre est.   : 74.0 GB
  disk required : 100.0 GB (upper bound + 20 GB buffer)
------------------------------------------------------------------------
  target volume : ...\facial_palsy
  free space    : 240.7 GB
  required      : 100.0 GB (weights upper bound + safety buffer)
  disk check    : OK
------------------------------------------------------------------------
  files to download (allow_patterns):
    - config.json
    - generation_config.json
    - tokenizer_config.json
    ...
------------------------------------------------------------------------
  dry run OK (exit 0). No network access was attempted.
```

`--dry-run` çš„è¡Œä¸ºçº¦å®šï¼š

- **ä¸è”ç½‘ã€ä¸ import `huggingface_hub`**ï¼ˆæ‰€ä»¥ç¦»çº¿æœºå™¨æ²¡è£…è¿™ä¸ªåŒ…ä¹Ÿèƒ½è·‘ï¼‰ï¼›
- **ä¸åˆ›å»ºç›®æ ‡ç›®å½•**ï¼›
- æ‰“å° repo / ç›®æ ‡ç›®å½• / é¢„è®¡å¤§å°ï¼ˆä»Ž manifest è¯»å–ï¼‰/ å½“å‰å¯ç”¨ç©ºé—´ / å°†æ‰§è¡Œçš„å‘½ä»¤ï¼›
- ç£ç›˜ä¸å¤Ÿæ—¶åªæ‰“å° `FAIL` å’Œ `NOTE`ï¼Œä»ç„¶ **exit 0**ï¼ˆå› ä¸ºçœŸå®žä¸‹è½½è¿˜æ²¡å‘ç”Ÿï¼‰ã€‚

é€€å‡ºç çº¦å®šï¼š

| é€€å‡ºç  | å«ä¹‰ |
|---|---|
| 0 | æˆåŠŸï¼ˆdry-run æˆ–çœŸå®žä¸‹è½½ + æ ¡éªŒé€šè¿‡ï¼‰ |
| 1 | ä¸‹è½½å¤±è´¥æˆ–ä¸‹è½½åŽæ ¡éªŒç¼ºå¿…éœ€æ–‡ä»¶ï¼ˆstderr æœ‰ä¸‹ä¸€æ­¥æç¤ºï¼‰ |
| 2 | ç”¨æ³•/manifest é”™è¯¯ï¼ˆmanifest ä¸å­˜åœ¨ã€JSON åã€repo ä¸åœ¨æ¸…å•é‡Œï¼‰ |
| 3 | ç£ç›˜ç©ºé—´ä¸è¶³ï¼Œ**æœªå¼€å§‹ä¸‹è½½** |
| 130 | Ctrl-C ä¸­æ–­ï¼ˆé‡è·‘åŒä¸€å‘½ä»¤å³å¯æ–­ç‚¹ç»­ä¼ ï¼‰ |

æµ‹è¯•ï¼š

```powershell
python -m unittest discover -s tests -p "test_model_download.py" -v
# Ran 47 tests ... OKï¼ˆæœ¬æœºå®žæµ‹ï¼‰
```

---

## 3. Linux äº‘ GPU æŽ¨èæµç¨‹

### 3.1 é€‰æœºå™¨ä¸Žç£ç›˜

- **BF16** éœ€è¦ ~70â€“80 GB æƒé‡ + ä½™é‡ â†’ è‡³å°‘ **200 GB** æ•°æ®ç›˜ï¼›ç”¨ `--local-dir` æŒ‡åˆ°æ•°æ®ç›˜ï¼Œ
  ä¸è¦ç”¨ç³»ç»Ÿç›˜ã€‚
- **FP8** ~35â€“40 GB â†’ 100 GB ç›˜å¤Ÿã€‚
- æ•°æ®ç›˜æ–‡ä»¶ç³»ç»Ÿç”¨ ext4/xfs å³å¯ï¼›**ä¸è¦**æŠŠæƒé‡æ”¾ `/tmp`ï¼ˆå¾ˆå¤šäº‘ä¸»æœº `/tmp` æ˜¯å†…å­˜ç›˜æˆ–å°åˆ†åŒºï¼‰ã€‚
- ç›®å½•å»ºè®®ï¼š`/data/models/Qwen4-35B-A3B`ï¼ˆç‹¬ç«‹äºŽä»£ç ä»“åº“ï¼‰ã€‚

### 3.2 å®‰è£…ä¾èµ–

```bash
python -m pip install "huggingface_hub>=0.26"
# å¯é€‰ï¼šå¤šçº¿ç¨‹åŠ é€Ÿï¼ˆä¹Ÿéœ€è¦ C åº“æ”¯æŒï¼‰
# python -m pip install hf_xfer
```

### 3.3 è®¤è¯ï¼ˆç»ä¸æŠŠ token å†™è¿›è„šæœ¬ï¼‰

```bash
# æ–¹å¼ Aï¼šäº¤äº’ç™»å½•ï¼Œå‡­æ®ç¼“å­˜åœ¨ ~/.cache/huggingface
hf auth login

# æ–¹å¼ Bï¼šçŽ¯å¢ƒå˜é‡ï¼ˆCI / ä¸´æ—¶æœºå™¨ï¼‰
export HF_TOKEN=hf_xxx    # åªæ”¾åœ¨ shell ä¼šè¯é‡Œï¼Œä¸è¦ echoã€ä¸è¦è¿› git
```

> `Qwen/Qwen4-35B-A3B` æ˜¯ Apache-2.0 å¼€æ”¾æƒé‡ï¼Œé€šå¸¸ä¸éœ€è¦å®¡æ‰¹ï¼›å¦‚æžœæ¢æˆ gated repoï¼Œ
> éœ€è¦å…ˆç”¨åŒä¸€è´¦å·åœ¨æ¨¡åž‹é¡µæŽ¥å— licenseï¼Œå¦åˆ™ä¼š 403ã€‚

### 3.4 é€‰é•œåƒï¼ˆå¤–ç½‘æ…¢/è¢«å¢™æ—¶ï¼‰

è„šæœ¬çš„ `--endpoint` ä¼š**åœ¨è°ƒç”¨ `snapshot_download` å‰**è®¾ç½® `HF_ENDPOINT`ï¼Œ
ä¹Ÿå¯ä»¥æ‰‹åŠ¨ exportï¼š

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

| `--endpoint` å–å€¼ | å®žé™… URL |
|---|---|
| `huggingface` | `https://huggingface.co` |
| `hf-mirror` | `https://hf-mirror.com` |
| ä»»æ„ URL | åŽŸæ ·ä½¿ç”¨ï¼ˆè‡ªå»ºé•œåƒ/ä¼ä¸šä»£ç†ï¼‰ |

æ³¨æ„ ModelScope ä¸æ˜¯å…¼å®¹çš„ HF endpointï¼Œä¸èƒ½ç›´æŽ¥ç”¨ `HF_ENDPOINT` æŒ‡è¿‡åŽ»ï¼›
å®žåœ¨åªèƒ½èµ° ModelScope æ—¶ï¼Œç”¨ ModelScope è‡ªå·±çš„ SDK ä¸‹è½½åŽå†æŠŠç›®å½•äº¤ç»™ vLLMã€‚

### 3.5 å…ˆ dry-runï¼Œå†çœŸè·‘

```bash
cd /path/to/facial_palsy
python scripts/download_qwen4.py --dry-run \
  --local-dir /data/models/Qwen4-35B-A3B \
  --endpoint hf-mirror

# æ²¡é—®é¢˜å†çœŸè·‘ï¼ˆå…ˆå¼€ tmuxï¼Œé¿å… SSH æ–­å¼€ä¸­æ–­ä¸‹è½½ï¼‰
tmux new -s qwen4
# â€”â€” åœ¨ tmux ä¼šè¯é‡Œæ‰§è¡Œä¸‹é¢è¿™æ¡ â€”â€”

python scripts/download_qwen4.py \
  --repo Qwen/Qwen4-35B-A3B \
  --local-dir /data/models/Qwen4-35B-A3B \
  --endpoint hf-mirror \
  --revision <commit_sha> \
  --max-workers 8
```

`--revision` å»ºè®®é’‰ä¸€ä¸ª commit shaï¼ˆå¯å¤çŽ°ï¼›é¡¹ç›®è¦æ±‚è®°å½•æ¨¡åž‹ç‰ˆæœ¬ï¼‰ã€‚
`--include` é»˜è®¤å– manifest çš„ `download_include`ï¼Œå³ï¼š
`config.json`ã€`generation_config.json`ã€`tokenizer*`ã€`chat_template.jinja`ã€
`preprocessor_config.json`ã€`video_preprocessor_config.json`ã€`*.safetensors`ã€
`*.safetensors.index.json`ã€‚

> å¦‚æžœ manifest é‡Œçš„æ–‡ä»¶åå’ŒçœŸå®ž repo ä¸ä¸€è‡´ï¼ŒçœŸè·‘çš„ stderr ä¼šåˆ—å‡º
> `missing required` / `missing optional`ï¼›æŒ‰çœŸå®žæ–‡ä»¶åˆ—è¡¨ä¿®ä¸€æ¬¡ manifest å³å¯ï¼ˆè§ç¬¬ 7 èŠ‚ï¼‰ã€‚

### 3.6 æ–­ç‚¹ç»­ä¼ 

`huggingface_hub` çš„æœºåˆ¶ï¼šæœªå®Œæˆçš„æ–‡ä»¶ä¿ç•™ä¸º `*.incomplete`ï¼Œé‡è·‘åŒä¸€æ¡å‘½ä»¤ä¼šä»Žæ–­ç‚¹ç»§ç»­ã€‚
æ‰€ä»¥ï¼š

- ç½‘ç»œæ–­äº† **ç›´æŽ¥é‡è·‘åŒä¸€æ¡å‘½ä»¤**ï¼Œä¸è¦åˆ ç›®å½•ï¼›
- æƒ³æ ¡éªŒâ€œæœ‰æ²¡æœ‰ä¸‹å®Œâ€ï¼Œçœ‹ä¸‹è½½ç»“æŸæ—¶çš„ `downloaded files` / `total size` / `verification : OK`ï¼›
- åªæœ‰ç¡®å®šå¿«ç…§åäº†æ‰ `rm -rf` ç›®æ ‡ç›®å½•é‡æ¥ã€‚

### 3.7 ä¸‹è½½åŽæ ¡éªŒ

è„šæœ¬å·²ç»è‡ªåŠ¨æ£€æŸ¥å¿…éœ€æ–‡ä»¶ï¼ˆ`config.json` / `generation_config.json` / `tokenizer*` /
`*.safetensors.index.json`ï¼‰ã€‚å†è¡¥äººå·¥æ£€æŸ¥ï¼š

```bash
cd /data/models/Qwen4-35B-A3B
ls -lh
du -sh .

# 1) index é‡Œåˆ—å‡ºçš„æ¯ä¸ª shard éƒ½è¦å­˜åœ¨
python - <<'PY'
import json, pathlib
d = pathlib.Path(".")
for idx in d.glob("*.safetensors.index.json"):
    weight_map = json.loads(idx.read_text())["weight_map"]
    shards = sorted(set(weight_map.values()))
    missing = [s for s in shards if not (d / s).is_file()]
    print(idx.name, "shards:", len(shards), "missing:", missing)
PY

# 2) config / tokenizer / generation_config æ˜¯åˆæ³• JSON
python - <<'PY'
import json, pathlib
for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
    p = pathlib.Path(name)
    print(name, "OK" if p.is_file() else "MISSING")
    if p.is_file():
        json.loads(p.read_text())
PY

# 3) è®°å½• sha256ï¼ˆå†™å›ž manifest / lockfileï¼‰
sha256sum config.json tokenizer_config.json *.safetensors.index.json
```

`safetensors` æ–‡ä»¶æœ¬èº«çš„å®Œæ•´æ€§ï¼š`huggingface_hub` ä¸‹è½½ LFS æ–‡ä»¶æ—¶æŒ‰ repo çš„ sha256 æ ¡éªŒï¼›
å¦‚éœ€äºŒæ¬¡ç¡®è®¤ï¼Œç”¨ `safetensors` åº“çš„ `safe_open` é€ä¸ªæ‰“å¼€ï¼Œæˆ–å¯¹æ¯” `sha256sum` ä¸Ž
HF API è¿”å›žçš„ `lfs.oid`ã€‚

### 3.8 äº¤ç»™ vLLMï¼ˆç¤ºä¾‹ï¼Œå‚æ•°ä»¥å®žé™… vLLM ç‰ˆæœ¬ä¸ºå‡†ï¼‰

```bash
vllm serve /data/models/Qwen4-35B-A3B \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"video": 1, "image": 4}'
```

- 1M context æ˜¯æ¨¡åž‹ä¸Šé™ï¼Œ**ä¸æ˜¯**éƒ¨ç½²å»ºè®®ï¼›è§†é¢‘ KV cache å¾ˆåƒæ˜¾å­˜ï¼Œå…ˆä»Ž 32k å·¦å³èµ·è°ƒï¼›
- æœåŠ¡èµ·æ¥åŽï¼ŒæŠŠ `src/fp/core/config.py` çš„ `vlm_mode` æ”¹æˆ `openai_compat`ã€
  `vlm_base_url` æŒ‡åˆ° `http://<host>:8000/v1`ã€`vlm_model` ç”¨ `--served-model-name` çš„å€¼ã€‚
- é¡¹ç›®æ–‡æ¡£è¦æ±‚è®°å½•ï¼šæ¨¡åž‹ IDã€é‡åŒ–æ–¹å¼ã€prompt ç‰ˆæœ¬ã€æŽ¨ç†å‚æ•°ï¼ˆFR-09ï¼‰ã€‚

---

## 4. Windows æœ¬åœ°æµç¨‹ï¼ˆæœ‰ç½‘ã€æœ‰ç£ç›˜çš„æœºå™¨ï¼‰

**ä¸å»ºè®®**æŠŠ 70 GB+ çš„æƒé‡æ”¾ C ç›˜ï¼ˆç³»ç»Ÿç›˜ï¼‰ï¼Œä¹Ÿä¸å»ºè®®æ”¾åœ¨ OneDrive / åŒæ­¥ç›®å½•é‡Œã€‚
æŽ¨è D: æˆ–å¤–æŽ¥ NVMe æ•°æ®ç›˜ï¼š`D:\models\Qwen4-35B-A3B`ã€‚

```powershell
# 1) è£…ä¾èµ–ï¼ˆæœ‰ç½‘ï¼‰
py -m pip install "huggingface_hub>=0.26"

# 2) è®¤è¯
hf auth login

# 3) é•œåƒï¼ˆå¯é€‰ï¼‰
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 4) å…ˆ dry-run çœ‹ç©ºé—´ï¼Œå†çœŸè·‘
python scripts/download_qwen4.py --dry-run --local-dir "D:\models\Qwen4-35B-A3B"
python scripts/download_qwen4.py --local-dir "D:\models\Qwen4-35B-A3B" `
  --revision <commit_sha>
```

Windows æ³¨æ„ç‚¹ï¼š

1. **ç©ºé—´**ï¼šBF16 è‡³å°‘ç•™ 200 GBï¼›FP8 è‡³å°‘ 100 GBã€‚å¯ç”¨ `Get-PSDrive D` çœ‹å‰©ä½™ç©ºé—´
   ï¼ˆdry-run ä¼šè‡ªåŠ¨æ£€æŸ¥ç›®æ ‡ç›˜ï¼‰ã€‚
2. **é•¿è·¯å¾„**ï¼š`*.safetensors` æ–‡ä»¶åä¸é•¿ï¼Œä½†ç¼“å­˜è·¯å¾„å¯èƒ½è¶… 260 å­—ç¬¦ã€‚å»ºè®®å¼€å¯é•¿è·¯å¾„æ”¯æŒ
   ï¼ˆç®¡ç†å‘˜ PowerShellï¼‰ï¼š
   ```powershell
   Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' `
     -Name LongPathsEnabled -Value 1
   ```
3. **æ€æ¯’/Defender**ï¼šå‡ å GB çš„å¤šçº¿ç¨‹å†™å…¥å®¹æ˜“è¢«å®žæ—¶æ‰«ææ‹–æ…¢ï¼Œå¯æŠŠç›®æ ‡ç›®å½•åŠ å…¥æŽ’é™¤é¡¹ã€‚
4. **C ç›˜ç¼“å­˜**ï¼š`huggingface_hub` å¦æœ‰ä¸€ä»½ç¼“å­˜ï¼ˆé»˜è®¤ `%USERPROFILE%\.cache\huggingface`ï¼‰ã€‚
   ç”¨ `--local-dir` æ—¶æƒé‡è½åœ¨ç›®æ ‡ç›®å½•ï¼Œä½†ç¼“å­˜å…ƒæ•°æ®ä»åœ¨ C ç›˜ï¼›å¦‚æžœ C ç›˜ç´§å¼ ï¼Œè®¾
   `$env:HF_HOME = "D:\hf-cache"`ã€‚
5. ä¸‹è½½ä¸­æ–­åŒæ ·ç›´æŽ¥é‡è·‘å‘½ä»¤å³å¯ç»­ä¼ ã€‚
6. æœ¬æœºï¼ˆæ—  GPUï¼‰**å¯ä»¥ä¸‹è½½ï¼Œä½†ä¸èƒ½æŽ¨ç†**ï¼›æŽ¨ç†è¦åŽ»äº‘ GPU æˆ–ç”¨ mockã€‚

---

## 5. åªä¸‹è½½æŽ¨ç†å¿…éœ€çš„æ–‡ä»¶ï¼Œä¸è¦ `.git`

- `snapshot_download` **ä¸ä¼š**ä¸‹è½½ repo çš„ `.git`ï¼›`--include` ç™½åå•ä¹ŸæŽ’é™¤äº†
  README / ç¤ºä¾‹å›¾ / eval è„šæœ¬ã€‚**ä¸è¦**ç”¨ `git clone` + `git lfs pull` æ‹¿æƒé‡
  ï¼ˆæ…¢ã€åŒå€ç£ç›˜ã€å®¹æ˜“ç•™ `.git/lfs` ä¸´æ—¶æ–‡ä»¶ï¼‰ã€‚
- æŽ¨ç†å¿…éœ€ï¼š`config.json`ã€`generation_config.json`ã€tokenizer ç›¸å…³æ–‡ä»¶ã€
  `preprocessor_config.json` / `video_preprocessor_config.json`ï¼ˆè§†é¢‘è¾“å…¥ç”¨ï¼‰ã€
  `*.safetensors` + `*.safetensors.index.json`ã€‚
- **ä¸è¦æäº¤æƒé‡**ï¼šæœ¬ä»“åº“ç›®å‰è¿˜æ²¡æœ‰ `.git` / `.gitignore`ï¼ˆå°šæœªåˆå§‹åŒ–ï¼‰ã€‚ä¸€æ—¦ `git init`ï¼Œ
  ç¬¬ä¸€ä»¶äº‹æ˜¯åŠ ï¼š
  ```text
  models/
  *.safetensors
  *.incomplete
  ```
  æƒé‡åªæ”¾æ•°æ®ç›˜ï¼Œmanifest æ‰æ˜¯è¿›ä»“åº“çš„ä¸œè¥¿ã€‚

---

## 6. ç²¾åº¦é€‰æ‹©ï¼šBF16 / FP8 / 4-bit

| å˜ä½“ | repo | ä¼°ç®—ä½“ç§¯ | æœ€å° GPUï¼ˆä¼°ç®—ï¼‰ | è¯´æ˜Ž |
|---|---|---|---|---|
| BF16 | `Qwen/Qwen4-35B-A3B` | ~70â€“80 GB | 80 GBï¼ˆH100/A100ï¼‰ | ç²¾åº¦åŸºå‡†ï¼›å•å¡åç´§ï¼Œé•¿è§†é¢‘è¦ tensor parallel |
| FP8 | `Qwen/Qwen4-35B-A3B-FP8` | ~35â€“40 GB | 48 GBï¼ˆ80 GB æ›´ç¨³ï¼‰ | éœ€è¦ Hopper/Ada ç±» FP8 æ”¯æŒ |
| 4-bit | æ— ç¡®è®¤çš„å…¬å¼€ repoï¼ˆéœ€è‡ªè¡Œé‡åŒ–ï¼‰ | ~18â€“25 GB | 32 GBï¼ˆ24 GB å¾ˆç´§ï¼‰ | è´¨é‡å¯¹ä¸´åºŠè¯„åˆ†**æœªéªŒè¯**ï¼Œå¿…é¡»å’Œ BF16 åœ¨ 2 æ¡ smoke è§†é¢‘ä¸Š A/B |

æ‰€æœ‰ä½“ç§¯éƒ½æ˜¯ `35B Ã— æ¯å‚æ•°å­—èŠ‚æ•° + è§†è§‰ç¼–ç å™¨/ç´¢å¼•å¼€é”€` çš„**ä¼°ç®—**ï¼Œmanifest é‡Œ
`size_is_estimate: true`ï¼›é¦–æ¬¡çœŸå®žä¸‹è½½åŽè¯·æŠŠå®žæµ‹å€¼å†™å›žã€‚
GPU å»ºè®®åŒæ ·æ˜¯ä¼°ç®—ï¼šè§†é¢‘è¾“å…¥æ—¶ **KV cache æ‰æ˜¯ç“¶é¢ˆ**ï¼Œå…ˆå° `max_model_len` è·‘é€šå†æ”¾å¤§ã€‚
ï¼ˆ`03_requirements_v0.3.md` å¼•ç”¨çš„ç¬¬ä¸‰æ–¹ 4-bit 21â€“25 GB ç»„åˆä¸Žæœ¬è¡¨èŒƒå›´ä¸€è‡´ï¼Œä½†åŒæ ·æœªç»æœ¬æœºå®žæµ‹ã€‚ï¼‰

---

## 7. å¸¸è§é”™è¯¯

| çŽ°è±¡ | åŽŸå›  / å¤„ç† |
|---|---|
| `401 Unauthorized` | æ²¡ç™»å½•ã€‚`hf auth login` æˆ–è®¾ `HF_TOKEN`ã€‚**ä¸è¦æŠŠ token å†™è¿›è„šæœ¬/å‘½ä»¤åŽ†å²** |
| `403 Forbidden` / gated | repo éœ€è¦å…ˆæŽ¥å— licenseï¼ˆç”¨åŒä¸€è´¦å·æ‰“å¼€æ¨¡åž‹é¡µç‚¹åŒæ„ï¼‰ï¼Œæˆ– token æ— æƒé™ |
| `No space left on device` / `Disk full` | ç£ç›˜ä¸è¶³ã€‚å…ˆ `--dry-run` çœ‹ `disk required`ï¼Œæ¢ `--local-dir` åˆ°å¤§ç›˜ï¼›è„šæœ¬åœ¨çœŸè·‘å‰å°±ä¼šæ‹¦ï¼ˆexit 3ï¼‰ |
| `404` / `Repository Not Found` | `--repo` / `--revision` æ‹¼é”™ï¼Œæˆ–é•œåƒä¸Šæ²¡æœ‰è¿™ä¸ª repo |
| é•œåƒç›¸å…³ SSL / è¿žæŽ¥é”™è¯¯ | ç¡®è®¤ `HF_ENDPOINT` æ­£ç¡®ï¼ˆ`hf-mirror` ä¼šå±•å¼€æˆ URLï¼‰ï¼›å…¬å¸ä»£ç†éœ€è®¾ `HTTPS_PROXY`ï¼›è¯ä¹¦é—®é¢˜å¯ `REQUESTS_CA_BUNDLE` |
| Xet ç›¸å…³æŠ¥é”™ï¼ˆ`Xet Storage`ã€CASï¼‰ | éƒ¨åˆ†é•œåƒä¸æ”¯æŒ Xetã€‚è®¾ `HF_HUB_DISABLE_XET=1` åŽé‡è·‘ï¼ˆä¼šé€€å›žæ™®é€š HTTP ä¸‹è½½ï¼Œæ…¢ä¸€ç‚¹ï¼‰ |
| ä¸‹è½½å¡ä½ / è¶…æ—¶ | è®¾ `HF_HUB_DOWNLOAD_TIMEOUT=60`ï¼›é‡è·‘å³ç»­ä¼ ï¼›æˆ–ç”¨ `--max-workers` è°ƒå°é¿å…è¢«é™æµ |
| ä¸‹å®Œäº†ä½† `verification` æŠ¥ç¼ºæ–‡ä»¶ | repo å®žé™…æ–‡ä»¶åˆ—è¡¨ä¸Ž manifest ä¸ä¸€è‡´ï¼šå¯¹æ¯” repo æ–‡ä»¶é¡µï¼Œæ›´æ–° `deploy/model/model_manifest.json` çš„ `required_files` / `download_include` |
| ä¸‹è½½åŽ vLLM æŠ¥ config é”™ | å…ˆç”¨ç¬¬ 3.7 èŠ‚è„šæœ¬æ£€æŸ¥ JSONï¼›ç¡®è®¤ä¸‹çš„æ˜¯ `safetensors` æƒé‡è€Œä¸æ˜¯ GGUF/ONNXï¼ˆ`--include` å·²æŽ’é™¤ï¼‰ |
| ä¸­æ–‡è·¯å¾„å¯¼è‡´æŽ§åˆ¶å° `UnicodeEncodeError` | è„šæœ¬ä¼šæŠŠ stdout/stderr é‡é…ä¸º UTF-8 + `backslashreplace`ï¼Œä¸ä¼šå†å´©ï¼›åªæ˜¯è·¯å¾„æ˜¾ç¤ºå¯èƒ½å¸¦è½¬ä¹‰ |

---

## 8. ä¸‹è½½åŽè¦å†™å›žçš„è®°å½•ï¼ˆå¯å¤çŽ°æ€§ï¼‰

`deploy/model/model_manifest.json` é‡Œå·²é¢„ç•™ `verification.record_after_download` æ¸…å•ã€‚é¦–æ¬¡
çœŸå®žä¸‹è½½åŽåº”è¡¥å……ï¼š

- `repo_id`ã€`revision`ï¼ˆcommit shaï¼‰ã€variantã€**å®žæµ‹**æ€»å¤§å°ã€æ–‡ä»¶æ•°ï¼›
- `config.json` / tokenizer / `*.safetensors.index.json` / `*.safetensors` çš„ sha256ï¼›
- é¦–æ¬¡æˆåŠŸ serve çš„ GPU åž‹å·ã€é©±åŠ¨ã€CUDAã€vLLM ç‰ˆæœ¬ï¼›
- æŠŠ `size_is_estimate` æ”¹æˆ `false`ï¼ˆæˆ–æ–°å¢ž `measured_size_gb` å­—æ®µï¼‰ï¼Œä¿ç•™ä¼°ç®—å€¼ä½œå‚è€ƒã€‚

## 9. æœ¬æœºå·²å®Œæˆçš„éªŒè¯ï¼ˆæ— å¤–ç½‘ã€æ—  GPUï¼‰

```text
python scripts/download_qwen4.py --dry-run
â†’ æ‰“å°å®Œæ•´è®¡åˆ’ï¼Œexit 0ï¼›ç¡®è®¤æœªåˆ›å»º models/ ç›®å½•ã€æœª import huggingface_hub

python -m unittest discover -s tests -p "test_model_download.py" -v
â†’ Ran 47 tests ... OKï¼ˆ0.16sï¼Œå…¨ç¦»çº¿ï¼Œç”¨å‡ huggingface_hub æ¨¡å—éªŒè¯ä¸‹è½½å‚æ•°/é”™è¯¯åˆ†æ”¯ï¼‰
```

**é™åˆ¶**ï¼šçœŸå®žä¸‹è½½ã€çœŸå®žé•œåƒã€çœŸå®ž vLLM å¯åŠ¨ã€æ˜¾å­˜/è€—æ—¶/ä½“ç§¯éƒ½**æœªå®žæµ‹**ï¼›ä¸Šé¢çš„ä½“ç§¯å’Œ
GPU å»ºè®®æ˜¯ä¼°ç®—ï¼Œç¬¬ä¸€æ¬¡äº‘ä¸Šè·‘é€šåŽæŒ‰ç¬¬ 8 èŠ‚å›žå¡«ã€‚
