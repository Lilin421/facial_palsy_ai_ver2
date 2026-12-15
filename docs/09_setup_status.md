# ä¸‰ä»¶äº‹å‡†å¤‡çŠ¶æ€ï¼šQwen4 ä¸‹è½½ / äº‘ GPU / å¯è§†åŒ–å‰ç«¯

**æ—¥æœŸ**ï¼š2026-12-09  
**ç»“è®º**ï¼šQwen4 **FP8 æƒé‡å·²ç”±ç”¨æˆ·é€šè¿‡ ModelScope ä¸‹è½½åˆ°æœ¬åœ°**ï¼ˆ60.2 GBï¼‰ï¼›å‰ç«¯å¯æ‰“å¼€ï¼›äº‘ GPU éƒ¨ç½²åŒ…å·²å°±ç»ªï¼›ä»**æ²¡æœ‰äº‘è´¦å·/å‡­æ®**ã€‚

---

## 1. Qwen4 ä¸‹è½½åˆ°æœ¬åœ°

### å·²å®Œæˆï¼ˆç”¨æˆ·ä¸‹è½½ï¼‰

- æœ¬åœ°è·¯å¾„ï¼š`<HOME>\.cache\modelscope\models\Qwen--Qwen4-35B-A3B-FP8\snapshots\master`
- ç‰ˆæœ¬ï¼š**Qwen4-35B-A3B-FP8**ï¼ˆFP8 checkpointï¼‰
- ä½“ç§¯ï¼š**60.2 GB**ï¼Œ55 ä¸ªæ–‡ä»¶ï¼Œ33 ä¸ª `*.safetensors` åˆ†ç‰‡
- å…³é”®æ–‡ä»¶ï¼š`config.json`ã€`generation_config.json`ã€`preprocessor_config.json`ã€`tokenizer_config.json`ã€`model.safetensors.index.json`ã€`LICENSE`ï¼ˆApache-2.0ï¼‰
- æž¶æž„ï¼š`Qwen4MoeForConditionalGeneration` / `model_type: qwen4_moe`
- çŠ¶æ€ï¼šæ–‡ä»¶é½å…¨ï¼Œæœ¬åœ°å¯ç›´æŽ¥ä½œä¸º vLLM çš„ `MODEL_DIR`

### éƒ¨ç½²æ—¶æ€Žä¹ˆç”¨

åœ¨äº‘ GPU ä¸Šï¼Œæ¨¡åž‹è·¯å¾„æŒ‡å‘è¿™ä¸ªç›®å½•å³å¯ï¼ˆå¦‚æžœå·²ä¸Šä¼ ï¼‰ï¼š

```bash
export MODEL_DIR=/workspace/models/Qwen4-35B-A3B-FP8
bash deploy/vllm/serve_qwen4.sh --model-dir "$MODEL_DIR"
```

æ³¨æ„ï¼š

- è¿™æ˜¯ **FP8 checkpoint**ï¼Œä¸è¦å†ç”¨ `--fp8` åšåœ¨çº¿é‡åŒ–ï¼›`--fp8` åªç»™ BF16 æƒé‡ç”¨ã€‚
- vLLM å¿…é¡»ç”¨ **`vllm/vllm-openai:qwen4`** é•œåƒï¼ˆæˆ–å®˜æ–¹ recipe çš„ nightlyï¼‰ï¼Œ`latest` å¯èƒ½æ²¡æœ‰ `qwen4_moe`ã€‚
- éœ€è¦ Hopperï¼ˆH100/H200ï¼‰æˆ– Blackwellï¼›A100/Ada ä¸åœ¨ Qwen4 day-0 æ”¯æŒèŒƒå›´ã€‚
- N-gram table çº¦ 20.5GB æ”¾ host memoryï¼Œäº‘å®žä¾‹è‡³å°‘ **64GB RAM**ã€‚

### æœ¬æœºä¸‹è½½å°è¯•ï¼ˆå·²åœæ­¢ï¼‰

æˆ‘è¿™è¾¹ä¹Ÿè¯•è¿‡ç›´æŽ¥ä¸‹ FP8ï¼Œä½†å½“å‰æ²™ç®±åˆ° hf-mirror çš„å¤§æ–‡ä»¶åžååªæœ‰ ~0.15 MB/s ä¸”åˆ†ç‰‡è¶…æ—¶ï¼Œå·²åœæ­¢å¹¶æ¸…ç† 0 å­—èŠ‚ `.incomplete` åŠæˆå“ã€‚ä½ çš„ ModelScope ä¸‹è½½æ˜¯æˆåŠŸçš„ï¼Œç›´æŽ¥ç”¨ä½ çš„ `/cache` å³å¯ã€‚

### å¦‚æžœäº‘ä¸Šè¦é‡æ–°ä¸‹è½½ï¼ˆå¯é€‰ï¼Œé€šå¸¸æ¯”ä¸Šä¼  60GB å¿«ï¼‰

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_qwen4.py --repo Qwen/Qwen4-35B-A3B-FP8 --variant fp8 \
  --local-dir /workspace/models/Qwen4-35B-A3B-FP8

# æˆ– ModelScope
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir /workspace/models/Qwen4-35B-A3B-FP8
```

> å®žæµ‹ repo å¤§å°ï¼šBF16 **113.7 GB**ï¼ˆ33 ä¸ª safetensorsï¼‰ï¼ŒFP8 **60.2 GB**ï¼ˆ33 ä¸ª safetensorsï¼‰ã€‚æœ¬åœ° Windows èƒ½ä¸‹ä½†å¾ˆæ…¢ï¼›å»ºè®®ç›´æŽ¥åœ¨äº‘ GPU ä¸Šä¸‹è½½ã€‚ä¸‹è½½åŽæŒ‰ `docs/06_model_download.md` ç¬¬ 8 èŠ‚å›žå¡« manifest çš„ revision / å®žæµ‹å¤§å° / sha256ã€‚

---

## 2. äº‘ GPU

### å·²å®Œæˆ

- éƒ¨ç½²åŒ…ï¼š[`deploy/vllm/`](deploy/vllm/)
  - `docker-compose.yml`ï¼ˆvLLM OpenAI-compatibleï¼Œæ¨¡åž‹æŒ‚è½½ã€GPU é¢„ç•™ã€healthcheckï¼‰
  - `serve_qwen4.sh`ï¼ˆéž Docker å¯åŠ¨ï¼Œæ”¯æŒ `--fp8`ã€GPU/ç«¯å£/æ¨¡åž‹æ£€æŸ¥ã€æ—¥å¿—ï¼‰
  - `healthcheck.py`ï¼ˆ`/v1/models` + chat completionï¼Œé€€å‡ºç  0/2/3/4ï¼‰
  - `systemd/fp-vllm.service`ã€`.env.example`ã€`nginx.conf.example`
- æ‰‹å†Œï¼š[`docs/07_cloud_gpu.md`](docs/07_cloud_gpu.md)
  - GPU é€‰åž‹çŸ©é˜µã€æŒ‰å°æ—¶è¯¢ä»·æ¨¡æ¿ã€å¼€æœºå™¨â†’è£…é©±åŠ¨â†’ä¸‹è½½æ¨¡åž‹â†’å¯åŠ¨â†’éªŒæ”¶â†’é˜²ç«å¢™
  - å¸¸è§ OOM/ç«¯å£/è·¯å¾„/æƒé™/FP8 é—®é¢˜

### å·²éªŒè¯

```powershell
python deploy/vllm/healthcheck.py --help   # exit 0
```

- `docker-compose.yml` ç”¨ PyYAML è§£æžé€šè¿‡ã€‚
- healthcheck å¯¹æœ¬åœ° stub æœåŠ¡ 11 ä¸ªç”¨ä¾‹å…¨ PASSï¼ˆä¸è”ç½‘ï¼‰ã€‚
- `bash -n` å’Œ `docker compose config` æœ¬æœºæ— æ³•æ‰§è¡Œï¼ˆæ²¡æœ‰ bash/Dockerï¼‰ï¼Œéœ€åœ¨äº‘ä¸»æœºè¡¥è·‘ã€‚

### æ²¡åšä»€ä¹ˆ

- **æ²¡æœ‰å¼€çœŸå®žäº‘ GPU**ï¼šæ²¡æœ‰äº‘åŽ‚å•†è´¦å·ã€API tokenã€SSH keyã€é¢„ç®—/åŒºåŸŸä¿¡æ¯ã€‚
- **æ²¡æœ‰å¯åŠ¨çœŸå®ž vLLM**ï¼šæœ¬æœºæ—  NVIDIA GPUã€‚

### æŽ¨èé…ç½®

| åœºæ™¯ | GPU | è¯´æ˜Ž |
|---|---|---|
| æœ€ç¨³ | 1Ã— H100 80GB | FP8 å˜ä½“ï¼ŒvLLM å•å¡ï¼›host RAM â‰¥64GB |
| å®½è£• | 1Ã— H200 141GB | BF16/FP8 éƒ½æ›´ä»Žå®¹ |
| æœ€å¿« | B200 / GB200 | æ€§èƒ½æœ€å¥½ï¼Œä»·æ ¼æœ€é«˜ |
| ä¸æ”¯æŒ | A100 / L40S | Qwen4 vLLM day-0 åªæ”¯æŒ Hopper/Blackwellï¼›A100 æž¶æž„ä¸åœ¨åˆ—è¡¨ |

å®žé™…æˆæœ¬æŒ‰äº‘åŽ‚å•†å°æ—¶ä»·è¯¢ä»·ï¼›æ‰‹å†Œé‡Œåªç»™å…¬å¼ï¼Œä¸ç¼–ä»·æ ¼ã€‚

### éœ€è¦ä½ æä¾›

1. äº‘åŽ‚å•†ï¼ˆRunPod / Vast.ai / AWS / Azure / GCP / é˜¿é‡Œäº‘ / AutoDLâ€¦ï¼‰
2. åŒºåŸŸã€GPU åž‹å·ã€é¢„ç®—ä¸Šé™
3. æ˜¯å¦å…è®¸æˆ‘é€šè¿‡ API/SSH å¼€æœºå™¨ï¼ˆéœ€è¦å‡­æ®ï¼›ä¸å»ºè®®æŠŠé•¿æœŸ token å‘åœ¨èŠå¤©é‡Œï¼Œæœ€å¥½ç”¨ä¸´æ—¶ token/SSH keyï¼‰
4. æ¨¡åž‹æ”¾å“ªé‡Œï¼šäº‘ä¸Šä¸‹è½½ï¼ˆæŽ¨èï¼‰è¿˜æ˜¯ä»Žæœ¬åœ°ä¸Šä¼ 

---

## 3. å¯è§†åŒ–å‰ç«¯

### å·²å¯æ‰“å¼€

```powershell
python web/serve.py
# http://127.0.0.1:8080/
```

å½“å‰å·²åœ¨ **8080** ç«¯å£è¿è¡Œï¼ˆåŽå° jobï¼‰ã€‚å·²éªŒè¯ï¼š

```text
GET /                    -> 200
GET /data/cases.json     -> 200  cases: normal, abnormal
GET /outputs/.../peak.jpg -> 200
```

### å·²å®žçŽ°

- ä¸‰æ ä¸´åºŠâ€œæ‰‹æœ¯å›¾è°± + å°è´¦â€å¸ƒå±€ï¼šå·¦ exam run sheet / ä¸­è¯æ®èˆžå° / å³ä¸‰é‡è¡¨é€é¡¹ï¼›
- 13 ä¸ª canonical çŠ¶æ€ï¼ˆrest + 12 è¡¨æƒ…ï¼‰ï¼Œæ˜¾ç¤º attemptã€ç¼ºå¤±ã€QCï¼›
- HB / Sunnybrook / Sydney é€é¡¹åˆ†ã€æ€»åˆ†ã€confidenceã€missingï¼›
- Sydney synkinesis å•ç‹¬ 0â€“3ï¼›
- ç‚¹ item â†’ è§£å‰–å®šä½æ¿é«˜äº® + è¯æ®æ—¶é—´æ¸¸æ ‡ + å…³é”®å¸§/ç†ç”±ï¼›
- GT vs AI åˆ—ï¼ˆå½“å‰æ—  GTï¼Œæ˜¾ç¤º `No clinician GT loaded`ï¼Œä¸ä¼ªé€ ï¼‰ï¼›
- æ·±é“¾ `#abnormal/sb.vol_smile`ã€é”®ç›˜æ“ä½œã€æ‰“å°/PDF æ ·å¼ï¼›
- æ—  npm / æ—  CDN / æ— å¤–éƒ¨å­—ä½“ã€‚

### æ•°æ®

`web/data/cases.json` æ˜¯ normal + abnormal ä¸¤ä¸ª mock å¿«ç…§ã€‚æ¢çœŸå®ž caseï¼š

```powershell
python scripts/build_web_cases.py --case patient01=outputs/patient01/case.json
```

### é™åˆ¶

- è¿˜æ²¡æœ‰ `<video>` æ’­æ”¾å™¨ï¼šå½“å‰ç”¨å…³é”®å¸§ + SVG å®šä½æ¿ï¼›ç­‰çœŸå®žè§†é¢‘è·¯å¾„å’Œ pipeline æŽ¥å…¥åŽåŠ ã€‚
- å…¨é¡µæˆªå›¾æœªç”Ÿæˆï¼ˆæ²™ç®±ç¦æ­¢ Edge/Chromium headlessï¼‰ï¼›åªæ”¾äº†ä¸¤å¼ è§£å‰–æ¿å…‰æ …å›¾ã€‚æ¡Œé¢çŽ¯å¢ƒå¯ç”¨ï¼š

```powershell
msedge --headless=new --disable-gpu --screenshot=web/screenshots/page-normal.png --window-size=1440,1100 http://127.0.0.1:8080/
```

---

## 4. çŽ°åœ¨æœ€éœ€è¦ä½ åšçš„ 3 ä¸ªå†³å®š

1. **ç½‘ç»œ**ï¼šç»™æˆ‘ä¸€ä¸ªå¯ç”¨çš„ä»£ç†/é•œåƒï¼Œæˆ–è€…ä½ åœ¨æœ‰ç½‘æœºå™¨ä¸Šè·‘ `scripts/download_qwen4.py`ã€‚
2. **äº‘**ï¼šå‘Šè¯‰æˆ‘åŽ‚å•† + GPU + é¢„ç®—ï¼Œæˆ–ç»™æˆ‘ä¸´æ—¶ API/SSH å‡­æ®ï¼›å¦åˆ™åªèƒ½åœåœ¨â€œéƒ¨ç½²åŒ…å°±ç»ªâ€ã€‚
3. **çœŸå®žè§†é¢‘**ï¼šç»™ 2 æ¡è§†é¢‘è·¯å¾„ + é€é¡¹ GT + å…ˆä¼˜åŒ–å“ªä¸ªåŠ¨ä½œï¼›å‰ç«¯/pipeline æ‰èƒ½ä»Ž mock åˆ‡åˆ°çœŸå®žã€‚

> ä¸‰ä»¶äº‹é‡Œï¼Œ**å‰ç«¯å·²ç»èƒ½çœ‹åˆ°ä¸œè¥¿**ï¼›ä¸‹è½½å¡åœ¨â€œæœ¬æœºå¸¦å®½ä¸å¤Ÿâ€ï¼Œäº‘ GPU å¡åœ¨â€œæ²¡æœ‰è´¦å·/å‡­æ®â€ã€‚
