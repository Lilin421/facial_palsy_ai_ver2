# äº‘ GPU éƒ¨ç½²æ‰‹å†Œï¼šè‡ªæ‰˜ç®¡ Qwen4-35B-A3Bï¼ˆprovider-agnosticï¼‰

**æ–‡æ¡£çŠ¶æ€**ï¼šP0 éƒ¨ç½²å‡†å¤‡ç¨¿ã€‚**æœ¬æ–‡ä¸ç»‘å®šä»»ä½•äº‘åŽ‚å•†ï¼Œä¸åŒ…å«è´¦å·/å¯†é’¥/çœŸå®žä»·æ ¼**ã€‚
å½“å‰çŽ¯å¢ƒ**æ²¡æœ‰äº‘è´¦å·ã€æ²¡æœ‰ GPU**ï¼Œå› æ­¤æœ¬æ–‡æ‰€æœ‰æ­¥éª¤éƒ½**æœªåœ¨çœŸå®žæœºå™¨ä¸Šæ‰§è¡Œè¿‡**ï¼›
å®ƒæ˜¯ä¸€ä»½ã€Œæ‹¿åˆ° GPU åŽç…§ç€è·‘ã€çš„æ“ä½œæ‰‹å†Œ + å¯ç›´æŽ¥ä½¿ç”¨çš„éƒ¨ç½²åŒ…
ï¼ˆ[`deploy/vllm/`](../deploy/vllm/)ï¼‰ã€‚

å…³è”æ–‡æ¡£ï¼š

- éœ€æ±‚ä¸Žé‡è¡¨ï¼š [`03_requirements_v0.3.md`](03_requirements_v0.3.md)
- ä»»åŠ¡æ‹†è§£ï¼š [`04_task_breakdown.md`](04_task_breakdown.md)
- æ¨¡åž‹ä¸‹è½½ä¸Žæ¸…å•ï¼š [`06_model_download.md`](06_model_download.md)ï¼ˆT8ï¼‰
- éƒ¨ç½²åŒ…è¯´æ˜Žï¼š [`deploy/vllm/README.md`](../deploy/vllm/README.md)

---

## 0. ç»“è®ºä¸ŽèŒƒå›´

| é¡¹ | ç»“è®º |
|---|---|
| ç›®æ ‡ | ç”¨ vLLM èµ·ä¸€ä¸ª OpenAI-compatible ç«¯ç‚¹ï¼Œserved model å `Qwen/Qwen4-35B-A3B`ï¼Œä¾› `python -m fp.cli run --vlm openai_compat` è°ƒç”¨ |
| æŽ¨èæœºå™¨ | **H100 80GBï¼ˆFP8ï¼‰** å•å¡ï¼›H200 141GB æœ€å®½æ¾ã€‚**A100/Ada ä¸åœ¨ Qwen4 vLLM day-0 æ”¯æŒèŒƒå›´**ï¼›L40S 48GB æ˜¾å­˜ä¹Ÿä¸å¤Ÿ |
| æŽ¨èè·¯å¾„ | Docker Composeï¼ˆ`deploy/vllm/docker-compose.yml`ï¼‰ï¼›è£¸æœºç”¨ `serve_qwen4.sh`ï¼›å¸¸é©»ç”¨ `systemd/fp-vllm.service` |
| ç«¯å£ | åªå¼€ **8000**ï¼ˆä¸”æœ€å¥½åªå¬ `127.0.0.1`ï¼‰+ SSHï¼›**ä¸è¦æŠŠ 8000 è£¸æš´éœ²å…¬ç½‘** |
| æˆæœ¬ | æœ¬æ–‡**ä¸ç»™å…·ä½“ä»·æ ¼**ï¼Œåªç»™è¯¢ä»·æ¨¡æ¿ä¸Žè®¡ç®—å…¬å¼ï¼›å¿…é¡»æŒ‰äº‘åŽ‚å•†å®žæ—¶æŒ‰éœ€ä»·å¡«å†™ |
| æ˜Žç¡®ä¸åš | ä¸ç”³è¯·äº‘èµ„æºã€ä¸å®žé™…è¿žæŽ¥äº‘ã€ä¸ä¸‹è½½æƒé‡ã€ä¸å†™å¯†é’¥ã€ä¸å®£ç§°å·²å®žæµ‹ |

> éªŒæ”¶å£å¾„ï¼šæœ¬æ–‡ + éƒ¨ç½²åŒ…è®©å¦ä¸€ä¸ªæœ‰ GPU çš„äººå¯ä»¥**æŒ‰æ­¥éª¤ç‹¬ç«‹è·‘é€š**ï¼›
> å½“å‰çŽ¯å¢ƒåªèƒ½éªŒè¯ã€Œé…ç½®ç»“æž„ / è„šæœ¬é™æ€æ£€æŸ¥ / healthcheck è¡Œä¸ºï¼ˆstubï¼‰ã€ï¼Œä¸èƒ½éªŒè¯çœŸå®žæŽ¨ç†ã€‚

---

## 1. éƒ¨ç½²åŒ…ä¸€è§ˆ

| æ–‡ä»¶ | ä½œç”¨ | å…³é”®ç‚¹ |
|---|---|---|
| `deploy/vllm/docker-compose.yml` | Docker å¯åŠ¨ï¼ˆæŽ¨èï¼‰ | **`vllm/vllm-openai:qwen4`**ï¼ˆQwen4 day-0 é•œåƒï¼Œä¸è¦ç”¨ latestï¼‰ã€æ¨¡åž‹åªè¯»æŒ‚è½½ã€GPU é¢„ç•™ã€`--ipc=host`ã€å¥åº·æ£€æŸ¥ |
| `deploy/vllm/serve_qwen4.sh` | è£¸æœºå¯åŠ¨ | `set -euo pipefail`ï¼›æ£€æŸ¥ `nvidia-smi`/æ¨¡åž‹ç›®å½•/ç«¯å£/vLLMï¼›æ”¯æŒ FP8ï¼›æ—¥å¿— `logs/vllm.log`ï¼›æ‰“å° base_url |
| `deploy/vllm/healthcheck.py` | å¥åº·æ£€æŸ¥ | `/v1/models` + ä¸€æ¬¡ chat completionï¼›é€€å‡ºç åŒºåˆ†è¿žæŽ¥/æ¨¡åž‹/æŽ¨ç†å¤±è´¥ |
| `deploy/vllm/systemd/fp-vllm.service` | ç”Ÿäº§å¸¸é©» | `EnvironmentFile` æ³¨å…¥é…ç½®ï¼›ä¸å†™æ­»å¯†é’¥ |
| `deploy/vllm/.env.example` | é…ç½®æ¨¡æ¿ | `MODEL_DIR / PORT / VLLM_API_KEY / HF_TOKEN` å ä½ |
| `deploy/vllm/nginx.conf.example` | åå‘ä»£ç† | TLS + IP ç™½åå• + é™æµï¼›é¿å…è£¸æš´éœ² 8000 |
| `deploy/vllm/README.md` | æœ€çŸ­è·¯å¾„ | å¤åˆ¶å³ç”¨ |

ç»Ÿä¸€çº¦å®šï¼ˆä¸Ž `src/fp/core/config.py` é»˜è®¤å€¼ä¸€è‡´ï¼‰ï¼š

- æƒé‡ç›®å½•ï¼š`models/Qwen4-35B-A3B-FP8`ï¼ˆå®¹å™¨å†… `/models/Qwen4-35B-A3B`ï¼‰
- served modelï¼š`Qwen/Qwen4-35B-A3B`
- OpenAI base URLï¼š`http://<host>:8000/v1`
- æœ€å¤§ä¸Šä¸‹æ–‡ï¼š`--max-model-len 32768`ï¼ˆQwen4 æ”¯æŒæ›´é•¿ä¸Šä¸‹æ–‡ï¼Œä½†**æ›´é•¿ = æ›´å¤š KV æ˜¾å­˜**ï¼ŒæŒ‰æœºå™¨é™/å‡ï¼‰
- é•œåƒï¼š`vllm/vllm-openai:qwen4`ï¼›å¿…é¡» `VLLM_USE_RUST_FRONTEND=1`
- Host RAMï¼šè‡³å°‘ **64GB**ï¼ˆN-gram table çº¦ 20.5GB æ”¾ host memoryï¼›48GB æ˜¯ç¡¬ä¸‹é™ï¼‰

---

## 2. GPU é€‰åž‹çŸ©é˜µ

> **é‡è¦**ï¼šQwen4-35B-A3B çš„ vLLM day-0 æ”¯æŒæ˜¯ **Hopperï¼ˆH100/H200ï¼‰å’Œ Blackwellï¼ˆB200/GB200ï¼‰**ï¼›**A100ï¼ˆAmpere, 8.0ï¼‰ä¸åœ¨æ”¯æŒèŒƒå›´**ï¼Œä¸è¦æŒ‰ A100 æ–¹æ¡ˆå‡†å¤‡ã€‚
>
> æƒé‡ï¼šFP8 checkpoint çº¦ **39.7GB æ¨¡åž‹ + 20.5GB N-gram table**ï¼›N-gram table æ”¾ **host memory**ï¼Œæ‰€ä»¥å®žä¾‹ RAM æ¯”çº¯ GPU æ˜¾å­˜æ›´å…³é”®ã€‚BF16 çº¦ 72.7GB + 41GB tableï¼Œå•å¡ H100 ä¸å¤Ÿã€‚

| GPU | æ˜¾å­˜ | æŽ¨èç²¾åº¦ | 32K å•å¡ | host RAM | è¯„ä»· |
|---|---|---|---|---|---|
| **H100 80GB** | 80GB | **FP8** | âœ… èˆ’é€‚ | **â‰¥64GB** | **é¦–é€‰**ï¼›å®˜æ–¹ recipe çš„é»˜è®¤ç›®æ ‡ |
| **H200 141GB** | 141GB | FP8 / BF16 | âœ… å¾ˆå®½è£• | â‰¥96GB | æ›´å®½æ¾ï¼Œå•ä»·æ›´é«˜ |
| **B200 / GB200** | 180GB+ | FP8 / NVFP4 | âœ… æœ€å¿« | â‰¥96GB | æ€§èƒ½æœ€å¥½ï¼Œæœ€è´µ |
| A100 80GB | 80GB | â€” | âŒ | â€” | **vLLM ä¸æ”¯æŒ Qwen4**ï¼›ä¸è¦é€‰ |
| L40S 48GB | 48GB | â€” | âŒ | â€” | æƒé‡ 39.7GB + KVï¼Œ48GB ä¸å¤Ÿ |
| 4090 24GB | 24GB | â€” | âŒ | â€” | ä¸å¯è¡Œ |
| å¤šå¡ H100 | â€” | FP8 | âœ… | â‰¥96GB | åªæœ‰éœ€è¦æ›´é«˜åžå/æ›´é•¿ä¸Šä¸‹æ–‡æ‰ä¸Š TP |

**é€‰æ‹©å»ºè®®**

1. åªåš 2 æ¡è§†é¢‘ smoke testï¼š**1Ã— H100 80GB + FP8**ï¼ŒæŒ‰å°æ—¶ç§Ÿï¼Œè·‘å®Œå°±å…³ã€‚
2. è¦é•¿æ—¶é—´/å¤šç”¨æˆ·ï¼šH200 æˆ– 2Ã—H100ï¼Œä½†å…ˆç¡®è®¤ host RAM å’Œé¢„ç®—ã€‚
3. ä¸è¦ä¸ºäº†ä¾¿å®œé€‰ A100ï¼šæž¶æž„ä¸åœ¨ day-0 æ”¯æŒåˆ—è¡¨ï¼Œçœä¸‹çš„é’±ä¼šå˜æˆè°ƒè¯•æ—¶é—´ã€‚
4. ä¸è¦ç”¨ `vllm/vllm-openai:latest`ï¼šå¿…é¡» `:qwen4` é•œåƒï¼ˆæˆ–å®˜æ–¹ recipe æŒ‡å®šçš„ nightlyï¼‰ã€‚

## 3. æˆæœ¬ä¼°ç®—ï¼ˆè¯¢ä»·æ¨¡æ¿ï¼Œä¸ç¼–ä»·æ ¼ï¼‰

**æœ¬æ–‡ä¸å†™ä»»ä½•å…·ä½“ä»·æ ¼ã€‚** äº‘ GPU æŒ‰éœ€ä»·éšæ—¶é—´/åœ°åŒº/åˆçº¦/ä¿ƒé”€å˜åŒ–å¾ˆå¤§ï¼Œ
å†™æ­»ä»·æ ¼ä¼šè¯¯å¯¼é¢„ç®—ã€‚è¯·æŒ‰ä¸‹è¡¨çŽ°åœºè¯¢ä»·åŽå¡«å†™ã€‚

### 3.1 è¯¢ä»·å£å¾„

å¯¹å€™é€‰äº‘åŽ‚å•†/å®žä¾‹ï¼Œè®°å½•ï¼š

| éœ€è¦é—®æ¸…çš„é—®é¢˜ | ä¸ºä»€ä¹ˆ |
|---|---|
| GPU åž‹å·ã€æ˜¾å­˜ã€å•å¡è¿˜æ˜¯å¤šå¡ã€æ˜¯å¦ NVLink | å†³å®šèƒ½å¦è·‘ã€TP æ•ˆçŽ‡ |
| **æŒ‰éœ€æ¯å°æ—¶ä»·**ï¼ˆå«ç¨Žï¼Ÿå«æœ¬åœ°ç›˜ï¼Ÿï¼‰ | ç®—æˆæœ¬çš„ä¸»å˜é‡ |
| æŠ¢å å¼/Spot æ¯å°æ—¶ä»· + è¢«å›žæ”¶ç­–ç•¥ | ä¾¿å®œä½†ä¼šè¢«ä¸­æ–­ï¼Œåªé€‚åˆå¯é‡è¯•ä»»åŠ¡ |
| è®¡è´¹ç²’åº¦ï¼ˆæŒ‰ç§’/åˆ†é’Ÿ/å°æ—¶ï¼‰ã€å…³æœºæ˜¯å¦ä»æ”¶ GPU è´¹ | å†³å®šã€Œè·‘å®Œå°±å…³ã€èƒ½çœå¤šå°‘ |
| ç³»ç»Ÿç›˜/æ•°æ®ç›˜æ¯æœˆä»·ï¼ˆGB/æœˆï¼‰ | æƒé‡ 20â€“70GB + ç¼“å­˜éœ€è¦æŒä¹…ç›˜ |
| å…¬ç½‘å‡ºå£æµé‡ä»· | ä¼ è§†é¢‘/ç»“æžœï¼›å†…ç½‘/ä¸“çº¿æ˜¯å¦æ›´ä¾¿å®œ |
| é•œåƒæ˜¯å¦é¢„è£… NVIDIA é©±åŠ¨ + Docker | çœå®‰è£…æ—¶é—´ |
| æ˜¯å¦éœ€è¦é¢å¤–ä¹° Windows/è®¸å¯è¯ | ä¸€èˆ¬ Linux å³å¯ |

### 3.2 æˆæœ¬æ¨¡æ¿ï¼ˆæŠŠã€Œè¯¢ä»·å•ä»·ã€å¡«è¿›åŽ»å³å¯ç®—ï¼‰

```text
å•å¡æ¯å°æ—¶ä»·         P_gpu   = ______  å…ƒ/å°æ—¶ï¼ˆè¯¢ä»·åŽå¡«ï¼‰
ä¸€æ¬¡æ€§å‡†å¤‡å°æ—¶æ•°     T_setup = 0.5 â€“ 2 å°æ—¶ï¼ˆè£…é©±åŠ¨/å·¥å…· + ä¸‹è½½æƒé‡ï¼Œä¸‹è½½æ—¶é—´å–å†³äºŽå¸¦å®½ï¼‰
æƒé‡ä¸‹è½½æµé‡/å­˜å‚¨     D_model = 20 â€“ 70 GBï¼ˆå–å†³äºŽ BF16/FP8/4-bit å˜ä½“ï¼‰
å†’çƒŸæµ‹è¯•æœºæ—¶         T_smoke = 1 â€“ 2 å°æ—¶ï¼ˆ2 æ¡è§†é¢‘ + äººå·¥æ£€æŸ¥ï¼‰
æ—¥å¸¸æ‰¹å¤„ç†æœºæ—¶       T_batch = è§†é¢‘æ¡æ•° Ã— å•æ¡ GPU åˆ†é’Ÿ / 60
é—²ç½®ç­–ç•¥             ç”¨å®Œå³åœæœºï¼›é•¿æœŸè·‘æ‰åŒ…æœˆ/é¢„ç•™
```

| æˆæœ¬é¡¹ | è®¡ç®—å¼ | å ä½ |
|---|---|---|
| GPU æœºæ—¶ï¼ˆå†’çƒŸï¼‰ | `P_gpu Ã— (T_setup + T_smoke)` | è¯¢ä»·åŽå¡« |
| GPU æœºæ—¶ï¼ˆæ‰¹é‡/æœˆï¼‰ | `P_gpu Ã— T_batch`ï¼ˆå¯ç”¨ Spot é™æœ¬ï¼Œä½†è¦èƒ½é‡è¯•ï¼‰ | è¯¢ä»·åŽå¡« |
| æŒä¹…å­˜å‚¨ | `å•ä»·_GBæœˆ Ã— D_model Ã— æœˆæ•°` | è¯¢ä»·åŽå¡« |
| å…¬ç½‘æµé‡ | `å•ä»·_GB Ã— å‡ºç½‘ GB` | è¯¢ä»·åŽå¡« |
| åˆè®¡ | ä¸Šå››é¡¹ç›¸åŠ  + é¢„ç•™ 20% buffer | â€” |

> **çœé’±çš„ä¸‰ä¸ªæ æ†**ï¼šâ‘  ç”¨å®Œç«‹åˆ»åœæœº/é”€æ¯ï¼ˆæŒ‰å°æ—¶è®¡è´¹çš„æœºå™¨å…³æœºé€šå¸¸ä¸å†æ”¶ GPU è´¹ï¼Œ
> ä½†è¦ç¡®è®¤æ•°æ®ç›˜æ˜¯å¦ä»åœ¨è®¡è´¹ï¼‰ï¼›â‘¡ Spot/æŠ¢å å¼è·‘å¯é‡è¯•çš„æ‰¹å¤„ç†ï¼›â‘¢ æƒé‡æ”¾æŒä¹…ç›˜ï¼Œ
> é¿å…æ¯æ¬¡é‡ä¸‹ã€‚

### 3.3 éƒ¨ç½²å‰å¿…é¡»ç¡®è®¤çš„é¢„ç®—é—®é¢˜

- å•æ¡è§†é¢‘ç«¯åˆ°ç«¯é¢„ç®—ä¸Šé™æ˜¯å¤šå°‘ï¼Ÿâ†’ å†³å®šç”¨å“ªæ¡£ GPUã€‚
- æ˜¯ã€Œä¸€æ¬¡æ€§ç ”å‘éªŒè¯ã€è¿˜æ˜¯ã€Œé•¿æœŸåœ¨çº¿æœåŠ¡ã€ï¼Ÿâ†’ å†³å®šæŒ‰éœ€ vs åŒ…æœˆ/é¢„ç•™ã€‚
- çœŸå®žä¸´åºŠæ•°æ®æ˜¯å¦å…è®¸ä¸Šäº‘ï¼Ÿâ†’ åˆè§„æœªè¿‡ä¹‹å‰åªè·‘æµ‹è¯•è§†é¢‘ï¼ˆè§éœ€æ±‚ D8ï¼‰ã€‚

---

## 4. å¼€æœºå™¨ï¼ˆprovider-agnostic æ¸…å•ï¼‰

> ä»¥ä¸‹åœ¨ä»»æ„äº‘æŽ§åˆ¶å°/è£¸é‡‘å±žéƒ½é€‚ç”¨ï¼›ä¸åŒåŽ‚å•†èœå•åä¸åŒã€‚

### 4.1 è§„æ ¼

- **GPU**ï¼šæŒ‰ç¬¬ 2 èŠ‚é€‰ï¼›ç¡®è®¤æ˜¯**ç‹¬å æ•´å¡**ï¼ˆä¸æ˜¯ MIG åˆ‡ç‰‡/å…±äº« GPUï¼‰ã€‚
- **CPU/å†…å­˜**ï¼šè‡³å°‘ 8 vCPU / 32GB å†…å­˜ï¼ˆæƒé‡åŠ è½½ã€Dockerã€è§†é¢‘å¤„ç†éƒ½éœ€è¦ï¼‰ï¼›æŽ¨è 16 vCPU / 64GBã€‚
- **ç³»ç»Ÿç›˜**ï¼šâ‰¥ 50GBï¼›**æ•°æ®ç›˜**ï¼šâ‰¥ 100â€“200GBï¼ˆæƒé‡ 20â€“70GB + Docker é•œåƒ + HF ç¼“å­˜ + è¾“å‡ºï¼‰ã€‚
- **ç³»ç»Ÿ**ï¼šUbuntu 22.04 / 24.04 LTSï¼ˆx86_64ï¼‰ã€‚ä¸è¦é€‰ Windows é•œåƒã€‚
- **ç½‘ç»œ**ï¼šå‡ºç½‘å¯ç”¨ï¼ˆæ‹‰é•œåƒã€ä¸‹è½½æƒé‡ï¼‰ï¼›å…¥ç½‘åªæ”¾ SSHï¼Œ8000 åŽç»­æŒ‰éœ€æ”¾å¼€æˆ–èµ°éš§é“ã€‚
- **è®¡è´¹**ï¼šä¼˜å…ˆæŒ‰ç§’/æŒ‰å°æ—¶ã€æ”¯æŒéšæ—¶åœæœºçš„å®žä¾‹ã€‚

### 4.2 å®‰å…¨ç»„ / é˜²ç«å¢™ï¼ˆç¬¬ä¸€é“é˜²çº¿ï¼‰

| ç«¯å£ | æ¥æº | ç”¨é€” |
|---|---|---|
| 22 (SSH) | **åªå…è®¸ä½ çš„å›ºå®š IP** | ç®¡ç† |
| 8000 | **é»˜è®¤ä¸å¼€æ”¾**ï¼›éœ€è¦æ—¶åªå…è®¸ä¸šåŠ¡æ–¹ IP/å†…ç½‘ | vLLM APIï¼ˆæŽ¨èèµ° SSH éš§é“æˆ–åä»£ï¼Œè§ç¬¬ 8 èŠ‚ï¼‰ |
| å…¶ä»– | å…¨éƒ¨æ‹’ç» | â€” |

### 4.3 é¦–æ¬¡ç™»å½•åŽæ£€æŸ¥

```bash
# GPU ä¸Žé©±åŠ¨
nvidia-smi
# æœŸæœ›çœ‹åˆ° GPU åž‹å·ã€æ˜¾å­˜ã€Driver Version â‰¥ 535ï¼ˆæŽ¨è 550+ï¼‰ã€CUDA Version 12.x

# ç³»ç»Ÿä¸Žç£ç›˜
lsb_release -a
df -h
free -h

# æ˜¯å¦å·²æœ‰ Docker / Python
docker --version || echo "docker æœªå®‰è£…"
python3 --version
```

**å¦‚æžœ `nvidia-smi` æŠ¥é”™**ï¼šè§ç¬¬ 9 èŠ‚æ•…éšœæŽ’æŸ¥ï¼›ä¸è¦ç»§ç»­è£… vLLMã€‚

---

## 5. å®‰è£… Docker + NVIDIA Container Toolkit

> ç”¨ Docker æ—¶**ä¸éœ€è¦**åœ¨å®¿ä¸»æœº `pip install vllm`ï¼›vLLM åœ¨é•œåƒé‡Œã€‚

```bash
# ---- Dockerï¼ˆå®˜æ–¹è„šæœ¬ï¼Œæœ€çœäº‹ï¼›ä¼ä¸šçŽ¯å¢ƒå¯ç”¨ apt æºï¼‰----
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"     # é‡æ–°ç™»å½•ç”Ÿæ•ˆ

# ---- NVIDIA Container Toolkit ----
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# ---- éªŒè¯ Docker èƒ½æ‹¿åˆ° GPU ----
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

> å¦‚æžœäº‘åŽ‚å•†æä¾›ã€ŒGPU ä¼˜åŒ–é•œåƒ / é¢„è£…é©±åŠ¨+Dockerã€ï¼Œä¼˜å…ˆç”¨å®˜æ–¹é•œåƒï¼Œå¯è·³è¿‡æœ¬èŠ‚ã€‚

---

## 6. å‡†å¤‡æ¨¡åž‹æƒé‡

æŒ‰ [`06_model_download.md`](06_model_download.md) ä¸‹è½½åˆ°**å®¿ä¸»æœº**çš„æŒä¹…ç›˜ï¼Œä¾‹å¦‚ï¼š

```text
/data/models/Qwen4-35B-A3B/
  config.json
  tokenizer_config.json / tokenizer.json
  *.safetensorsï¼ˆåˆ†ç‰‡ï¼‰
  generation_config.json
```

æ£€æŸ¥å®Œæ•´æ€§ï¼ˆä¸‹è½½ä¸å®Œæ•´æ˜¯æœ€å¸¸è§çš„å¯åŠ¨å¤±è´¥åŽŸå› ï¼‰ï¼š

```bash
ls -lh /data/models/Qwen4-35B-A3B | head
test -f /data/models/Qwen4-35B-A3B/config.json && echo "config.json OK"
du -sh /data/models/Qwen4-35B-A3B      # BF16 ~70G / FP8 ~35G / 4-bit ~20-25G
```

> **ä¸è¦**æŠŠæƒé‡æäº¤è¿› gitã€‚`deploy/vllm/.env` çš„ `MODEL_DIR` æŒ‡å‘å®¿ä¸»æœºè·¯å¾„ï¼›
> Docker åªè¯»æŒ‚è½½è¿›å®¹å™¨ã€‚
> å¦‚æžœæƒ³ç”¨ `Qwen/Qwen4-35B-A3B-FP8` ä¹‹ç±»å˜ä½“ï¼ŒæŒ‰ `06_model_download.md` çš„
> `--repo`/`--revision` æ‹‰å–å¯¹åº”ç›®å½•ï¼Œå†æŠŠ `MODEL_DIR` æŒ‡è¿‡åŽ»ã€‚

---

## 7. å¯åŠ¨æœåŠ¡

### 7.1 è·¯å¾„ Aï¼šDocker Composeï¼ˆæŽ¨èï¼‰

```bash
cd deploy/vllm
cp .env.example .env
# ç¼–è¾‘ .envï¼šè‡³å°‘è®¾ç½® MODEL_DIRï¼ˆç»å¯¹è·¯å¾„æœ€ç¨³ï¼‰ã€PORTã€æŒ‰éœ€ VLLM_API_KEY

# è¯­æ³•æ£€æŸ¥ï¼ˆæœ‰ Docker æ—¶ï¼‰
docker compose config

# å¯åŠ¨ï¼ˆé¦–æ¬¡ä¼šæ‹‰é•œåƒï¼ŒåŠ è½½æ¨¡åž‹é€šå¸¸ 5â€“20 åˆ†é’Ÿï¼‰
docker compose up -d
docker compose logs -f vllm
# çœ‹åˆ° "Uvicorn running on http://0.0.0.0:8000" / "Application startup complete" å³å¯

# æŸ¥çœ‹å¥åº·çŠ¶æ€
docker compose ps          # STATUS åº”ä¸º healthyï¼ˆstart_period å†…å…ˆ startingï¼‰
```

å…³é”®å‚æ•°ï¼ˆå·²å†™è¿› composeï¼Œå¯ç”¨çŽ¯å¢ƒå˜é‡è¦†ç›–ï¼‰ï¼š

```text
--model /models/Qwen4-35B-A3B
--served-model-name Qwen/Qwen4-35B-A3B
--host 0.0.0.0 --port 8000
--gpu-memory-utilization 0.9      # OOM æ—¶å…ˆé™åˆ° 0.85/0.8
--max-model-len 32768
--tensor-parallel-size 1           # ä¸€èˆ¬å•å¡ï¼›å¤š H100 æ‰è®¾ 2+
--trust-remote-code
--kv-cache-dtype nvfp4
--attention-config.indexer_kv_dtype fp8
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
--engram-config '{"cpu_offload": true}'
--api-key ${VLLM_API_KEY}          # ç•™ç©º = ä¸é‰´æƒ
```

å¤šå¡ç¤ºä¾‹ï¼š

```bash
TP_SIZE=2 GPU_COUNT=2 GPU_MEM_UTIL=0.92 docker compose up -d
```

### 7.2 è·¯å¾„ Bï¼šè£¸æœºè„šæœ¬ï¼ˆä¸è£… Dockerï¼‰

```bash
# å»ºè™šæ‹ŸçŽ¯å¢ƒå¹¶è£… vLLMï¼ˆç‰ˆæœ¬è¦æ”¯æŒå¯¹åº”æ¨¡åž‹ç»“æž„ï¼›å»ºè®®å›ºå®šç‰ˆæœ¬ï¼‰
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install "vllm==<æŒ‰å®žæµ‹å›ºå®šçš„ç‰ˆæœ¬>"

cd deploy/vllm
# åªåšçŽ¯å¢ƒæ£€æŸ¥ï¼Œä¸å¯åŠ¨
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh --dry-run

# å¯åŠ¨ï¼ˆå‰å°ï¼›æ—¥å¿—åŒæ—¶å†™ logs/vllm.logï¼‰
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh
```

è„šæœ¬ä¼šæ£€æŸ¥ï¼š`nvidia-smi` å¯ç”¨ â†’ GPU æ•° â‰¥ TP_SIZE â†’ **ç®—åŠ› â‰¥9.0ï¼ˆHopper/Blackwellï¼‰**
â†’ host RAM â‰¥48GB â†’ æ¨¡åž‹ç›®å½•/`config.json`/æƒé‡æ–‡ä»¶ â†’ `python3 -c "import vllm"` â†’ ç«¯å£æœªè¢«å ç”¨ã€‚
å¸¸ç”¨å‚æ•°ï¼š

```bash
./serve_qwen4.sh --help
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh --dry-run
# å·²ç»æ˜¯ FP8 checkpointï¼šä¸è¦åŠ  --fp8ï¼ˆé‚£æ˜¯ç»™ BF16 æƒé‡åšåœ¨çº¿é‡åŒ–ï¼‰
TP_SIZE=2 GPU_MEM_UTIL=0.92 ./serve_qwen4.sh
```

### 7.3 è·¯å¾„ Cï¼šsystemd å¸¸é©»

```bash
sudo mkdir -p /etc/fp-vllm
sudo cp deploy/vllm/.env.example /etc/fp-vllm/fp-vllm.env
sudo chmod 600 /etc/fp-vllm/fp-vllm.env
sudo nano /etc/fp-vllm/fp-vllm.env     # MODEL_DIR / VLLM_API_KEY ç­‰

# æŒ‰å®žé™…æ”¹ unit é‡Œçš„ä»“åº“è·¯å¾„å’Œè¿è¡Œç”¨æˆ·ï¼ˆé»˜è®¤ /opt/facial_palsy, ç”¨æˆ· fpaiï¼‰
sudo cp deploy/vllm/systemd/fp-vllm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fp-vllm
sudo systemctl status fp-vllm
sudo journalctl -u fp-vllm -f
```

---

## 8. éªŒè¯ï¼šå¥åº·æ£€æŸ¥ / curl / æŽ¥ pipeline

### 8.1 å†…ç½® healthcheck.py

```bash
cd deploy/vllm

# æœ¬æœºæ£€æŸ¥ï¼ˆé»˜è®¤ http://127.0.0.1:8000/v1ï¼Œæ¨¡åž‹å Qwen/Qwen4-35B-A3Bï¼‰
python3 healthcheck.py

# æœºå™¨ç‰ˆè¾“å‡ºã€åªçœ‹æ¨¡åž‹åˆ—è¡¨ã€é•¿è¶…æ—¶ï¼ˆå†·å¯åŠ¨ï¼‰
python3 healthcheck.py --json
python3 healthcheck.py --skip-chat
python3 healthcheck.py --timeout 120

# æœåŠ¡å¯ç”¨äº† API key æ—¶ï¼Œç”¨çŽ¯å¢ƒå˜é‡ä¼ ï¼Œåˆ«å†™åœ¨å‘½ä»¤è¡ŒåŽ†å²é‡Œ
VLLM_API_KEY=*** python3 healthcheck.py
```

é€€å‡ºç ï¼š

| ç  | å«ä¹‰ | å…ˆæŸ¥ä»€ä¹ˆ |
|---|---|---|
| 0 | é€šè¿‡ | â€” |
| 2 | è¿žæŽ¥å¤±è´¥/è¶…æ—¶ | æœåŠ¡æ˜¯å¦å¯åŠ¨ã€ç«¯å£ã€é˜²ç«å¢™ã€base_url æ˜¯å¦å¸¦ `/v1` |
| 3 | `/v1/models` å¼‚å¸¸ | æ¨¡åž‹åæ˜¯å¦åŒ¹é… `--served-model-name`ã€æ˜¯å¦è¿˜åœ¨åŠ è½½ |
| 4 | chat completion å¼‚å¸¸ | æ˜¾å­˜/OOMã€æ¨¡åž‹ç»“æž„ã€API key |

### 8.2 æ‰‹å·¥ curl

```bash
BASE=http://127.0.0.1:8000

# å­˜æ´»
curl -fsS "$BASE/health"

# æ¨¡åž‹åˆ—è¡¨
curl -fsS "$BASE/v1/models" | python3 -m json.tool

# æœ€å° chat completion
curl -fsS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Reply with one word: ok"}],
    "max_tokens": 8,
    "temperature": 0
  }' | python3 -m json.tool
```

### 8.3 æŽ¥å›žæœ¬ä»“åº“ pipeline

```bash
cd <repo æ ¹ç›®å½•>
PYTHONPATH=src python -m fp.cli run \
  --video <video.mp4> \
  --out outputs/real \
  --vlm openai_compat \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen4-35B-A3B
```

> **å·²çŸ¥æŽ¥å£ç¼ºå£ï¼ˆP0ï¼‰**ï¼šå½“å‰ `fp.cli` / `AppConfig` æ²¡æœ‰æš´éœ² API key å‚æ•°ï¼Œ
> å®¢æˆ·ç«¯é»˜è®¤å‘é€ `Authorization: Bearer EMPTY`ï¼ˆ`src/fp/vlm/client.py`ï¼‰ã€‚
> æ‰€ä»¥ï¼š
>
> - çŽ°åœ¨**ä¸è¦**åœ¨æœåŠ¡ç«¯å¯ç”¨ `--api-key`ï¼ˆå¦åˆ™å®¢æˆ·ç«¯ 401ï¼‰ï¼Œç”¨ç½‘ç»œå±‚é™åˆ¶è®¿é—®ï¼›
> - è¦å¯ç”¨ tokenï¼Œéœ€è¦ T5/T7 èŒƒå›´ç»™ CLI åŠ  `--api-key`ï¼ˆæˆ–è®©éƒ¨ç½²ç”¨ `VLLM_API_KEY=EMPTY`
>   ä¸´æ—¶å¯¹é½â€”â€”ä½†è¿™æ˜¯å…¬å¼€å€¼ï¼Œç­‰äºŽæ²¡æœ‰å®‰å…¨ï¼Œ**ä¸æŽ¨è**ï¼‰ã€‚
>
> æœ¬æ–‡åªè®°å½•è¿™ä¸ªç¼ºå£ï¼Œä¸ä¿®æ”¹ T5/T7 çš„ä»£ç ã€‚

**éªŒæ”¶æ ‡å‡†**ï¼š`/v1/models` ä¸Žä¸€æ¬¡ chat completion éƒ½ 200ï¼›`healthcheck.py` é€€å‡ºç  0ï¼›
pipeline åœ¨ `openai_compat` æ¨¡å¼ä¸‹èƒ½äº§å‡ºä¸€ä¸ª `case.json`ã€‚

---

## 9. ç½‘ç»œä¸Žå®‰å…¨

**åº•çº¿ï¼š8000 ä¸èƒ½è£¸æš´éœ²å…¬ç½‘ã€‚** ä¸‹é¢æŒ‰ã€Œä»Žç®€åˆ°ä¸¥ã€åˆ—å‡ºåšæ³•ã€‚

### 9.1 é˜²ç«å¢™ / å®‰å…¨ç»„ï¼ˆæœ€ä½Žè¦æ±‚ï¼‰

```bash
# Ubuntu ufw ç¤ºä¾‹ï¼šSSH åªç»™å›ºå®š IPï¼Œ8000 åªç»™ä¸šåŠ¡æ–¹
sudo ufw default deny incoming
sudo ufw allow from <YOUR_IP> to any port 22 proto tcp
sudo ufw allow from <CLIENT_IP> to any port 8000 proto tcp   # æˆ–å¹²è„†ä¸å¼€
sudo ufw enable
sudo ufw status verbose
```

äº‘ä¸Šå¯¹åº”ã€Œå®‰å…¨ç»„/é˜²ç«å¢™ã€ï¼šåªæ”¾ 22 å’Œ 8000ï¼Œæ¥æºå†™å…·ä½“ IP/CIDRï¼Œä¸è¦ `0.0.0.0/0`ã€‚

### 9.2 æ›´æŽ¨èï¼šåªç»‘å›žçŽ¯ + SSH éš§é“

```bash
# 1) æœåŠ¡åªç›‘å¬ 127.0.0.1ï¼šCompose æŠŠç«¯å£æ”¹æˆ "127.0.0.1:8000:8000"ï¼Œ
#    æˆ– serve_qwen4.sh åŠ  --host 127.0.0.1
# 2) æœ¬åœ°å»ºéš§é“
ssh -N -L 8000:127.0.0.1:8000 ubuntu@<GPU_HOST>
# 3) æœ¬åœ°ç…§å¸¸ç”¨ http://127.0.0.1:8000/v1
```

è¿™æ · 8000 å®Œå…¨ä¸å¯¹å…¬ç½‘å¼€æ”¾ï¼Œè®¤è¯ç”± SSH è´Ÿè´£ï¼Œæ˜¯å½“å‰æœ€çœäº‹ä¹Ÿæœ€å®‰å…¨çš„æ–¹æ¡ˆã€‚

### 9.3 API key / åå‘ä»£ç†

- **API key**ï¼š`VLLM_API_KEY=... docker compose up -d`ï¼ˆæˆ– `.env`ï¼‰ä¼šåŠ  `--api-key`ï¼Œ
  å®¢æˆ·ç«¯éœ€å¸¦ `Authorization: Bearer <key>`ã€‚æ³¨æ„ 8.3 çš„ç¼ºå£ã€‚
- **åå‘ä»£ç†**ï¼š`deploy/vllm/nginx.conf.example` ç»™äº† TLS + IP ç™½åå• + é™æµç¤ºä¾‹ï¼›
  vLLM åªç›‘å¬ 127.0.0.1ï¼Œå¤–éƒ¨åªç» 443ã€‚
- ç”Ÿæˆ keyï¼š`openssl rand -hex 24`ï¼›åªæ”¾ `.env`/secret managerï¼Œ**ä¸æäº¤**ã€‚

### 9.4 æ•°æ®ä¸Žåˆè§„

- å½“å‰åªå¤„ç†**æµ‹è¯•è§†é¢‘**ï¼ˆéœ€æ±‚ D8ï¼‰ï¼›çœŸå®žä¸´åºŠæ•°æ®ä¸Šäº‘å‰å¿…é¡»å®Œæˆä¼¦ç†/DPA è¯„ä¼°ã€‚
- æ—¥å¿—/è¯·æ±‚ä½“å¯èƒ½å«å…³é”®å¸§ã€promptã€ç—…åŽ†ä¸Šä¸‹æ–‡ï¼›ä¸´æ—¶æœºå™¨ç”¨å®Œé”€æ¯ç£ç›˜å¿«ç…§ã€‚
- æŠ¥å‘Š/è¾“å‡ºä¸è¦å›žä¼ å§“åã€ç—…åŽ†å·ï¼ˆä¸Žä¸»é¡¹ç›®åŽ»æ ‡è¯†åŒ–è¦æ±‚ä¸€è‡´ï¼‰ã€‚
- ç”¨å®Œå³åœï¼š`docker compose down`ï¼›ä¸å†éœ€è¦æ—¶**å…³æœº/é”€æ¯å®žä¾‹**ï¼Œåˆ«è®© GPU ç©ºè½¬è®¡è´¹ã€‚

---

## 10. å¸¸è§é—®é¢˜æŽ’æŸ¥

| ç—‡çŠ¶ | å¯èƒ½åŽŸå›  | å¤„ç† |
|---|---|---|
| `CUDA out of memory` / `No available memory for the cache blocks` | `GPU_MEM_UTIL` å¤ªé«˜ã€`MAX_MODEL_LEN` å¤ªå¤§ã€æ˜¾å­˜è¢«åˆ«çš„è¿›ç¨‹å  | å…ˆ `nvidia-smi` çœ‹å ç”¨ï¼›`GPU_MEM_UTIL=0.85`â†’`0.8`ï¼›`MAX_MODEL_LEN=16384`ï¼›å¤šå¡ `TP_SIZE=2`ï¼›æ¢ FP8/4-bit |
| å¯åŠ¨å¾ˆæ…¢ / ä¸€ç›´ `starting` | é¦–æ¬¡åŠ è½½æƒé‡ã€ç¼–è¯‘ CUDA graphã€ä¸‹è½½åˆ†ç‰‡ | æ­£å¸¸ 5â€“20 åˆ†é’Ÿï¼›`docker compose logs -f vllm` çœ‹è¿›åº¦ï¼›healthcheck `start_period` å·²æ”¾å®½åˆ° 1200s |
| `Address already in use` / ç«¯å£å ç”¨ | 8000 è¢«æ—§è¿›ç¨‹/åˆ«çš„æœåŠ¡å ç”¨ | `ss -ltnp \| grep :8000`ã€`lsof -i:8000`ï¼›`docker compose down`ï¼›æˆ–æ¢ `PORT` |
| `Model path does not exist` / ç›®å½•æ˜¯ç©ºçš„ | `MODEL_DIR` å†™é”™ã€ç›¸å¯¹è·¯å¾„åŸºå‡†ä¸å¯¹ã€æ²¡ä¸‹å®Œ | ç”¨**ç»å¯¹è·¯å¾„**ï¼›ç¡®è®¤ `config.json` + `*.safetensors`ï¼›æŒ‰ `06_model_download.md` è¡¥ä¸‹è½½ |
| `Permission denied` è¯»æ¨¡åž‹ | æƒé‡å±žä¸»/æƒé™ã€SELinuxã€æŒ‚è½½åªè¯» | `sudo chmod -R a+rX <model_dir>`ï¼›SELinux åŠ  `:z` æŒ‚è½½ï¼›ç¡®è®¤ç›®å½•å¯¹å®¹å™¨å†… root å¯è¯» |
| `could not select device driver "nvidia"` | æ²¡è£… NVIDIA Container Toolkit æˆ–æ²¡é‡å¯ docker | é‡åšç¬¬ 5 èŠ‚ï¼›`sudo systemctl restart docker`ï¼›`docker run --rm --gpus all ...` éªŒè¯ |
| `nvidia-smi` æŠ¥é”™ / æ‰¾ä¸åˆ° GPU | é©±åŠ¨æ²¡è£…ã€å®žä¾‹éž GPU åž‹å·ã€å†…æ ¸å‡çº§åŽé©±åŠ¨ä¸åŒ¹é… | äº‘ä¸Šæ¢ã€ŒGPU ä¼˜åŒ–é•œåƒã€æˆ–è£…å¯¹åº”é©±åŠ¨ï¼›ç¡®è®¤å®žä¾‹è§„æ ¼ï¼›å¿…è¦æ—¶é‡è£…é©±åŠ¨å¹¶é‡å¯ |
| å¯åŠ¨æŠ¥ FP8/æž¶æž„ä¸æ”¯æŒ | å¡æ˜¯ A100ï¼ˆ8.0ï¼‰æˆ– Adaï¼ŒQwen4 vLLM ä¸åœ¨æ”¯æŒèŒƒå›´ | æ¢ H100/H200/B200ï¼›ä¸è¦è¯•å›¾ç”¨ A100 çœé¢„ç®— |
| `does not support architecture` / æƒé‡åŠ è½½å¤±è´¥ | é•œåƒæ˜¯ `:latest` è€Œä¸æ˜¯ `:qwen4`ï¼›vLLM ç‰ˆæœ¬å¤ªæ—§ï¼›ç¼º `--trust-remote-code` | ç”¨ `vllm/vllm-openai:qwen4`ï¼›æŒ‰å®˜æ–¹ recipe åŠ  `--trust-remote-code` ç­‰å‚æ•° |
| å¯åŠ¨æ—¶ host RAM OOM | N-gram table éœ€è¦ ~20.5GB host memory | å®žä¾‹ RAM â‰¥64GBï¼›ç¡®è®¤ä¸æ˜¯åªçœ‹äº† GPU æ˜¾å­˜ |
| chat è¿”å›ž 401 | æœåŠ¡ç«¯å¼€äº† `--api-key`ï¼Œå®¢æˆ·ç«¯æ²¡å¸¦/å¸¦é”™ | å½“å‰ CLI ç¼ºå£è§ 8.3ï¼šå…ˆå…³æœåŠ¡ç«¯ keyï¼Œç”¨ç½‘ç»œé™åˆ¶ï¼›æˆ–ç»™ CLI è¡¥ `--api-key` |
| healthcheck è¿”å›ž 2/3 | base_url é”™ï¼ˆå°‘äº† `/v1`ï¼‰ã€æœåŠ¡æ²¡èµ·ã€é˜²ç«å¢™ | å¯¹ç…§ 8.2 curlï¼›`/health` ä¸å¸¦ `/v1`ï¼ŒAPI å¸¦ `/v1` |
| å®¹å™¨åå¤é‡å¯ | OOMã€æƒé‡æŸåã€`shm`/`ipc` é…ç½® | `docker compose logs --tail=200 vllm`ï¼›ç¡®è®¤ `ipc: host`ï¼›æŒ‰ OOM å¤„ç† |
| ä¸‹è½½æ…¢/ä¸­æ–­ | HF ç½‘ç»œã€é•œåƒæºã€gated æ¨¡åž‹ | æŒ‰ `06_model_download.md` çš„é•œåƒ/æ–­ç‚¹ç»­ä¼ ï¼›è®¾ç½® `HF_TOKEN`ï¼ˆgated æ¨¡åž‹ï¼‰ |

---

## 11. è¿ç»´è¦ç‚¹

```bash
# æ—¥å¿—
docker compose logs -f vllm
tail -f logs/vllm.log                 # è£¸æœºè„šæœ¬
journalctl -u fp-vllm -f              # systemd

# çŠ¶æ€ / èµ„æº
docker compose ps
nvidia-smi
docker stats fp-vllm

# é‡å¯ï¼ˆæ”¹é…ç½®/æ¢æ¨¡åž‹åŽï¼‰
docker compose down && docker compose up -d
sudo systemctl restart fp-vllm

# åœæ­¢ï¼ˆåœæ­¢è®¡è´¹ï¼›æ•°æ®ç›˜æ˜¯å¦ç»§ç»­è®¡è´¹çœ‹äº‘åŽ‚å•†ï¼‰
docker compose down
sudo systemctl stop fp-vllm
```

- Qwen4 ç”¨ `vllm/vllm-openai:qwen4`ï¼›ç”Ÿäº§å¯å›ºå®šåˆ°è¯¥ tag çš„ digestï¼Œå‡çº§å‰åœ¨æµ‹è¯•æœºéªŒè¯ã€‚
  ä¸è¦ç”¨ `latest`ï¼ˆå¯èƒ½æ²¡æœ‰ `qwen4_moe` æ”¯æŒï¼‰ã€‚
- ç›‘æŽ§ï¼š`/health` å¯ç”¨æ€§ã€é¦– token å»¶è¿Ÿã€GPU åˆ©ç”¨çŽ‡/æ˜¾å­˜ã€é”™è¯¯çŽ‡ã€‚
- æ¯æ¬¡å˜æ›´è®°å½•ï¼šé•œåƒ tagã€vLLM ç‰ˆæœ¬ã€æ¨¡åž‹å˜ä½“ã€é‡åŒ–æ–¹å¼ã€å¯åŠ¨å‚æ•°ã€ç¡¬ä»¶åž‹å·ã€‚

---

## 12. éªŒæ”¶ checklistï¼ˆæ‹¿åˆ° GPU åŽé€é¡¹æ‰“å‹¾ï¼‰

- [ ] `nvidia-smi` æ­£å¸¸ï¼Œé©±åŠ¨ â‰¥ 535ï¼ˆæŽ¨è 550+ï¼‰ï¼Œå®žä¾‹æ˜¯ç‹¬å  GPU
- [ ] Docker + NVIDIA Container Toolkit å¯ç”¨ï¼ˆ`docker run --gpus all ... nvidia-smi` æˆåŠŸï¼‰
- [ ] æƒé‡ä¸‹è½½å®Œæ•´ï¼š`config.json` + åˆ†ç‰‡ + tokenizerï¼Œå¤§å°ç¬¦åˆæ‰€é€‰å˜ä½“
- [ ] `docker compose config` æ— æŠ¥é”™ï¼›`.env` æœªè¢«æäº¤
- [ ] `docker compose up -d` åŽå®¹å™¨åˆ° `healthy`ï¼›æ—¥å¿—å‡ºçŽ° `Application startup complete`
- [ ] `python3 healthcheck.py` é€€å‡ºç  0ï¼ˆ`/v1/models` + chat completion éƒ½é€šè¿‡ï¼‰
- [ ] æ‰‹å·¥ curl `/v1/models`ã€`/v1/chat/completions` éƒ½ 200
- [ ] å®‰å…¨ç»„åªå¼€ 22ï¼ˆé™ IPï¼‰ï¼Œ8000 æœªè£¸æš´éœ²å…¬ç½‘ / èµ°éš§é“æˆ–åä»£
- [ ] `python -m fp.cli run --vlm openai_compat ...` èƒ½äº§å‡º `case.json`
- [ ] è®°å½•æœºå™¨è§„æ ¼ã€é•œåƒ/vLLM ç‰ˆæœ¬ã€å‚æ•°ã€è€—æ—¶ï¼›ç”¨å®Œåœæœº

---

## 13. é™åˆ¶ä¸ŽæœªéªŒè¯äº‹é¡¹ï¼ˆåŠ¡å¿…å¦‚å®žè½¬è¿°ï¼‰

1. **æ²¡æœ‰çœŸå®žäº‘èµ„æº**ï¼šæœ¬æ–‡æ²¡æœ‰åœ¨äº‘ä¸Šæ‰§è¡Œè¿‡ï¼›ä¹Ÿæ²¡æœ‰çœŸå®ž GPUï¼Œ**vLLM çœŸå®žå¯åŠ¨ã€æ˜¾å­˜å ç”¨ã€
   é¦– token å»¶è¿Ÿã€Qwen4 æ¨¡åž‹çš„ vLLM æ”¯æŒæƒ…å†µéƒ½æœªå®žæµ‹**ã€‚
2. **æ¨¡åž‹æ ‡è¯†**ï¼š`Qwen/Qwen4-35B-A3B` æ˜¯é¡¹ç›®çº¦å®šçš„ served nameï¼›å®žé™… HF repo id/æƒé‡
   å˜ä½“ä»¥ `06_model_download.md` å’Œæ¨¡åž‹å¡ä¸ºå‡†ï¼Œéƒ¨ç½²å‰å…ˆ `--dry-run` + å¯åŠ¨æ—¥å¿—æ ¸å¯¹ã€‚
3. **æˆæœ¬æ— æ•°å­—**ï¼šç¬¬ 3 èŠ‚æ˜¯è¯¢ä»·æ¨¡æ¿ï¼›ä»»ä½•å…·ä½“ä»·æ ¼éƒ½å¿…é¡»çŽ°åœºæŸ¥ï¼Œæœ¬æ–‡ä¸æä¾›ã€‚
4. **æœ¬æœºéªŒè¯èƒ½åŠ›æœ‰é™**ï¼šå½“å‰çŽ¯å¢ƒæ—  Dockerã€æ—  GPUï¼›Git Bash / WSL åœ¨æ²™ç®±å†…æ— æ³•å¯åŠ¨
   ï¼ˆ`couldn't create signal pipe`ï¼‰ï¼Œå› æ­¤ **`bash -n` æœªèƒ½æ‰§è¡Œ**ã€‚å·²åšçš„æ˜¯ï¼š
   `python healthcheck.py --help`ã€healthcheck å¯¹æœ¬åœ° stub æœåŠ¡çš„ 11 ä¸ªç”¨ä¾‹ã€
   compose çš„ YAML è§£æžã€`serve_qwen4.sh` çš„é™æ€ç»“æž„æ£€æŸ¥ï¼ˆå—é…å¹³/å¼•å·/è¦æ±‚ç‰‡æ®µï¼‰ï¼Œ
   **éƒ½ä¸æ˜¯è¿è¡Œæ—¶éªŒè¯**ã€‚åˆ°çœŸå®žæœºå™¨åŽè¯·å…ˆè·‘ `bash -n` å’Œ `--dry-run`ã€‚
5. **API key é“¾è·¯ç¼ºå£**ï¼šè§ 8.3ï¼Œéœ€è¦ T5/T7 è¡¥å®¢æˆ·ç«¯å‚æ•°ï¼›å½“å‰æŽ¨èç½‘ç»œå±‚éš”ç¦»ã€‚
6. **é‡åŒ–æ•ˆæžœ/è´¨é‡æœªéªŒè¯**ï¼šFP8ã€4-bit å¯¹é‡è¡¨è¯„åˆ†çš„å½±å“éœ€è¦åŽç»­ç”¨ 2 æ¡è§†é¢‘åšä¸€è‡´æ€§æ£€æŸ¥
   ï¼ˆä¸Žä¸»é¡¹ç›® P0/P1 è®¡åˆ’ä¸€è‡´ï¼‰ã€‚
