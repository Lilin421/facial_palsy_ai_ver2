# 三件事准备状态：Qwen4 下载 / 云 GPU / 可视化前端

**日期**：2026-12-09  
**结论**：Qwen4 **FP8 权重已由用户通过 ModelScope 下载到本地**（60.2 GB）；前端可打开；云 GPU 部署包已就绪；仍**没有云账号/凭据**。

---

## 1. Qwen4 下载到本地

### 已完成（用户下载）

- 本地路径：`<HOME>\.cache\modelscope\models\Qwen--Qwen4-35B-A3B-FP8\snapshots\master`
- 版本：**Qwen4-35B-A3B-FP8**（FP8 checkpoint）
- 体积：**60.2 GB**，55 个文件，33 个 `*.safetensors` 分片
- 关键文件：`config.json`、`generation_config.json`、`preprocessor_config.json`、`tokenizer_config.json`、`model.safetensors.index.json`、`LICENSE`（Apache-2.0）
- 架构：`Qwen4MoeForConditionalGeneration` / `model_type: qwen4_moe`
- 状态：文件齐全，本地可直接作为 vLLM 的 `MODEL_DIR`

### 部署时怎么用

在云 GPU 上，模型路径指向这个目录即可（如果已上传）：

```bash
export MODEL_DIR=/workspace/models/Qwen4-35B-A3B-FP8
bash deploy/vllm/serve_qwen4.sh --model-dir "$MODEL_DIR"
```

注意：

- 这是 **FP8 checkpoint**，不要再用 `--fp8` 做在线量化；`--fp8` 只给 BF16 权重用。
- vLLM 必须用 **`vllm/vllm-openai:qwen4`** 镜像（或官方 recipe 的 nightly），`latest` 可能没有 `qwen4_moe`。
- 需要 Hopper（H100/H200）或 Blackwell；A100/Ada 不在 Qwen4 day-0 支持范围。
- N-gram table 约 20.5GB 放 host memory，云实例至少 **64GB RAM**。

### 本机下载尝试（已停止）

我这边也试过直接下 FP8，但当前沙箱到 hf-mirror 的大文件吞吐只有 ~0.15 MB/s 且分片超时，已停止并清理 0 字节 `.incomplete` 半成品。你的 ModelScope 下载是成功的，直接用你的 `/cache` 即可。

### 如果云上要重新下载（可选，通常比上传 60GB 快）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_qwen4.py --repo Qwen/Qwen4-35B-A3B-FP8 --variant fp8 \
  --local-dir /workspace/models/Qwen4-35B-A3B-FP8

# 或 ModelScope
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir /workspace/models/Qwen4-35B-A3B-FP8
```

> 实测 repo 大小：BF16 **113.7 GB**（33 个 safetensors），FP8 **60.2 GB**（33 个 safetensors）。本地 Windows 能下但很慢；建议直接在云 GPU 上下载。下载后按 `docs/06_model_download.md` 第 8 节回填 manifest 的 revision / 实测大小 / sha256。

---

## 2. 云 GPU

### 已完成

- 部署包：[`deploy/vllm/`](deploy/vllm/)
  - `docker-compose.yml`（vLLM OpenAI-compatible，模型挂载、GPU 预留、healthcheck）
  - `serve_qwen4.sh`（非 Docker 启动，支持 `--fp8`、GPU/端口/模型检查、日志）
  - `healthcheck.py`（`/v1/models` + chat completion，退出码 0/2/3/4）
  - `systemd/fp-vllm.service`、`.env.example`、`nginx.conf.example`
- 手册：[`docs/07_cloud_gpu.md`](docs/07_cloud_gpu.md)
  - GPU 选型矩阵、按小时询价模板、开机器→装驱动→下载模型→启动→验收→防火墙
  - 常见 OOM/端口/路径/权限/FP8 问题

### 已验证

```powershell
python deploy/vllm/healthcheck.py --help   # exit 0
```

- `docker-compose.yml` 用 PyYAML 解析通过。
- healthcheck 对本地 stub 服务 11 个用例全 PASS（不联网）。
- `bash -n` 和 `docker compose config` 本机无法执行（没有 bash/Docker），需在云主机补跑。

### 没做什么

- **没有开真实云 GPU**：没有云厂商账号、API token、SSH key、预算/区域信息。
- **没有启动真实 vLLM**：本机无 NVIDIA GPU。

### 推荐配置

| 场景 | GPU | 说明 |
|---|---|---|
| 最稳 | 1× H100 80GB | FP8 变体，vLLM 单卡；host RAM ≥64GB |
| 宽裕 | 1× H200 141GB | BF16/FP8 都更从容 |
| 最快 | B200 / GB200 | 性能最好，价格最高 |
| 不支持 | A100 / L40S | Qwen4 vLLM day-0 只支持 Hopper/Blackwell；A100 架构不在列表 |

实际成本按云厂商小时价询价；手册里只给公式，不编价格。

### 需要你提供

1. 云厂商（RunPod / Vast.ai / AWS / Azure / GCP / 阿里云 / AutoDL…）
2. 区域、GPU 型号、预算上限
3. 是否允许我通过 API/SSH 开机器（需要凭据；不建议把长期 token 发在聊天里，最好用临时 token/SSH key）
4. 模型放哪里：云上下载（推荐）还是从本地上传

---

## 3. 可视化前端

### 已可打开

```powershell
python web/serve.py
# http://127.0.0.1:8080/
```

当前已在 **8080** 端口运行（后台 job）。已验证：

```text
GET /                    -> 200
GET /data/cases.json     -> 200  cases: normal, abnormal
GET /outputs/.../peak.jpg -> 200
```

### 已实现

- 三栏临床“手术图谱 + 台账”布局：左 exam run sheet / 中证据舞台 / 右三量表逐项；
- 13 个 canonical 状态（rest + 12 表情），显示 attempt、缺失、QC；
- HB / Sunnybrook / Sydney 逐项分、总分、confidence、missing；
- Sydney synkinesis 单独 0–3；
- 点 item → 解剖定位板高亮 + 证据时间游标 + 关键帧/理由；
- GT vs AI 列（当前无 GT，显示 `No clinician GT loaded`，不伪造）；
- 深链 `#abnormal/sb.vol_smile`、键盘操作、打印/PDF 样式；
- 无 npm / 无 CDN / 无外部字体。

### 数据

`web/data/cases.json` 是 normal + abnormal 两个 mock 快照。换真实 case：

```powershell
python scripts/build_web_cases.py --case patient01=outputs/patient01/case.json
```

### 限制

- 还没有 `<video>` 播放器：当前用关键帧 + SVG 定位板；等真实视频路径和 pipeline 接入后加。
- 全页截图未生成（沙箱禁止 Edge/Chromium headless）；只放了两张解剖板光栅图。桌面环境可用：

```powershell
msedge --headless=new --disable-gpu --screenshot=web/screenshots/page-normal.png --window-size=1440,1100 http://127.0.0.1:8080/
```

---

## 4. 现在最需要你做的 3 个决定

1. **网络**：给我一个可用的代理/镜像，或者你在有网机器上跑 `scripts/download_qwen4.py`。
2. **云**：告诉我厂商 + GPU + 预算，或给我临时 API/SSH 凭据；否则只能停在“部署包就绪”。
3. **真实视频**：给 2 条视频路径 + 逐项 GT + 先优化哪个动作；前端/pipeline 才能从 mock 切到真实。

> 三件事里，**前端已经能看到东西**；下载卡在“本机带宽不够”，云 GPU 卡在“没有账号/凭据”。
