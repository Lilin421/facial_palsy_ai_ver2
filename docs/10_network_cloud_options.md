# 网络与云 GPU：怎么解决

**日期**：2026-12-09  
**适用**：Qwen4-35B-A3B 下载 + 自托管 vLLM + 前端/管线联调

---

## 0. 先说结论

1. **能连上，但本机吞吐不够**：`hf-mirror.com` 和 ModelScope 在当前环境可返回 200，但大文件实测只有 **约 0.15–0.25 MB/s**，且 60 GB 分片频繁读超时；本机下 FP8 不现实。
2. **不要在本地硬下再上传**：直接在云 GPU 上下载 **FP8（约 60 GB）**，机房带宽通常是 100 MB/s–1 GB/s 级。
3. **云 GPU 不需要“买服务器”**：按小时租 1×H100 80GB（FP8）最合适；跑完就关。
4. **云厂商需要你提供账号/凭据**：我可以把部署包和命令准备好，但不能替你注册/付款/开机器。

---

## 1. 网络：现在能走通的路

在本机运行：

```powershell
python scripts/network_probe.py --timeout 5
```

实测（2026-12-09）：

| 目标 | DNS | TCP 443 | HTTP | 说明 |
|---|---|---|---|---|
| Hugging Face 直连 | OK | fail | fail | 超时；国内网络常见 |
| **hf-mirror.com** | OK | **OK** | **200** | 可用；已经用它开始下载 |
| **ModelScope** | OK | **OK** | **200** | 可用；备选 |
| **PyPI** | OK | **OK** | **200** | 可装 `huggingface_hub` / `modelscope` |
| GitHub | OK | OK | 200 | 可拉代码 |
| RunPod 官网 | OK | OK | fail | 沙箱 HTTP 被断；浏览器通常可开 |
| Vast.ai | OK | fail | fail | 当前网络不可达 |

### 实测吞吐（DSH 沙箱，2026-12-09）

- hf-mirror 10 MB range：**~0.15 MB/s**；60 GB → 约 **4.6 天**。
- ModelScope 1 MB range：**~0.25 MB/s**；60 GB → 约 **2.8 天**。
- 大分片（GB 级）频繁 `read operation timed out`，8 worker 也救不了。

结论：**本地下载只适合“挂一晚上碰运气”，不适合作为交付路径**。真正要跑模型，请在云 GPU 上下载。你自己的普通 PowerShell/浏览器可能比沙箱快，先用 `python scripts/network_probe.py` 和一次 100 MB range 测速再决定。

### 方案 A：HF 镜像（云上首选）

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:HF_HUB_DISABLE_XET="1"
python scripts/download_qwen4.py `
  --repo Qwen/Qwen4-35B-A3B-FP8 `
  --variant fp8 `
  --local-dir models/Qwen4-35B-A3B-FP8 `
  --max-workers 8
```

> 我已在当前沙箱尝试过 FP8（60 GB）下载；实测 ~0.15 MB/s 且大分片超时，已停止并清理半成品，避免留下 0 字节 `.incomplete` 目录。云上带宽正常时再跑同一条命令。

### 方案 B：ModelScope（镜像备选）

```powershell
python -m pip install modelscope
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir models/Qwen4-35B-A3B-FP8
```

> ModelScope 的 repo 名可能是 `Qwen/Qwen4-35B-A3B-FP8` 或 `qwen/Qwen4-35B-A3B-FP8`，以页面为准。

### 方案 C：代理 / VPN

如果你有 Clash/V2Ray 等：

```powershell
$env:HTTPS_PROXY="http://127.0.0.1:7890"
$env:HTTP_PROXY="http://127.0.0.1:7890"
python scripts/network_probe.py --proxy http://127.0.0.1:7890
```

注意：

- 代理只影响**设置环境变量的进程**；DSH 里的命令要重新设置。
- 如果代理只支持 SOCKS5，用 `socks5://127.0.0.1:7891`；`huggingface_hub` 对 SOCKS 支持有限，优先 HTTP 代理。
- 公司/学校网络可能只放行 80/443，需要 IT 开白名单。

### 方案 D：换一台有外网的机器下载

如果本机怎么都连不上：

- 用你的笔记本（不走医院网络）下载到移动硬盘；
- 或在云 GPU 上直接下载（最推荐，见下）；
- 不要用 `git clone` 下权重（会拉 .git 历史）；用 `snapshot_download` 只拉推理文件。

---

## 2. 云 GPU：三种现实路线

### 路线 1：海外按小时租（最快、最省事）

适合：能付美元、能接受 SSH 到海外机房、测试视频不敏感。

| 平台 | 优点 | 注意 |
|---|---|---|
| **RunPod** | 开机器快，H100 80GB 按小时，模板多 | H100 PCIe 约 **$2.89/hr**；H100 SXM 约 **$4.39/hr**（2026-11 官方价） |
| **Vast.ai** | 更便宜，H100 约 **$1.49–2.27/hr** | 主机质量参差，适合临时测试 |
| **Lambda / Paperspace** | 界面稳定，适合团队 | 价格通常更高，库存看地区 |

**推荐配置**：1× H100 80GB，FP8，100 GB 容器盘/网络盘。

步骤（RunPod 为例）：

1. 注册 + 充值 + 绑定支付方式。
2. Deploy Pod → GPU：H100 80GB → 模板：PyTorch 2.x 或 vLLM → 容器盘 100 GB。
3. SSH 进去（或 Jupyter terminal）。
4. 上传项目（建议只传代码，不传 `models/`）：
   ```bash
   scp -r src deploy scripts prompts web requirements.txt root@<host>:/workspace/fp/
   ```
   或者把仓库推到私有 GitHub，再 `git clone`。
5. 云上下载模型（**不要从本地上传 60 GB**）：
   ```bash
   export HF_ENDPOINT=https://hf-mirror.com
   export HF_HUB_DISABLE_XET=1
   python scripts/download_qwen4.py --repo Qwen/Qwen4-35B-A3B-FP8 --variant fp8 \
     --local-dir /workspace/models/Qwen4-35B-A3B-FP8 --max-workers 8
   ```
6. 启动 vLLM：
   ```bash
   cd /workspace/fp
   MODEL_DIR=/workspace/models/Qwen4-35B-A3B-FP8 bash deploy/vllm/serve_qwen4.sh --fp8
   ```
   或：
   ```bash
   cd deploy/vllm
   MODEL_DIR=/workspace/models/Qwen4-35B-A3B-FP8 docker compose up -d
   ```
7. 健康检查：
   ```bash
   python deploy/vllm/healthcheck.py --base-url http://127.0.0.1:8000/v1
   ```
8. 本地通过 SSH 隧道调用（不要把 8000 裸暴露公网）：
   ```powershell
   ssh -L 8000:127.0.0.1:8000 root@<host>
   ```
   然后本地：
   ```powershell
   python -m fp.cli run --video <video> --out outputs/real `
     --vlm openai_compat --base-url http://127.0.0.1:8000/v1 `
     --model Qwen/Qwen4-35B-A3B-FP8
   ```
9. 跑完 **立即 stop/terminate**，按小时计费。

### 路线 2：国内云/算力平台（发票、人民币、网络稳）

适合：需要报销/发票、数据不想出境、或海外卡不好付。

| 平台 | 特点 |
|---|---|
| **阿里云 PAI/ECS** | H100 80GB 约 **80–120 元/hr**（按量，官方参考价）；合规/发票最稳 |
| **腾讯云 / 华为云 / 火山引擎** | 类似，按量或包月；H100 库存看区域 |
| **AutoDL / 智星云 / 恒源云 / 蓝耘** | 面向学生/小团队，按小时；**要选 H100 80GB**（A100 不在 Qwen4 vLLM 支持范围） |
| **学校/医院 HPC** | 最便宜甚至免费，但排队、权限、数据合规要谈 |

注意：

- 国内平台通常自带 ModelScope 加速；下载 Qwen4 可能比 HF 快。
- 有的平台禁止公网暴露服务；用它们的 Jupyter/SSH 隧道。
- 发票/合同/伦理：真实患者视频不要放到无法签 DPA 的平台。

### 路线 3：Serverless（按调用付费）

适合：只跑几次、不想管机器。

- RunPod Serverless / Modal / Replicate 等。
- 35B 模型冷启动很慢（几分钟），且按秒计费；**不适合频繁交互式调 prompt**。
- 如果只是验证 JSON 格式，不如按小时租一台 H100。

---

## 3. 我建议的最短路径

1. **今天**：让本机/云上的 FP8 下载完成（当前已开始，约 60 GB）。
2. **明天**：开 1×H100 80GB（RunPod 或 AutoDL），云上下载 FP8，起 vLLM，healthcheck 通过。
3. **然后**：用 2 条真实视频跑 `--vlm openai_compat`，对比 mock，做逐项 GT vs AI。
4. **最后**：确定云厂商/合规后，再把真实患者数据接进去；测试阶段不要放敏感数据。

---

## 4. 成本粗算（只算 GPU，不含存储/流量）

| 场景 | 配置 | 单价（参考） | 4 小时 |
|---|---|---|---|
| 最便宜 | Vast.ai H100 80GB | $1.49–2.27/hr | $6–9 |
| 省心 | RunPod H100 PCIe 80GB | $2.89/hr | ~$12 |
| 稳一点 | RunPod H100 SXM 80GB | $4.39/hr | ~$18 |
| 国内发票 | 阿里云 H100 80GB | 80–120 元/hr | 320–480 元 |

> 价格会变；以上是 2026-11/12 公开参考，下单前以控制台为准。

---

## 4.1 你已经有本地 56 GB FP8 模型，怎么上云

路径：

```text
<HOME>\.cache\modelscope\models\Qwen--Qwen4-35B-A3B-FP8\snapshots\master
```

两个选择：

| 方式 | 前提 | 56 GB 大致耗时 |
|---|---|---|
| **上传**（scp/rsync/rclone） | 家宽上传 ≥20 MB/s | 约 45–60 分钟 |
| **云上重下**（ModelScope/HF mirror） | 云主机下载 ≥50 MB/s | 约 20–30 分钟 |

> 如果家宽上传只有 5–10 MB/s，上传要 2–3 小时，**不如云上重下**。  
> 云主机如果是按小时计费，先确认下载速度再决定；模型放持久网络盘可复用。

上传示例：

```bash
# 在本地 PowerShell / Git Bash
scp -r "<HOME>/.cache/modelscope/models/Qwen--Qwen4-35B-A3B-FP8/snapshots/master" \
  root@<host>:/workspace/models/Qwen4-35B-A3B-FP8
```

> 注意：路径里有 `--`，Windows 上建议先 `cd` 到 snapshots 目录再 `scp -r master ...`。

---

## 4.2 便宜到什么程度

| 平台 | H100 80GB 参考 | 备注 |
|---|---|---|
| **Vast.ai** | **$1.49–2.27/hr** | 最便宜；主机质量参差，选 datacenter/high-reliability |
| **Cudo Compute** | ~$1.79/hr | 比价站常出现；库存看地区 |
| **RunPod** | $2.89/hr（PCIe）/ $4.39（SXM） | 省心，模板多 |
| **智星云 / AutoDL / 恒源云** | 约 **¥8–15/hr**（活动价可能更低） | 国内网络/发票方便；选 H100 80GB |
| **阿里云** | **¥80–120/hr** | 合规/发票最稳，但最贵 |

按 2 小时 smoke test 算：

- Vast.ai：**$3–5**
- RunPod PCIe：**~$6**
- 国内 H100：**¥16–30**
- 阿里云：**¥160–240**

> 价格随时变；以控制台为准。**不要选 A100**：Qwen4 vLLM 不支持。

---

## 5. 安全与合规

- **不要**把 vLLM 的 8000 端口直接暴露公网；用 SSH 隧道 / 反代 + API key + 白名单。
- **不要**把患者视频上传到社区云/无法签 DPA 的平台；当前测试视频不敏感，但真实数据要按 HREA/COBL 规定。
- 云主机不用时 **stop/terminate**；网络盘也计费。
- 下载的权重不要提交到 git；`.gitignore` 已忽略 `models/` 和 `*.safetensors`。

---

## 6. 需要你提供/确认

1. **网络**：hf-mirror 已可用；如果云上也要下，确认云主机能访问 `hf-mirror.com` 或 ModelScope。
2. **云平台**：RunPod / Vast.ai / 阿里云 / AutoDL / 学校 HPC，选一个。
3. **凭据**：临时 API token 或 SSH key（不要长期 token）。
4. **预算**：每小时上限 / 总预算。
5. **是否允许海外云**：真实数据阶段可能不允许；测试阶段可以。
