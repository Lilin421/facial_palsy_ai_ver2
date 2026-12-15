# 云 GPU 部署手册：自托管 Qwen4-35B-A3B（provider-agnostic）

**文档状态**：P0 部署准备稿。**本文不绑定任何云厂商，不包含账号/密钥/真实价格**。
当前环境**没有云账号、没有 GPU**，因此本文所有步骤都**未在真实机器上执行过**；
它是一份「拿到 GPU 后照着跑」的操作手册 + 可直接使用的部署包
（[`deploy/vllm/`](../deploy/vllm/)）。

关联文档：

- 需求与量表： [`03_requirements_v0.3.md`](03_requirements_v0.3.md)
- 任务拆解： [`04_task_breakdown.md`](04_task_breakdown.md)
- 模型下载与清单： [`06_model_download.md`](06_model_download.md)（T8）
- 部署包说明： [`deploy/vllm/README.md`](../deploy/vllm/README.md)

---

## 0. 结论与范围

| 项 | 结论 |
|---|---|
| 目标 | 用 vLLM 起一个 OpenAI-compatible 端点，served model 名 `Qwen/Qwen4-35B-A3B`，供 `python -m fp.cli run --vlm openai_compat` 调用 |
| 推荐机器 | **H100 80GB（FP8）** 单卡；H200 141GB 最宽松。**A100/Ada 不在 Qwen4 vLLM day-0 支持范围**；L40S 48GB 显存也不够 |
| 推荐路径 | Docker Compose（`deploy/vllm/docker-compose.yml`）；裸机用 `serve_qwen4.sh`；常驻用 `systemd/fp-vllm.service` |
| 端口 | 只开 **8000**（且最好只听 `127.0.0.1`）+ SSH；**不要把 8000 裸暴露公网** |
| 成本 | 本文**不给具体价格**，只给询价模板与计算公式；必须按云厂商实时按需价填写 |
| 明确不做 | 不申请云资源、不实际连接云、不下载权重、不写密钥、不宣称已实测 |

> 验收口径：本文 + 部署包让另一个有 GPU 的人可以**按步骤独立跑通**；
> 当前环境只能验证「配置结构 / 脚本静态检查 / healthcheck 行为（stub）」，不能验证真实推理。

---

## 1. 部署包一览

| 文件 | 作用 | 关键点 |
|---|---|---|
| `deploy/vllm/docker-compose.yml` | Docker 启动（推荐） | **`vllm/vllm-openai:qwen4`**（Qwen4 day-0 镜像，不要用 latest）、模型只读挂载、GPU 预留、`--ipc=host`、健康检查 |
| `deploy/vllm/serve_qwen4.sh` | 裸机启动 | `set -euo pipefail`；检查 `nvidia-smi`/模型目录/端口/vLLM；支持 FP8；日志 `logs/vllm.log`；打印 base_url |
| `deploy/vllm/healthcheck.py` | 健康检查 | `/v1/models` + 一次 chat completion；退出码区分连接/模型/推理失败 |
| `deploy/vllm/systemd/fp-vllm.service` | 生产常驻 | `EnvironmentFile` 注入配置；不写死密钥 |
| `deploy/vllm/.env.example` | 配置模板 | `MODEL_DIR / PORT / VLLM_API_KEY / HF_TOKEN` 占位 |
| `deploy/vllm/nginx.conf.example` | 反向代理 | TLS + IP 白名单 + 限流；避免裸暴露 8000 |
| `deploy/vllm/README.md` | 最短路径 | 复制即用 |

统一约定（与 `src/fp/core/config.py` 默认值一致）：

- 权重目录：`models/Qwen4-35B-A3B-FP8`（容器内 `/models/Qwen4-35B-A3B`）
- served model：`Qwen/Qwen4-35B-A3B`
- OpenAI base URL：`http://<host>:8000/v1`
- 最大上下文：`--max-model-len 32768`（Qwen4 支持更长上下文，但**更长 = 更多 KV 显存**，按机器降/升）
- 镜像：`vllm/vllm-openai:qwen4`；必须 `VLLM_USE_RUST_FRONTEND=1`
- Host RAM：至少 **64GB**（N-gram table 约 20.5GB 放 host memory；48GB 是硬下限）

---

## 2. GPU 选型矩阵

> **重要**：Qwen4-35B-A3B 的 vLLM day-0 支持是 **Hopper（H100/H200）和 Blackwell（B200/GB200）**；**A100（Ampere, 8.0）不在支持范围**，不要按 A100 方案准备。
>
> 权重：FP8 checkpoint 约 **39.7GB 模型 + 20.5GB N-gram table**；N-gram table 放 **host memory**，所以实例 RAM 比纯 GPU 显存更关键。BF16 约 72.7GB + 41GB table，单卡 H100 不够。

| GPU | 显存 | 推荐精度 | 32K 单卡 | host RAM | 评价 |
|---|---|---|---|---|---|
| **H100 80GB** | 80GB | **FP8** | ✅ 舒适 | **≥64GB** | **首选**；官方 recipe 的默认目标 |
| **H200 141GB** | 141GB | FP8 / BF16 | ✅ 很宽裕 | ≥96GB | 更宽松，单价更高 |
| **B200 / GB200** | 180GB+ | FP8 / NVFP4 | ✅ 最快 | ≥96GB | 性能最好，最贵 |
| A100 80GB | 80GB | — | ❌ | — | **vLLM 不支持 Qwen4**；不要选 |
| L40S 48GB | 48GB | — | ❌ | — | 权重 39.7GB + KV，48GB 不够 |
| 4090 24GB | 24GB | — | ❌ | — | 不可行 |
| 多卡 H100 | — | FP8 | ✅ | ≥96GB | 只有需要更高吞吐/更长上下文才上 TP |

**选择建议**

1. 只做 2 条视频 smoke test：**1× H100 80GB + FP8**，按小时租，跑完就关。
2. 要长时间/多用户：H200 或 2×H100，但先确认 host RAM 和预算。
3. 不要为了便宜选 A100：架构不在 day-0 支持列表，省下的钱会变成调试时间。
4. 不要用 `vllm/vllm-openai:latest`：必须 `:qwen4` 镜像（或官方 recipe 指定的 nightly）。

## 3. 成本估算（询价模板，不编价格）

**本文不写任何具体价格。** 云 GPU 按需价随时间/地区/合约/促销变化很大，
写死价格会误导预算。请按下表现场询价后填写。

### 3.1 询价口径

对候选云厂商/实例，记录：

| 需要问清的问题 | 为什么 |
|---|---|
| GPU 型号、显存、单卡还是多卡、是否 NVLink | 决定能否跑、TP 效率 |
| **按需每小时价**（含税？含本地盘？） | 算成本的主变量 |
| 抢占式/Spot 每小时价 + 被回收策略 | 便宜但会被中断，只适合可重试任务 |
| 计费粒度（按秒/分钟/小时）、关机是否仍收 GPU 费 | 决定「跑完就关」能省多少 |
| 系统盘/数据盘每月价（GB/月） | 权重 20–70GB + 缓存需要持久盘 |
| 公网出口流量价 | 传视频/结果；内网/专线是否更便宜 |
| 镜像是否预装 NVIDIA 驱动 + Docker | 省安装时间 |
| 是否需要额外买 Windows/许可证 | 一般 Linux 即可 |

### 3.2 成本模板（把「询价单价」填进去即可算）

```text
单卡每小时价         P_gpu   = ______  元/小时（询价后填）
一次性准备小时数     T_setup = 0.5 – 2 小时（装驱动/工具 + 下载权重，下载时间取决于带宽）
权重下载流量/存储     D_model = 20 – 70 GB（取决于 BF16/FP8/4-bit 变体）
冒烟测试机时         T_smoke = 1 – 2 小时（2 条视频 + 人工检查）
日常批处理机时       T_batch = 视频条数 × 单条 GPU 分钟 / 60
闲置策略             用完即停机；长期跑才包月/预留
```

| 成本项 | 计算式 | 占位 |
|---|---|---|
| GPU 机时（冒烟） | `P_gpu × (T_setup + T_smoke)` | 询价后填 |
| GPU 机时（批量/月） | `P_gpu × T_batch`（可用 Spot 降本，但要能重试） | 询价后填 |
| 持久存储 | `单价_GB月 × D_model × 月数` | 询价后填 |
| 公网流量 | `单价_GB × 出网 GB` | 询价后填 |
| 合计 | 上四项相加 + 预留 20% buffer | — |

> **省钱的三个杠杆**：① 用完立刻停机/销毁（按小时计费的机器关机通常不再收 GPU 费，
> 但要确认数据盘是否仍在计费）；② Spot/抢占式跑可重试的批处理；③ 权重放持久盘，
> 避免每次重下。

### 3.3 部署前必须确认的预算问题

- 单条视频端到端预算上限是多少？→ 决定用哪档 GPU。
- 是「一次性研发验证」还是「长期在线服务」？→ 决定按需 vs 包月/预留。
- 真实临床数据是否允许上云？→ 合规未过之前只跑测试视频（见需求 D8）。

---

## 4. 开机器（provider-agnostic 清单）

> 以下在任意云控制台/裸金属都适用；不同厂商菜单名不同。

### 4.1 规格

- **GPU**：按第 2 节选；确认是**独占整卡**（不是 MIG 切片/共享 GPU）。
- **CPU/内存**：至少 8 vCPU / 32GB 内存（权重加载、Docker、视频处理都需要）；推荐 16 vCPU / 64GB。
- **系统盘**：≥ 50GB；**数据盘**：≥ 100–200GB（权重 20–70GB + Docker 镜像 + HF 缓存 + 输出）。
- **系统**：Ubuntu 22.04 / 24.04 LTS（x86_64）。不要选 Windows 镜像。
- **网络**：出网可用（拉镜像、下载权重）；入网只放 SSH，8000 后续按需放开或走隧道。
- **计费**：优先按秒/按小时、支持随时停机的实例。

### 4.2 安全组 / 防火墙（第一道防线）

| 端口 | 来源 | 用途 |
|---|---|---|
| 22 (SSH) | **只允许你的固定 IP** | 管理 |
| 8000 | **默认不开放**；需要时只允许业务方 IP/内网 | vLLM API（推荐走 SSH 隧道或反代，见第 8 节） |
| 其他 | 全部拒绝 | — |

### 4.3 首次登录后检查

```bash
# GPU 与驱动
nvidia-smi
# 期望看到 GPU 型号、显存、Driver Version ≥ 535（推荐 550+）、CUDA Version 12.x

# 系统与磁盘
lsb_release -a
df -h
free -h

# 是否已有 Docker / Python
docker --version || echo "docker 未安装"
python3 --version
```

**如果 `nvidia-smi` 报错**：见第 9 节故障排查；不要继续装 vLLM。

---

## 5. 安装 Docker + NVIDIA Container Toolkit

> 用 Docker 时**不需要**在宿主机 `pip install vllm`；vLLM 在镜像里。

```bash
# ---- Docker（官方脚本，最省事；企业环境可用 apt 源）----
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"     # 重新登录生效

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

# ---- 验证 Docker 能拿到 GPU ----
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

> 如果云厂商提供「GPU 优化镜像 / 预装驱动+Docker」，优先用官方镜像，可跳过本节。

---

## 6. 准备模型权重

按 [`06_model_download.md`](06_model_download.md) 下载到**宿主机**的持久盘，例如：

```text
/data/models/Qwen4-35B-A3B/
  config.json
  tokenizer_config.json / tokenizer.json
  *.safetensors（分片）
  generation_config.json
```

检查完整性（下载不完整是最常见的启动失败原因）：

```bash
ls -lh /data/models/Qwen4-35B-A3B | head
test -f /data/models/Qwen4-35B-A3B/config.json && echo "config.json OK"
du -sh /data/models/Qwen4-35B-A3B      # BF16 ~70G / FP8 ~35G / 4-bit ~20-25G
```

> **不要**把权重提交进 git。`deploy/vllm/.env` 的 `MODEL_DIR` 指向宿主机路径；
> Docker 只读挂载进容器。
> 如果想用 `Qwen/Qwen4-35B-A3B-FP8` 之类变体，按 `06_model_download.md` 的
> `--repo`/`--revision` 拉取对应目录，再把 `MODEL_DIR` 指过去。

---

## 7. 启动服务

### 7.1 路径 A：Docker Compose（推荐）

```bash
cd deploy/vllm
cp .env.example .env
# 编辑 .env：至少设置 MODEL_DIR（绝对路径最稳）、PORT、按需 VLLM_API_KEY

# 语法检查（有 Docker 时）
docker compose config

# 启动（首次会拉镜像，加载模型通常 5–20 分钟）
docker compose up -d
docker compose logs -f vllm
# 看到 "Uvicorn running on http://0.0.0.0:8000" / "Application startup complete" 即可

# 查看健康状态
docker compose ps          # STATUS 应为 healthy（start_period 内先 starting）
```

关键参数（已写进 compose，可用环境变量覆盖）：

```text
--model /models/Qwen4-35B-A3B
--served-model-name Qwen/Qwen4-35B-A3B
--host 0.0.0.0 --port 8000
--gpu-memory-utilization 0.9      # OOM 时先降到 0.85/0.8
--max-model-len 32768
--tensor-parallel-size 1           # 一般单卡；多 H100 才设 2+
--trust-remote-code
--kv-cache-dtype nvfp4
--attention-config.indexer_kv_dtype fp8
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
--engram-config '{"cpu_offload": true}'
--api-key ${VLLM_API_KEY}          # 留空 = 不鉴权
```

多卡示例：

```bash
TP_SIZE=2 GPU_COUNT=2 GPU_MEM_UTIL=0.92 docker compose up -d
```

### 7.2 路径 B：裸机脚本（不装 Docker）

```bash
# 建虚拟环境并装 vLLM（版本要支持对应模型结构；建议固定版本）
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install "vllm==<按实测固定的版本>"

cd deploy/vllm
# 只做环境检查，不启动
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh --dry-run

# 启动（前台；日志同时写 logs/vllm.log）
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh
```

脚本会检查：`nvidia-smi` 可用 → GPU 数 ≥ TP_SIZE → **算力 ≥9.0（Hopper/Blackwell）**
→ host RAM ≥48GB → 模型目录/`config.json`/权重文件 → `python3 -c "import vllm"` → 端口未被占用。
常用参数：

```bash
./serve_qwen4.sh --help
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh --dry-run
# 已经是 FP8 checkpoint：不要加 --fp8（那是给 BF16 权重做在线量化）
TP_SIZE=2 GPU_MEM_UTIL=0.92 ./serve_qwen4.sh
```

### 7.3 路径 C：systemd 常驻

```bash
sudo mkdir -p /etc/fp-vllm
sudo cp deploy/vllm/.env.example /etc/fp-vllm/fp-vllm.env
sudo chmod 600 /etc/fp-vllm/fp-vllm.env
sudo nano /etc/fp-vllm/fp-vllm.env     # MODEL_DIR / VLLM_API_KEY 等

# 按实际改 unit 里的仓库路径和运行用户（默认 /opt/facial_palsy, 用户 fpai）
sudo cp deploy/vllm/systemd/fp-vllm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fp-vllm
sudo systemctl status fp-vllm
sudo journalctl -u fp-vllm -f
```

---

## 8. 验证：健康检查 / curl / 接 pipeline

### 8.1 内置 healthcheck.py

```bash
cd deploy/vllm

# 本机检查（默认 http://127.0.0.1:8000/v1，模型名 Qwen/Qwen4-35B-A3B）
python3 healthcheck.py

# 机器版输出、只看模型列表、长超时（冷启动）
python3 healthcheck.py --json
python3 healthcheck.py --skip-chat
python3 healthcheck.py --timeout 120

# 服务启用了 API key 时，用环境变量传，别写在命令行历史里
VLLM_API_KEY=*** python3 healthcheck.py
```

退出码：

| 码 | 含义 | 先查什么 |
|---|---|---|
| 0 | 通过 | — |
| 2 | 连接失败/超时 | 服务是否启动、端口、防火墙、base_url 是否带 `/v1` |
| 3 | `/v1/models` 异常 | 模型名是否匹配 `--served-model-name`、是否还在加载 |
| 4 | chat completion 异常 | 显存/OOM、模型结构、API key |

### 8.2 手工 curl

```bash
BASE=http://127.0.0.1:8000

# 存活
curl -fsS "$BASE/health"

# 模型列表
curl -fsS "$BASE/v1/models" | python3 -m json.tool

# 最小 chat completion
curl -fsS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Reply with one word: ok"}],
    "max_tokens": 8,
    "temperature": 0
  }' | python3 -m json.tool
```

### 8.3 接回本仓库 pipeline

```bash
cd <repo 根目录>
PYTHONPATH=src python -m fp.cli run \
  --video <video.mp4> \
  --out outputs/real \
  --vlm openai_compat \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen4-35B-A3B
```

> **已知接口缺口（P0）**：当前 `fp.cli` / `AppConfig` 没有暴露 API key 参数，
> 客户端默认发送 `Authorization: Bearer EMPTY`（`src/fp/vlm/client.py`）。
> 所以：
>
> - 现在**不要**在服务端启用 `--api-key`（否则客户端 401），用网络层限制访问；
> - 要启用 token，需要 T5/T7 范围给 CLI 加 `--api-key`（或让部署用 `VLLM_API_KEY=EMPTY`
>   临时对齐——但这是公开值，等于没有安全，**不推荐**）。
>
> 本文只记录这个缺口，不修改 T5/T7 的代码。

**验收标准**：`/v1/models` 与一次 chat completion 都 200；`healthcheck.py` 退出码 0；
pipeline 在 `openai_compat` 模式下能产出一个 `case.json`。

---

## 9. 网络与安全

**底线：8000 不能裸暴露公网。** 下面按「从简到严」列出做法。

### 9.1 防火墙 / 安全组（最低要求）

```bash
# Ubuntu ufw 示例：SSH 只给固定 IP，8000 只给业务方
sudo ufw default deny incoming
sudo ufw allow from <YOUR_IP> to any port 22 proto tcp
sudo ufw allow from <CLIENT_IP> to any port 8000 proto tcp   # 或干脆不开
sudo ufw enable
sudo ufw status verbose
```

云上对应「安全组/防火墙」：只放 22 和 8000，来源写具体 IP/CIDR，不要 `0.0.0.0/0`。

### 9.2 更推荐：只绑回环 + SSH 隧道

```bash
# 1) 服务只监听 127.0.0.1：Compose 把端口改成 "127.0.0.1:8000:8000"，
#    或 serve_qwen4.sh 加 --host 127.0.0.1
# 2) 本地建隧道
ssh -N -L 8000:127.0.0.1:8000 ubuntu@<GPU_HOST>
# 3) 本地照常用 http://127.0.0.1:8000/v1
```

这样 8000 完全不对公网开放，认证由 SSH 负责，是当前最省事也最安全的方案。

### 9.3 API key / 反向代理

- **API key**：`VLLM_API_KEY=... docker compose up -d`（或 `.env`）会加 `--api-key`，
  客户端需带 `Authorization: Bearer <key>`。注意 8.3 的缺口。
- **反向代理**：`deploy/vllm/nginx.conf.example` 给了 TLS + IP 白名单 + 限流示例；
  vLLM 只监听 127.0.0.1，外部只经 443。
- 生成 key：`openssl rand -hex 24`；只放 `.env`/secret manager，**不提交**。

### 9.4 数据与合规

- 当前只处理**测试视频**（需求 D8）；真实临床数据上云前必须完成伦理/DPA 评估。
- 日志/请求体可能含关键帧、prompt、病历上下文；临时机器用完销毁磁盘快照。
- 报告/输出不要回传姓名、病历号（与主项目去标识化要求一致）。
- 用完即停：`docker compose down`；不再需要时**关机/销毁实例**，别让 GPU 空转计费。

---

## 10. 常见问题排查

| 症状 | 可能原因 | 处理 |
|---|---|---|
| `CUDA out of memory` / `No available memory for the cache blocks` | `GPU_MEM_UTIL` 太高、`MAX_MODEL_LEN` 太大、显存被别的进程占 | 先 `nvidia-smi` 看占用；`GPU_MEM_UTIL=0.85`→`0.8`；`MAX_MODEL_LEN=16384`；多卡 `TP_SIZE=2`；换 FP8/4-bit |
| 启动很慢 / 一直 `starting` | 首次加载权重、编译 CUDA graph、下载分片 | 正常 5–20 分钟；`docker compose logs -f vllm` 看进度；healthcheck `start_period` 已放宽到 1200s |
| `Address already in use` / 端口占用 | 8000 被旧进程/别的服务占用 | `ss -ltnp \| grep :8000`、`lsof -i:8000`；`docker compose down`；或换 `PORT` |
| `Model path does not exist` / 目录是空的 | `MODEL_DIR` 写错、相对路径基准不对、没下完 | 用**绝对路径**；确认 `config.json` + `*.safetensors`；按 `06_model_download.md` 补下载 |
| `Permission denied` 读模型 | 权重属主/权限、SELinux、挂载只读 | `sudo chmod -R a+rX <model_dir>`；SELinux 加 `:z` 挂载；确认目录对容器内 root 可读 |
| `could not select device driver "nvidia"` | 没装 NVIDIA Container Toolkit 或没重启 docker | 重做第 5 节；`sudo systemctl restart docker`；`docker run --rm --gpus all ...` 验证 |
| `nvidia-smi` 报错 / 找不到 GPU | 驱动没装、实例非 GPU 型号、内核升级后驱动不匹配 | 云上换「GPU 优化镜像」或装对应驱动；确认实例规格；必要时重装驱动并重启 |
| 启动报 FP8/架构不支持 | 卡是 A100（8.0）或 Ada，Qwen4 vLLM 不在支持范围 | 换 H100/H200/B200；不要试图用 A100 省预算 |
| `does not support architecture` / 权重加载失败 | 镜像是 `:latest` 而不是 `:qwen4`；vLLM 版本太旧；缺 `--trust-remote-code` | 用 `vllm/vllm-openai:qwen4`；按官方 recipe 加 `--trust-remote-code` 等参数 |
| 启动时 host RAM OOM | N-gram table 需要 ~20.5GB host memory | 实例 RAM ≥64GB；确认不是只看了 GPU 显存 |
| chat 返回 401 | 服务端开了 `--api-key`，客户端没带/带错 | 当前 CLI 缺口见 8.3：先关服务端 key，用网络限制；或给 CLI 补 `--api-key` |
| healthcheck 返回 2/3 | base_url 错（少了 `/v1`）、服务没起、防火墙 | 对照 8.2 curl；`/health` 不带 `/v1`，API 带 `/v1` |
| 容器反复重启 | OOM、权重损坏、`shm`/`ipc` 配置 | `docker compose logs --tail=200 vllm`；确认 `ipc: host`；按 OOM 处理 |
| 下载慢/中断 | HF 网络、镜像源、gated 模型 | 按 `06_model_download.md` 的镜像/断点续传；设置 `HF_TOKEN`（gated 模型） |

---

## 11. 运维要点

```bash
# 日志
docker compose logs -f vllm
tail -f logs/vllm.log                 # 裸机脚本
journalctl -u fp-vllm -f              # systemd

# 状态 / 资源
docker compose ps
nvidia-smi
docker stats fp-vllm

# 重启（改配置/换模型后）
docker compose down && docker compose up -d
sudo systemctl restart fp-vllm

# 停止（停止计费；数据盘是否继续计费看云厂商）
docker compose down
sudo systemctl stop fp-vllm
```

- Qwen4 用 `vllm/vllm-openai:qwen4`；生产可固定到该 tag 的 digest，升级前在测试机验证。
  不要用 `latest`（可能没有 `qwen4_moe` 支持）。
- 监控：`/health` 可用性、首 token 延迟、GPU 利用率/显存、错误率。
- 每次变更记录：镜像 tag、vLLM 版本、模型变体、量化方式、启动参数、硬件型号。

---

## 12. 验收 checklist（拿到 GPU 后逐项打勾）

- [ ] `nvidia-smi` 正常，驱动 ≥ 535（推荐 550+），实例是独占 GPU
- [ ] Docker + NVIDIA Container Toolkit 可用（`docker run --gpus all ... nvidia-smi` 成功）
- [ ] 权重下载完整：`config.json` + 分片 + tokenizer，大小符合所选变体
- [ ] `docker compose config` 无报错；`.env` 未被提交
- [ ] `docker compose up -d` 后容器到 `healthy`；日志出现 `Application startup complete`
- [ ] `python3 healthcheck.py` 退出码 0（`/v1/models` + chat completion 都通过）
- [ ] 手工 curl `/v1/models`、`/v1/chat/completions` 都 200
- [ ] 安全组只开 22（限 IP），8000 未裸暴露公网 / 走隧道或反代
- [ ] `python -m fp.cli run --vlm openai_compat ...` 能产出 `case.json`
- [ ] 记录机器规格、镜像/vLLM 版本、参数、耗时；用完停机

---

## 13. 限制与未验证事项（务必如实转述）

1. **没有真实云资源**：本文没有在云上执行过；也没有真实 GPU，**vLLM 真实启动、显存占用、
   首 token 延迟、Qwen4 模型的 vLLM 支持情况都未实测**。
2. **模型标识**：`Qwen/Qwen4-35B-A3B` 是项目约定的 served name；实际 HF repo id/权重
   变体以 `06_model_download.md` 和模型卡为准，部署前先 `--dry-run` + 启动日志核对。
3. **成本无数字**：第 3 节是询价模板；任何具体价格都必须现场查，本文不提供。
4. **本机验证能力有限**：当前环境无 Docker、无 GPU；Git Bash / WSL 在沙箱内无法启动
   （`couldn't create signal pipe`），因此 **`bash -n` 未能执行**。已做的是：
   `python healthcheck.py --help`、healthcheck 对本地 stub 服务的 11 个用例、
   compose 的 YAML 解析、`serve_qwen4.sh` 的静态结构检查（块配平/引号/要求片段），
   **都不是运行时验证**。到真实机器后请先跑 `bash -n` 和 `--dry-run`。
5. **API key 链路缺口**：见 8.3，需要 T5/T7 补客户端参数；当前推荐网络层隔离。
6. **量化效果/质量未验证**：FP8、4-bit 对量表评分的影响需要后续用 2 条视频做一致性检查
   （与主项目 P0/P1 计划一致）。
