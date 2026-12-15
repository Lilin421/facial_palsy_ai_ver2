# deploy/vllm — Qwen4-35B-A3B 自托管部署包

面向「拿到云 GPU 后照着跑」的 provider-agnostic 部署包。**本目录不包含任何
云账号、密钥或权重**；完整操作手册见 [`docs/07_cloud_gpu.md`](../../docs/07_cloud_gpu.md)，
模型下载见 [`docs/06_model_download.md`](../../docs/06_model_download.md)。

## 文件

| 文件 | 用途 |
|---|---|
| `docker-compose.yml` | 推荐路径：`vllm/vllm-openai:qwen4` 起 OpenAI-compatible 服务，挂载模型、GPU 预留、健康检查；已带 Qwen4 官方 recipe 参数 |
| `serve_qwen4.sh` | 非 Docker：裸机/云主机直接用 vLLM 启动；检查显卡/模型/端口，支持 FP8，日志到 `logs/vllm.log` |
| `healthcheck.py` | 检查 `/v1/models` + 一次 chat completion；退出码区分连接/模型/推理失败 |
| `systemd/fp-vllm.service` | 生产常驻示例（EnvironmentFile 注入配置，不写死密钥） |
| `.env.example` | 配置模板；复制为 `.env` 后填写（不要提交） |
| `nginx.conf.example` | TLS 反向代理 + IP 白名单 + 限流示例，避免裸暴露 8000 |

## 最短路径

```bash
# 0) 先确认驱动/GPU（云主机需装 NVIDIA 驱动 + NVIDIA Container Toolkit）
nvidia-smi

# 1) 配置（不要提交 .env）
cd deploy/vllm
cp .env.example .env
# 编辑 .env：MODEL_DIR / PORT，按需 VLLM_API_KEY

# 2) 启动
docker compose up -d
docker compose logs -f vllm        # 首次加载模型通常 5–20 分钟

# 3) 健康检查与冒烟
python3 healthcheck.py
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with one word: ok"}],"max_tokens":8,"temperature":0}'

# 4) 接 pipeline（仓库根目录）
python -m fp.cli run --video <video> --out outputs/real \
  --vlm openai_compat --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen4-35B-A3B
```

裸机（无 Docker）：

```bash
cd deploy/vllm
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh --dry-run   # 只检查
MODEL_DIR=/data/models/Qwen4-35B-A3B-FP8 ./serve_qwen4.sh            # 前台启动
```

## 约定

- 容器内模型路径固定 `/models/Qwen4-35B-A3B`，served name 固定
  `Qwen/Qwen4-35B-A3B`（与 `src/fp/core/config.py` 默认值一致）。
- **必须用 Hopper（H100/H200）或 Blackwell**；A100/Ada 不在 Qwen4 day-0 支持范围。
- **host RAM ≥64GB**：20.5GB N-gram table 放 host memory。
- 镜像必须用 `vllm/vllm-openai:qwen4`，不要用 `:latest`；启动参数已包含
  `--trust-remote-code --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
  --speculative-config '{"method":"mtp",...}' --engram-config '{"cpu_offload": true}'`。
- 端口默认 8000；`PORT` / `TP_SIZE` / `GPU_COUNT` / `GPU_MEM_UTIL` /
  `MAX_MODEL_LEN` 均可通过环境变量覆盖。
- 安全底线：**不要**把 8000 裸暴露公网。只开 SSH + 8000（最好只绑
  `127.0.0.1`），至少加 token / 反向代理 / IP 白名单。
- 本包不实际连接任何云、不下载模型、不含密钥。
