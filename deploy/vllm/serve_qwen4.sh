#!/usr/bin/env bash
# =============================================================================
# serve_qwen4.sh — 不用 Docker 直接启动 Qwen4-35B-A3B 的 vLLM OpenAI 服务
# =============================================================================
# 适用：云 GPU 主机（Ubuntu）已装好 NVIDIA 驱动 + Python + vLLM，权重已下载到
#       models/Qwen4-35B-A3B（下载见 docs/06_model_download.md）。
#
# 常用：
#   ./serve_qwen4.sh --dry-run                 # 只做环境检查并打印参数
#   ./serve_qwen4.sh                           # 前台启动，日志追加到 logs/vllm.log
#   ./serve_qwen4.sh --fp8 --port 8001         # H100/Ada 在线 FP8 量化
#   TP_SIZE=2 MODEL_DIR=/data/models/Qwen4-35B-A3B ./serve_qwen4.sh
#
# 所有配置都可用环境变量覆盖（见 --help），脚本不写死任何密钥。
# 生产常驻请用 systemd/fp-vllm.service，而不是 nohup。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

# ------------------------------- 默认配置 -----------------------------------
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/models/Qwen4-35B-A3B-FP8}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
DTYPE="${DTYPE:-auto}"
# Qwen4 官方 recipe 要求；不开 Rust frontend 可能启动失败或性能很差。
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
QUANTIZATION="${QUANTIZATION:-}"          # 留空 = 由 vLLM 根据权重自动判断
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/vllm.log}"
# 密钥只从环境变量读取；兼容 API_KEY 与 VLLM_API_KEY 两个名字。
API_KEY="${API_KEY:-${VLLM_API_KEY:-}}"
VLLM_BIN="${VLLM_BIN:-}"                  # 可选：指定 vLLM 可执行文件路径
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"    # 可选：追加原始参数，如 "--max-num-seqs 32"

DRY_RUN=0
FP8=0

# ------------------------------- 帮助 ---------------------------------------
usage() {
  cat <<'EOF'
用法: serve_qwen4.sh [选项]

选项:
  --model-dir PATH      模型目录（默认 $MODEL_DIR 或 <repo>/models/Qwen4-35B-A3B）
  --port PORT           监听端口（默认 8000）
  --host HOST           监听地址（默认 0.0.0.0）
  --tp-size N           tensor parallel 卡数（默认 1）
  --gpu-mem-util F      显存占用比例（默认 0.9）
  --max-model-len N     最大上下文长度（默认 32768）
  --fp8                 对 BF16 权重做在线 FP8 量化（需 Hopper/Ada）；
                       如果模型目录已经是 *-FP8 checkpoint，不要加这个参数
  --quantization METHOD 显式指定量化方式（fp8/awq/gptq/bitsandbytes…）
  --log-file PATH       日志文件（默认 <repo>/logs/vllm.log）
  --dry-run             只检查环境并打印启动参数，不真正启动
  -h, --help            显示本帮助

环境变量: MODEL_DIR MODEL_NAME HOST PORT TP_SIZE GPU_MEM_UTIL MAX_MODEL_LEN
          DTYPE QUANTIZATION LOG_DIR LOG_FILE API_KEY VLLM_API_KEY
          VLLM_BIN EXTRA_VLLM_ARGS

示例:
  ./serve_qwen4.sh --dry-run
  ./serve_qwen4.sh --fp8 --max-model-len 65536
  TP_SIZE=2 GPU_MEM_UTIL=0.92 MODEL_DIR=/data/models/Qwen4-35B-A3B ./serve_qwen4.sh
EOF
}

log_info() { printf '[serve] %s\n' "$*" >&2; }
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

# ------------------------------- 参数解析 -----------------------------------
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --model-dir) MODEL_DIR="${2:?--model-dir 需要参数}"; shift 2 ;;
    --port) PORT="${2:?--port 需要参数}"; shift 2 ;;
    --host) HOST="${2:?--host 需要参数}"; shift 2 ;;
    --tp-size) TP_SIZE="${2:?--tp-size 需要参数}"; shift 2 ;;
    --gpu-mem-util) GPU_MEM_UTIL="${2:?--gpu-mem-util 需要参数}"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="${2:?--max-model-len 需要参数}"; shift 2 ;;
    --fp8) FP8=1; shift ;;
    --quantization) QUANTIZATION="${2:?--quantization 需要参数}"; shift 2 ;;
    --log-file) LOG_FILE="${2:?--log-file 需要参数}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; break ;;
    *) fail "未知参数: $1（用 --help 查看用法）" ;;
  esac
done

if ((FP8)); then
  if [[ -n "${QUANTIZATION}" && "${QUANTIZATION}" != "fp8" ]]; then
    fail "--fp8 与 --quantization ${QUANTIZATION} 冲突，只保留一个"
  fi
  QUANTIZATION="fp8"
fi

# ------------------------------- 环境检查 -----------------------------------
log_info "仓库根目录: ${REPO_ROOT}"

command -v nvidia-smi >/dev/null 2>&1 \
  || fail "找不到 nvidia-smi：请先安装 NVIDIA 驱动（云主机通常需自装或选 GPU 镜像）。见 docs/07_cloud_gpu.md 故障排查。"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || fail "nvidia-smi 执行失败：驱动异常或容器内未透传 GPU。"

GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
[[ "${GPU_COUNT}" =~ ^[0-9]+$ ]] || fail "无法解析 GPU 数量: ${GPU_COUNT}"
log_info "检测到 ${GPU_COUNT} 张 GPU；TP_SIZE=${TP_SIZE}"
if (( TP_SIZE > GPU_COUNT )); then
  fail "TP_SIZE=${TP_SIZE} 大于可见 GPU 数 ${GPU_COUNT}；减少 --tp-size 或设置 CUDA_VISIBLE_DEVICES。"
fi

# Qwen4 的 vLLM day-0 支持 Hopper(9.0)/Blackwell(10.x)；A100(8.0)/Ada(8.9) 不在支持范围。
GPU_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
if [[ -n "${GPU_CAPS}" ]]; then
  MIN_CAP="$(printf '%s\n' "${GPU_CAPS}" | sort -n | head -n1 | tr -d ' ')"
  if awk -v cap="${MIN_CAP}" 'BEGIN { exit !(cap + 0 >= 9.0) }'; then
    log_info "GPU 算力 ${MIN_CAP}：满足 Qwen4/Hopper 要求"
  else
    fail "Qwen4 vLLM 需要 Hopper(9.0)/Blackwell(10.x)，当前最低算力 ${MIN_CAP}；A100/Ada 不在 day-0 支持范围。"
  fi
fi

# N-gram table 约 20.5GB 放 host memory；RAM 太小会 OOM。
if [[ -r /proc/meminfo ]]; then
  MEM_GB="$(awk '/MemTotal/ { printf "%d", $2/1024/1024 }' /proc/meminfo)"
  if [[ -n "${MEM_GB}" ]] && (( MEM_GB < 48 )); then
    fail "host RAM 只有 ${MEM_GB}GB；Qwen4 需要至少 ~48GB（建议 64–96GB）放 N-gram table。"
  fi
  log_info "host RAM: ${MEM_GB}GB"
fi

# FP8 需要 Hopper (9.0) / Ada (8.9) 及以上；A100 是 8.0，不支持。
if [[ "${QUANTIZATION}" == "fp8" ]]; then
  GPU_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
  if [[ -z "${GPU_CAPS}" ]]; then
    log_info "警告: 当前 nvidia-smi 不支持查询 compute_cap，跳过 FP8 兼容性检查。"
  else
    MIN_CAP="$(printf '%s\n' "${GPU_CAPS}" | sort -n | head -n1 | tr -d ' ')"
    if ! awk -v cap="${MIN_CAP}" 'BEGIN { exit !(cap + 0 >= 8.9) }'; then
      fail "FP8 需要 Hopper(9.0)/Ada(8.9) 及以上，当前最低算力为 ${MIN_CAP}（A100 为 8.0，不支持 FP8；请改用量化权重或 2 卡 BF16）。"
    fi
    log_info "FP8 兼容性检查通过（最低算力 ${MIN_CAP}）"
  fi
fi

# 模型目录/关键文件检查
[[ -d "${MODEL_DIR}" ]] \
  || fail "模型目录不存在: ${MODEL_DIR}（先按 docs/06_model_download.md 下载，或设置 MODEL_DIR）"
[[ -f "${MODEL_DIR}/config.json" ]] \
  || fail "模型目录缺少 config.json: ${MODEL_DIR}（下载不完整或路径指向了错误的目录）"

# tokenizer 文件因模型族而异：有其一即可，缺失时给出警告而不是直接退出。
if [[ ! -f "${MODEL_DIR}/tokenizer.json" \
   && ! -f "${MODEL_DIR}/tokenizer_config.json" \
   && ! -f "${MODEL_DIR}/vocab.json" ]]; then
  log_info "警告: 模型目录下未找到 tokenizer.json/tokenizer_config.json/vocab.json，请确认下载完整。"
fi

if ! compgen -G "${MODEL_DIR}/*.safetensors" >/dev/null 2>&1 \
   && ! compgen -G "${MODEL_DIR}/*.bin" >/dev/null 2>&1; then
  log_info "警告: 模型目录下未找到 *.safetensors / *.bin 权重文件，启动可能失败。"
fi

# Python / vLLM 可用性
command -v python3 >/dev/null 2>&1 \
  || fail "找不到 python3：非 Docker 方式需要本机 Python ≥3.9 并安装 vLLM。"
if [[ -z "${VLLM_BIN}" ]]; then
  VLLM_VERSION="$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
  [[ -n "${VLLM_VERSION}" ]] \
    || fail "python3 无法 import vllm。请安装：pip install vllm（固定版本更稳），或设置 VLLM_BIN。"
  log_info "vLLM 版本: ${VLLM_VERSION}"
fi

# 端口占用检查（用 Python 做 TCP 探测，避免依赖 ss/lsof）
if python3 - "${PORT}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(0.5)
    sys.exit(0 if sock.connect_ex(("127.0.0.1", port)) == 0 else 1)
PY
then
  fail "端口 ${PORT} 已被占用；换 --port，或先停止占用进程（ss -ltnp | grep :${PORT}）。"
fi

# 磁盘空间粗检（权重通常 20–70GB，剩余空间不足会导致加载/离线量化失败）
AVAIL_GB="$(df -Pk "${MODEL_DIR}" 2>/dev/null | awk 'NR==2 { printf "%d", $4 / 1024 / 1024 }' || true)"
if [[ -n "${AVAIL_GB}" ]] && (( AVAIL_GB < 5 )); then
  log_info "警告: ${MODEL_DIR} 所在磁盘剩余约 ${AVAIL_GB}GB，可能不足以支撑运行期缓存。"
fi

# ------------------------------- 组装命令 -----------------------------------
CMD=()
if [[ -n "${VLLM_BIN}" ]]; then
  CMD=("${VLLM_BIN}")
else
  CMD=(python3 -m vllm.entrypoints.openai.api_server)
fi

CMD+=(--model "${MODEL_DIR}")
CMD+=(--served-model-name "${MODEL_NAME}")
CMD+=(--host "${HOST}")
CMD+=(--port "${PORT}")
CMD+=(--trust-remote-code)
CMD+=(--enable-prefix-caching)
CMD+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
CMD+=(--max-model-len "${MAX_MODEL_LEN}")
CMD+=(--tensor-parallel-size "${TP_SIZE}")

# Qwen4 official recipe flags (FP8 checkpoint, Hopper/Blackwell).
CMD+=(--kv-cache-dtype nvfp4)
CMD+=(--attention-config.indexer_kv_dtype fp8)
CMD+=(--disable-flashinfer-autotune)
CMD+=(--enable-auto-tool-choice)
CMD+=(--tool-call-parser qwen4)
CMD+=(--reasoning-parser qwen4)
CMD+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
CMD+=(--engram-config '{"cpu_offload": true}')

if [[ -n "${DTYPE}" && "${DTYPE}" != "auto" ]]; then
  CMD+=(--dtype "${DTYPE}")
fi

if [[ -n "${QUANTIZATION}" ]]; then
  CMD+=(--quantization "${QUANTIZATION}")
fi
if [[ -n "${API_KEY}" ]]; then
  CMD+=(--api-key "${API_KEY}")
fi
if [[ -n "${EXTRA_VLLM_ARGS}" ]]; then
  # shellcheck disable=SC2206  # 有意按空白拆分用户提供的额外参数；关闭 glob 防止 *.json 被展开
  set -f
  EXTRA_ARGS=(${EXTRA_VLLM_ARGS})
  set +f
  CMD+=("${EXTRA_ARGS[@]}")
fi

# 打印参数（API key 一律不落屏、不落日志）
if [[ -n "${API_KEY}" ]]; then
  API_KEY_DISPLAY="***（已设置，通过环境变量注入）"
else
  API_KEY_DISPLAY="(未设置：服务无鉴权，务必用防火墙/SSH 隧道/反向代理限制访问)"
fi

if [[ "${HOST}" == "0.0.0.0" ]]; then
  ACCESS_HINT="0.0.0.0 表示监听所有网卡；公网可访问前请确认防火墙只放行 8000/SSH。"
else
  ACCESS_HINT="仅监听 ${HOST}。"
fi

log_info "==================== 启动配置 ===================="
log_info "MODEL_DIR       = ${MODEL_DIR}"
log_info "MODEL_NAME      = ${MODEL_NAME}"
log_info "HOST:PORT       = ${HOST}:${PORT}"
log_info "TP_SIZE         = ${TP_SIZE}"
log_info "GPU_MEM_UTIL    = ${GPU_MEM_UTIL}"
log_info "MAX_MODEL_LEN   = ${MAX_MODEL_LEN}"
log_info "DTYPE           = ${DTYPE}"
log_info "QUANTIZATION    = ${QUANTIZATION:-auto}"
log_info "API_KEY         = ${API_KEY_DISPLAY}"
log_info "日志            = ${LOG_FILE}"
log_info "${ACCESS_HINT}"
log_info "OpenAI base_url = http://127.0.0.1:${PORT}/v1（本机；外部用 http://<GPU_HOST>:${PORT}/v1，需放行端口）"
log_info "健康检查        = curl -fsS http://127.0.0.1:${PORT}/health"
log_info "模型列表        = curl -fsS http://127.0.0.1:${PORT}/v1/models"
log_info "================================================="

if ((DRY_RUN)); then
  log_info "--dry-run 模式：环境检查通过，不启动服务。"
  exit 0
fi

# ------------------------------- 启动 ---------------------------------------
mkdir -p "$(dirname -- "${LOG_FILE}")"

# 同时输出到终端和日志（Git Bash/云主机均可）；exec 后由 tee 持续写日志。
log_info "启动 vLLM；按 Ctrl+C 停止。日志: ${LOG_FILE}"
# shellcheck disable=SC2317
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "===== $(date -Is) starting vLLM (model=${MODEL_DIR}, port=${PORT}) ====="
exec "${CMD[@]}"
