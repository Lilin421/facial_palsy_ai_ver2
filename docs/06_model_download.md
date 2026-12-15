# Qwen4-35B-A3B 模型下载与部署准备（T8）

**状态**：脚本/清单/文档已就绪；**尚未下载任何权重**。
**适用**：P0 smoke test 的自托管 vLLM（`--vlm openai_compat`）；mock 模式不需要本文件。

> **当前这台 Windows 机器没有外网，也没有 NVIDIA GPU**：HF / HF-mirror / ModelScope 都连不上。
> 因此本任务的交付物是 **可移植的下载脚本 + 模型清单 + 操作文档**，实际下载在**有网络的
> Linux 云 GPU**（推荐）或一台有网、有足够磁盘的机器上执行。本文档里所有体积都是**估算**，
> 不是实测值。

---

## 1. 交付物与职责

| 文件 | 作用 |
|---|---|
| `scripts/download_qwen4.py` | 封装 `huggingface_hub.snapshot_download`：参数解析、`--dry-run`、磁盘检查、endpoint 设置、下载后校验 |
| `deploy/model/model_manifest.json` | 唯一事实来源：repo、license、BF16/FP8/4-bit 体积估算、最小 GPU 建议、必需文件、校验方式 |
| `tests/test_model_download.py` | 47 个 `unittest` 用例，**不联网**，覆盖 dry-run / 参数 / 磁盘 / manifest / 假 hub 下载路径 |
| `docs/06_model_download.md` | 本文档 |

脚本**不接受也不记录 token**：认证走 `hf auth login` 缓存或 `HF_TOKEN` 环境变量，
脚本里没有 token 字段，也不会把它写进日志或文件。

---

## 2. 快速开始（任何机器都能跑，不联网）

在仓库根目录：

```powershell
python scripts/download_qwen4.py --dry-run
```

本机实测输出（节选，2026-12-08，Windows / 无 GPU / 无外网）：

```text
========================================================================
Qwen4 model download - DRY RUN (no network, nothing is downloaded)
========================================================================
  repo          : Qwen/Qwen4-35B-A3B
  revision      : <default branch> (pin a commit sha for reproducibility)
  local dir     : C:\Users\<user>\Desktop\实习\facial_palsy\models\Qwen4-35B-A3B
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

`--dry-run` 的行为约定：

- **不联网、不 import `huggingface_hub`**（所以离线机器没装这个包也能跑）；
- **不创建目标目录**；
- 打印 repo / 目标目录 / 预计大小（从 manifest 读取）/ 当前可用空间 / 将执行的命令；
- 磁盘不够时只打印 `FAIL` 和 `NOTE`，仍然 **exit 0**（因为真实下载还没发生）。

退出码约定：

| 退出码 | 含义 |
|---|---|
| 0 | 成功（dry-run 或真实下载 + 校验通过） |
| 1 | 下载失败或下载后校验缺必需文件（stderr 有下一步提示） |
| 2 | 用法/manifest 错误（manifest 不存在、JSON 坏、repo 不在清单里） |
| 3 | 磁盘空间不足，**未开始下载** |
| 130 | Ctrl-C 中断（重跑同一命令即可断点续传） |

测试：

```powershell
python -m unittest discover -s tests -p "test_model_download.py" -v
# Ran 47 tests ... OK（本机实测）
```

---

## 3. Linux 云 GPU 推荐流程

### 3.1 选机器与磁盘

- **BF16** 需要 ~70–80 GB 权重 + 余量 → 至少 **200 GB** 数据盘；用 `--local-dir` 指到数据盘，
  不要用系统盘。
- **FP8** ~35–40 GB → 100 GB 盘够。
- 数据盘文件系统用 ext4/xfs 即可；**不要**把权重放 `/tmp`（很多云主机 `/tmp` 是内存盘或小分区）。
- 目录建议：`/data/models/Qwen4-35B-A3B`（独立于代码仓库）。

### 3.2 安装依赖

```bash
python -m pip install "huggingface_hub>=0.26"
# 可选：多线程加速（也需要 C 库支持）
# python -m pip install hf_xfer
```

### 3.3 认证（绝不把 token 写进脚本）

```bash
# 方式 A：交互登录，凭据缓存在 ~/.cache/huggingface
hf auth login

# 方式 B：环境变量（CI / 临时机器）
export HF_TOKEN=hf_xxx    # 只放在 shell 会话里，不要 echo、不要进 git
```

> `Qwen/Qwen4-35B-A3B` 是 Apache-2.0 开放权重，通常不需要审批；如果换成 gated repo，
> 需要先用同一账号在模型页接受 license，否则会 403。

### 3.4 选镜像（外网慢/被墙时）

脚本的 `--endpoint` 会**在调用 `snapshot_download` 前**设置 `HF_ENDPOINT`，
也可以手动 export：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

| `--endpoint` 取值 | 实际 URL |
|---|---|
| `huggingface` | `https://huggingface.co` |
| `hf-mirror` | `https://hf-mirror.com` |
| 任意 URL | 原样使用（自建镜像/企业代理） |

注意 ModelScope 不是兼容的 HF endpoint，不能直接用 `HF_ENDPOINT` 指过去；
实在只能走 ModelScope 时，用 ModelScope 自己的 SDK 下载后再把目录交给 vLLM。

### 3.5 先 dry-run，再真跑

```bash
cd /path/to/facial_palsy
python scripts/download_qwen4.py --dry-run \
  --local-dir /data/models/Qwen4-35B-A3B \
  --endpoint hf-mirror

# 没问题再真跑（先开 tmux，避免 SSH 断开中断下载）
tmux new -s qwen4
# —— 在 tmux 会话里执行下面这条 ——

python scripts/download_qwen4.py \
  --repo Qwen/Qwen4-35B-A3B \
  --local-dir /data/models/Qwen4-35B-A3B \
  --endpoint hf-mirror \
  --revision <commit_sha> \
  --max-workers 8
```

`--revision` 建议钉一个 commit sha（可复现；项目要求记录模型版本）。
`--include` 默认取 manifest 的 `download_include`，即：
`config.json`、`generation_config.json`、`tokenizer*`、`chat_template.jinja`、
`preprocessor_config.json`、`video_preprocessor_config.json`、`*.safetensors`、
`*.safetensors.index.json`。

> 如果 manifest 里的文件名和真实 repo 不一致，真跑的 stderr 会列出
> `missing required` / `missing optional`；按真实文件列表修一次 manifest 即可（见第 7 节）。

### 3.6 断点续传

`huggingface_hub` 的机制：未完成的文件保留为 `*.incomplete`，重跑同一条命令会从断点继续。
所以：

- 网络断了 **直接重跑同一条命令**，不要删目录；
- 想校验“有没有下完”，看下载结束时的 `downloaded files` / `total size` / `verification : OK`；
- 只有确定快照坏了才 `rm -rf` 目标目录重来。

### 3.7 下载后校验

脚本已经自动检查必需文件（`config.json` / `generation_config.json` / `tokenizer*` /
`*.safetensors.index.json`）。再补人工检查：

```bash
cd /data/models/Qwen4-35B-A3B
ls -lh
du -sh .

# 1) index 里列出的每个 shard 都要存在
python - <<'PY'
import json, pathlib
d = pathlib.Path(".")
for idx in d.glob("*.safetensors.index.json"):
    weight_map = json.loads(idx.read_text())["weight_map"]
    shards = sorted(set(weight_map.values()))
    missing = [s for s in shards if not (d / s).is_file()]
    print(idx.name, "shards:", len(shards), "missing:", missing)
PY

# 2) config / tokenizer / generation_config 是合法 JSON
python - <<'PY'
import json, pathlib
for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
    p = pathlib.Path(name)
    print(name, "OK" if p.is_file() else "MISSING")
    if p.is_file():
        json.loads(p.read_text())
PY

# 3) 记录 sha256（写回 manifest / lockfile）
sha256sum config.json tokenizer_config.json *.safetensors.index.json
```

`safetensors` 文件本身的完整性：`huggingface_hub` 下载 LFS 文件时按 repo 的 sha256 校验；
如需二次确认，用 `safetensors` 库的 `safe_open` 逐个打开，或对比 `sha256sum` 与
HF API 返回的 `lfs.oid`。

### 3.8 交给 vLLM（示例，参数以实际 vLLM 版本为准）

```bash
vllm serve /data/models/Qwen4-35B-A3B \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"video": 1, "image": 4}'
```

- 1M context 是模型上限，**不是**部署建议；视频 KV cache 很吃显存，先从 32k 左右起调；
- 服务起来后，把 `src/fp/core/config.py` 的 `vlm_mode` 改成 `openai_compat`、
  `vlm_base_url` 指到 `http://<host>:8000/v1`、`vlm_model` 用 `--served-model-name` 的值。
- 项目文档要求记录：模型 ID、量化方式、prompt 版本、推理参数（FR-09）。

---

## 4. Windows 本地流程（有网、有磁盘的机器）

**不建议**把 70 GB+ 的权重放 C 盘（系统盘），也不建议放在 OneDrive / 同步目录里。
推荐 D: 或外接 NVMe 数据盘：`D:\models\Qwen4-35B-A3B`。

```powershell
# 1) 装依赖（有网）
py -m pip install "huggingface_hub>=0.26"

# 2) 认证
hf auth login

# 3) 镜像（可选）
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 4) 先 dry-run 看空间，再真跑
python scripts/download_qwen4.py --dry-run --local-dir "D:\models\Qwen4-35B-A3B"
python scripts/download_qwen4.py --local-dir "D:\models\Qwen4-35B-A3B" `
  --revision <commit_sha>
```

Windows 注意点：

1. **空间**：BF16 至少留 200 GB；FP8 至少 100 GB。可用 `Get-PSDrive D` 看剩余空间
   （dry-run 会自动检查目标盘）。
2. **长路径**：`*.safetensors` 文件名不长，但缓存路径可能超 260 字符。建议开启长路径支持
   （管理员 PowerShell）：
   ```powershell
   Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' `
     -Name LongPathsEnabled -Value 1
   ```
3. **杀毒/Defender**：几十 GB 的多线程写入容易被实时扫描拖慢，可把目标目录加入排除项。
4. **C 盘缓存**：`huggingface_hub` 另有一份缓存（默认 `%USERPROFILE%\.cache\huggingface`）。
   用 `--local-dir` 时权重落在目标目录，但缓存元数据仍在 C 盘；如果 C 盘紧张，设
   `$env:HF_HOME = "D:\hf-cache"`。
5. 下载中断同样直接重跑命令即可续传。
6. 本机（无 GPU）**可以下载，但不能推理**；推理要去云 GPU 或用 mock。

---

## 5. 只下载推理必需的文件，不要 `.git`

- `snapshot_download` **不会**下载 repo 的 `.git`；`--include` 白名单也排除了
  README / 示例图 / eval 脚本。**不要**用 `git clone` + `git lfs pull` 拿权重
  （慢、双倍磁盘、容易留 `.git/lfs` 临时文件）。
- 推理必需：`config.json`、`generation_config.json`、tokenizer 相关文件、
  `preprocessor_config.json` / `video_preprocessor_config.json`（视频输入用）、
  `*.safetensors` + `*.safetensors.index.json`。
- **不要提交权重**：本仓库目前还没有 `.git` / `.gitignore`（尚未初始化）。一旦 `git init`，
  第一件事是加：
  ```text
  models/
  *.safetensors
  *.incomplete
  ```
  权重只放数据盘，manifest 才是进仓库的东西。

---

## 6. 精度选择：BF16 / FP8 / 4-bit

| 变体 | repo | 估算体积 | 最小 GPU（估算） | 说明 |
|---|---|---|---|---|
| BF16 | `Qwen/Qwen4-35B-A3B` | ~70–80 GB | 80 GB（H100/A100） | 精度基准；单卡偏紧，长视频要 tensor parallel |
| FP8 | `Qwen/Qwen4-35B-A3B-FP8` | ~35–40 GB | 48 GB（80 GB 更稳） | 需要 Hopper/Ada 类 FP8 支持 |
| 4-bit | 无确认的公开 repo（需自行量化） | ~18–25 GB | 32 GB（24 GB 很紧） | 质量对临床评分**未验证**，必须和 BF16 在 2 条 smoke 视频上 A/B |

所有体积都是 `35B × 每参数字节数 + 视觉编码器/索引开销` 的**估算**，manifest 里
`size_is_estimate: true`；首次真实下载后请把实测值写回。
GPU 建议同样是估算：视频输入时 **KV cache 才是瓶颈**，先小 `max_model_len` 跑通再放大。
（`03_requirements_v0.3.md` 引用的第三方 4-bit 21–25 GB 组合与本表范围一致，但同样未经本机实测。）

---

## 7. 常见错误

| 现象 | 原因 / 处理 |
|---|---|
| `401 Unauthorized` | 没登录。`hf auth login` 或设 `HF_TOKEN`。**不要把 token 写进脚本/命令历史** |
| `403 Forbidden` / gated | repo 需要先接受 license（用同一账号打开模型页点同意），或 token 无权限 |
| `No space left on device` / `Disk full` | 磁盘不足。先 `--dry-run` 看 `disk required`，换 `--local-dir` 到大盘；脚本在真跑前就会拦（exit 3） |
| `404` / `Repository Not Found` | `--repo` / `--revision` 拼错，或镜像上没有这个 repo |
| 镜像相关 SSL / 连接错误 | 确认 `HF_ENDPOINT` 正确（`hf-mirror` 会展开成 URL）；公司代理需设 `HTTPS_PROXY`；证书问题可 `REQUESTS_CA_BUNDLE` |
| Xet 相关报错（`Xet Storage`、CAS） | 部分镜像不支持 Xet。设 `HF_HUB_DISABLE_XET=1` 后重跑（会退回普通 HTTP 下载，慢一点） |
| 下载卡住 / 超时 | 设 `HF_HUB_DOWNLOAD_TIMEOUT=60`；重跑即续传；或用 `--max-workers` 调小避免被限流 |
| 下完了但 `verification` 报缺文件 | repo 实际文件列表与 manifest 不一致：对比 repo 文件页，更新 `deploy/model/model_manifest.json` 的 `required_files` / `download_include` |
| 下载后 vLLM 报 config 错 | 先用第 3.7 节脚本检查 JSON；确认下的是 `safetensors` 权重而不是 GGUF/ONNX（`--include` 已排除） |
| 中文路径导致控制台 `UnicodeEncodeError` | 脚本会把 stdout/stderr 重配为 UTF-8 + `backslashreplace`，不会再崩；只是路径显示可能带转义 |

---

## 8. 下载后要写回的记录（可复现性）

`deploy/model/model_manifest.json` 里已预留 `verification.record_after_download` 清单。首次
真实下载后应补充：

- `repo_id`、`revision`（commit sha）、variant、**实测**总大小、文件数；
- `config.json` / tokenizer / `*.safetensors.index.json` / `*.safetensors` 的 sha256；
- 首次成功 serve 的 GPU 型号、驱动、CUDA、vLLM 版本；
- 把 `size_is_estimate` 改成 `false`（或新增 `measured_size_gb` 字段），保留估算值作参考。

## 9. 本机已完成的验证（无外网、无 GPU）

```text
python scripts/download_qwen4.py --dry-run
→ 打印完整计划，exit 0；确认未创建 models/ 目录、未 import huggingface_hub

python -m unittest discover -s tests -p "test_model_download.py" -v
→ Ran 47 tests ... OK（0.16s，全离线，用假 huggingface_hub 模块验证下载参数/错误分支）
```

**限制**：真实下载、真实镜像、真实 vLLM 启动、显存/耗时/体积都**未实测**；上面的体积和
GPU 建议是估算，第一次云上跑通后按第 8 节回填。
