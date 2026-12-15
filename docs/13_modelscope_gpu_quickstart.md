# ModelScope GPU Quickstart: serve Qwen4 and connect the agent

**Use when**: the FP8 weights are already in the ModelScope cache and the GPU
instance is running. This is the shortest path to a real `--vlm openai_compat`
run.

## 0. What you need

- 1x H100 80GB (or H200/B200); A100 is **not** supported by Qwen4 vLLM day-0.
- Host RAM **>= 64GB** (the 20.5GB N-gram table lives in host memory).
- The weights: `Qwen/Qwen4-35B-A3B-FP8` (about 60GB on disk).
- `ffmpeg` for the agent's clip export.
- A way to reach the instance: ModelScope terminal/Jupyter, or SSH.

## 1. Check the GPU and model path

```bash
nvidia-smi
free -g
ls -lh ~/.cache/modelscope/models/Qwen--Qwen4-35B-A3B-FP8/snapshots/master/config.json
```

Expected: H100 80GB, >=64GB RAM, `config.json` exists.

## 2. Install a Qwen4-capable vLLM

Qwen4 needs the `qwen4` image or a recent vLLM nightly. If Docker is available:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/modelscope/models/Qwen--Qwen4-35B-A3B-FP8/snapshots/master:/models/qwen4:ro \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /models/qwen4 \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --trust-remote-code --enable-prefix-caching \
  --max-model-len 32768 --gpu-memory-utilization 0.9 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --engram-config '{"cpu_offload": true}'
```

Without Docker, install a nightly build:

```bash
python -m pip install -U --pre vllm
```

Then use the repo script:

```bash
cd /path/to/facial_palsy
export MODEL_DIR=$HOME/.cache/modelscope/models/Qwen--Qwen4-35B-A3B-FP8/snapshots/master
bash deploy/vllm/serve_qwen4.sh --model-dir "$MODEL_DIR" --host 127.0.0.1 --port 8000
```

The script already adds the Qwen4 flags and refuses A100/Ada.

## 3. Health check on the GPU host

```bash
python deploy/vllm/healthcheck.py --base-url http://127.0.0.1:8000/v1
```

Expected: exit 0, model list contains `Qwen/Qwen4-35B-A3B`.

## 4. Connect from the local Windows machine

Do **not** expose port 8000 publicly. Use an SSH tunnel:

```powershell
ssh -N -L 8000:127.0.0.1:8000 root@<modelscope-host>
```

Then on Windows:

```powershell
$env:PYTHONPATH="src"
python -m fp.agent doctor --base-url http://127.0.0.1:8000/v1 --check-endpoint
python -m fp.agent analyze --manifest outputs/agent/mock_video/manifest.json `
  --vlm openai_compat --base-url http://127.0.0.1:8000/v1 `
  --model Qwen/Qwen4-35B-A3B
```

If `doctor` says `vLLM endpoint` is `ok`, the agent is ready for real clips.

## 5. Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `does not support architecture` | old vLLM / `:latest` image | use `vllm/vllm-openai:qwen4` or nightly |
| host RAM OOM | <64GB RAM | resize instance; N-gram table needs host memory |
| `CUDA out of memory` | 32K context + concurrency | lower `--max-model-len` / `--gpu-memory-utilization` |
| connection refused locally | not tunneled | `ssh -L 8000:127.0.0.1:8000 ...` |
| 401 | server has `--api-key` | pass `--api-key` to `fp.agent analyze` |
