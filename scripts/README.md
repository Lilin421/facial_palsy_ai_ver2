# Scripts

## Canonical entrypoint

Use **`run_workflow.py`** for new end-to-end runs:

```powershell
python scripts/run_workflow.py prepare --video <video> --out outputs/agent
python scripts/run_workflow.py analyze --run <run_dir>
python scripts/run_workflow.py run --video <video> --auto-approve   # demo only
python scripts/run_workflow.py status --run <run_dir>
```

`prepare` runs ASR + MediaPipe + low-fps Qwen4 clipping and stops at the human
review gate. `analyze` requires an approved manifest, builds face-crop inputs,
runs analysis + critic + cross-expression consistency, and writes the report.

## Stage tools used by the workflow

- `qwen4_repro_pipeline.py` — reusable low-fps clipping run with raw audit trail.
- `qwen4_video_segment.py` — single Qwen4 full-video segmentation call (prompt/raw metadata).
- `qwen4_audio_map.py` — semantic LLM mapping of raw ASR segments to canonical commands (alias table + sequence guard).
- `qwen4_precision_pipeline.py` — first pass, critic, cross-expression checks, deterministic scoring.

## Legacy / experiment scripts

Kept for audit and reproducing earlier runs; not the canonical path:

- `qwen4_analyze_v3.py` — old 13-clip analysis runner.
- `qwen4_recheck.py` — manual 8-clip cross-check runner (old rules).
- `qwen4_classify_clips.py` — per-clip label verification experiment.
- `import_qwen4_segments.py`, `make_qwen4_review_v2.py` — old manifest builders.
- `finalize_qwen4_analysis.py` — old report finalizer (pre-precision).
- `stub_vllm.py` — local OpenAI-compatible stub used to test HTTP parsing.
- `download_qwen4.py`, `network_probe.py` — environment/download helpers.
- `build_developer_review.py`, `build_web_cases.py` — demo artifacts.

## Security

- Secrets are never stored in scripts; use `DASHSCOPE_API_KEY` / `FP_ASR_PYTHON`.
- `api_key.txt` is gitignored and lives outside the repo
  (`~/.cache/facial_palsy/api_key.txt` on this machine).
- `outputs/`, videos, model weights, review face screenshots, `.tmp*`, `.agents/`,
  and `_ref/` are gitignored.
