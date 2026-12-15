# Agent Run Report: Mock Video

**Date**: 2026-12-14  
**Input**: `data/video/mock_video.mp4` (49.3 s, 1280x720, 29 fps, AAC)  
**Landmarker**: `face_landmarker.task` (MediaPipe Tasks, 478 points)  
**ASR**: faster-whisper `tiny.en` in `<HOME>\fp_asr_venv`  
**Model mode**: `mock` (no GPU/network; Qwen4 endpoint not configured yet)

---

## 1. What ran

```powershell
$env:PYTHONPATH="src"
python -m fp.agent run `
  --video data/video/mock_video.mp4 `
  --out outputs/agent `
  --landmarker face_landmarker.task `
  --asr-python <HOME>\fp_asr_venv\Scripts\python.exe `
  --asr-model tiny.en `
  --fps 10 `
  --auto-approve `
  --vlm mock
```

This is the **demo path**: `--auto-approve` skips the human gate. For real use,
run `prepare`, review with `python -m fp.agent review ...`, then `analyze`.

## 2. Pipeline evidence

| Stage | Result |
|---|---|
| Audio | 16 kHz mono extracted; tiny.en transcribed with word timestamps; 5 raw segments split at action keywords into 10 sub-commands; mapped to canonical actions |
| MediaPipe | 478 points per sampled frame; 10 fps; features + motion |
| Candidates | 19 coarse candidates, named clips under `outputs/agent/mock_video/clips/` |
| Clips | ffmpeg re-encode, 0.4 s padding, keyframes under `frames/<candidate_id>/` |
| Analysis | 19 mock `ExpressionAnalysis` JSON files |
| Report | `outputs/agent/mock_video/report.json`, `report.md` |
| HTTP path | verified with `scripts/stub_vllm.py` on port 8099; 23 requests (before pruning), valid analyses; not Qwen4 |

ASR transcript (tiny.en, noisy) included:

- raise eyebrow / close eyes
- close eyes as tight as you can
- smile, bigger one
- puff / pop on your chest
- show upper teeth
- drop lower lip

The ASR is a weak prior; visual candidates may disagree. The review table shows
both `source` and notes.

## 3. Result

`report.md` shows:

- **HB I** in mock mode (normal fixture).
- **Sunnybrook provisional**: `sb.vol_lip_pucker` / `sb.synk_lip_pucker` missing,
  composite not computable.
- **Sydney provisional**: `syd.cervical` missing, movement total not computable;
  synkinesis is separate **0/3**.

This is intentional: the mock video does not contain all 12 expressions. Missing
items are marked, not imputed. A full three-scale score requires all required
clips (or an explicit partial-score policy approved by the clinician).

## 4. Human review

### Web review gate

```powershell
python web/serve.py
# http://127.0.0.1:8080/agent-review.html
```

The page reads `outputs/agent/*/manifest.json`, plays each clip, shows
keyframes, and lets the reviewer edit the action label/boundaries, reject a
candidate, or approve the manifest. It writes through `POST /api/agent/review`
and resets approval when a clip is edited/rejected.

_Local screenshot omitted from the repository: it contains the mock subject's
face. Run the page locally to see the review gate._

### CLI review

The manifest is also the gate:

```powershell
python -m fp.agent review --manifest outputs/agent/mock_video/manifest.json --list

# edit a wrong label/boundary
python -m fp.agent review --manifest ... --edit c008 --label big_smile --start 19.8 --end 24.2

# reject a spurious fragment
python -m fp.agent review --manifest ... --reject c001 --note "not an attempt"

# approve after review (reviewer is required)
python -m fp.agent review --manifest ... --approve --reviewer "Dr X"
```

Then analyze:

```powershell
python -m fp.agent analyze --manifest outputs/agent/mock_video/manifest.json `
  --vlm mock --out outputs/agent
```

## 4.5 Developer-reviewed demo manifest (not clinical)

The automatic 19-candidate list is noisy. To demonstrate the post-review path, a
developer-picked manifest was created with 9 obvious clips:

```powershell
python scripts/build_developer_review.py
python -m fp.agent analyze --manifest outputs/agent/mock_reviewed/manifest.json --vlm mock
```

Result (mock analysis, **not clinical**):

- HB **I**
- Sunnybrook **100**
- Sydney movement **provisional** (cervical branch missing; synkinesis 0/3 separate)

The manifest is explicitly marked `developer-demo`, not a clinician review. It
shows that once a clinician curates the clip list, the full Sunnybrook path
computes; Sydney still needs the cervical/platysma clip, which this 49 s video
does not contain.

## 4.6 Qwen4 cloud segmentation

A separate cloud pass was run with Alibaba Model Studio `qwen4-35b-a3b`
(open-source model, not `qwen4-max`). After reviewer corrections, the
`qwen4_review` manifest has **13 clips = rest + 12 actions**, with per-clip
provenance (`audio` / `mediapipe` / `qwen`) shown in the review page. See
[`14_qwen4_segmentation.md`](14_qwen4_segmentation.md).

## 5. Known limitations

1. **Candidate quality is coarse by design.** 19 candidates for a 49 s video
   includes fragments and mislabels; the human gate is required. tiny.en also
   merged several spoken instructions into long ASR segments, so command-first
   mode correctly fell back to visual-first + audio boosting. Tuning
   `CandidateParams`, action templates and the ASR command splitter is the next
   quality task.
2. **ASR is weak.** tiny.en mishears commands; audio only boosts/penalizes
   visual candidates, never overrides them.
3. **Mock analysis is not clinical.** `MockAnalyzer` produces synthetic
   observations; do not read its scores as patient findings.
4. **Qwen4 endpoint not connected.** `--vlm openai_compat` is implemented and
   was verified against a local OpenAI-compatible stub; it still needs the real
   ModelScope GPU vLLM `base_url`.
5. **No MediaPipe blink at native fps.** The current feature pipeline samples
   at 10 fps; repeated blinking is a coarse pattern. Native-fps blink detection
   remains a follow-up.
6. **Rest clip is inserted from the longest gap** when no rest candidate exists;
   clinician should verify it is truly neutral.

## 6. Next steps

1. Human-review the 19 candidates; produce a clean manifest for the mock video.
2. Point `--vlm openai_compat --base-url ...` at the ModelScope GPU vLLM.
3. Run the per-action skills against Qwen4 and compare with mock.
4. Tune candidate thresholds/templates using the reviewed manifest.
5. Add a web review page that plays clips and lets the clinician approve/edit.


