# Qwen4 facial-nerve analysis report (13 confirmed clips)

**Date**: 2026-12-14  
**Model**: `qwen4-35b-a3b` (Alibaba Model Studio; open-source model)  
**Run**: `outputs/agent/qwen4_review_v3/`  
**Scope**: clipping confirmed; per-expression analysis + HB / Sunnybrook / Sydney
aggregation. **Decision support only, not a diagnosis.**

> **Superseded (2026-12-14):** this report used the old thresholds
> (`movement<=3` / `asymmetry>=0.5`) and no critic. The precision-first rerun
> with normal-first, 4=abnormal, critic and MediaPipe evidence is
> [`17_precision_first_run.md`](17_precision_first_run.md): normal video now
> yields **HB I / Sunnybrook 100 / Sydney 15 + synk 0**. This file is kept as the
> audit of the over-called earlier run.
>
> **Key caveat:** all left/right labels are **image-side** (viewer's left/right);
> camera mirroring was not verified, so anatomical side is not asserted. There is
> an unresolved laterality conflict (see Â§5).

---

## 1. Final scores

| Scale | Result | Confidence | Notes |
|---|---:|---|---|
| **Houseâ€“Brackmann** | **III** | moderate | project rule table `aggregate-p1@1`; not a validated HB algorithm |
| **Sunnybrook** | **78** | moderate | VM 80 âˆ’ RS 0 âˆ’ SYNK 2 |
| **Sydney** | **movement 13/15** | moderate | five branches; project 1â€“5â†’0â€“3 crosswalk |
| **Sydney synkinesis** | **1/3** | moderate | reported separately; never added to movement total |

Data completeness: **13/13 clips** (12 expressions + rest); Sunnybrook 13/13
items; Sydney 6/6 items. `isolated_abnormality = false`; 4 abnormal actions
(puff_cheeks, raise_upper_lip, platysma, lip_pucker), normal rest, synkinesis
present.

### HB rationale (III)

Inputs: `mv_eye=5`, `mv_brow=5`, `mv_smile=4`, `mv_snarl=3` (raise_upper_lip),
`mv_pucker=3`, `mv_min=3`, `rest_raw=0`, `synk_max=1`. First matching rule:
rule 5 (III) â€” `mv_eye >= 3` and `mv_snarl <= 3` (also `mv_pucker <= 3`).
Support items: rest symmetry 0, voluntary motion 1, synkinesis 1.

### Sunnybrook rationale (78)

- Resting symmetry: rest_eye 0 + cheek 0 + mouth 0 â†’ **RS = 0**.
- Voluntary movement: forehead 5 + eye closure 5 + smile 4 + snarl 3 + lip
  pucker 3 â†’ **VM = 4 Ã— 20 = 80**.
- Synkinesis: eye closure 1 + smile 1 + forehead 0 + snarl 0 + pucker 0 â†’
  **SYNK = 2**.
- Composite: `80 âˆ’ 0 âˆ’ 2 = 78`.

Source mapping: forehead=raise_eyebrows; eye closure=forced_eye_closure;
smile=big_smile; snarl=raise_upper_lip; pucker=lip_pucker. Nose wrinkle also has
synkinesis 1, but the snarl item uses raise_upper_lip (higher source preference),
so `sb.synk_snarl` is taken from raise_upper_lip (0).

### Sydney rationale (13 + synkinesis 1)

| Branch | Source | Movement | Crosswalk |
|---|---|---:|---:|
| temporal | raise_eyebrows | 5 | 3 |
| zygomatic | forced_eye_closure | 5 | 3 |
| buccal | big_smile | 4 | 2 |
| marginal mandibular | depress_lower_lip | 5 | 3 |
| cervical | platysma | 3 | 2 |
| **movement total** | | | **13/15** |
| **synkinesis** | max over analyses (big_smile/forced/nose) | | **1/3** |

The 1â€“5â†’0â€“3 crosswalk is project-operational, not validated; it caps Sydney
movement confidence at moderate. Synkinesis is separate (no 0â€“18 total).

---

## 2. Per-expression results

| Action | Movement 0â€“5 | Asymmetry 0â€“1 | Synkinesis 0â€“3 | Image side | Confidence | Key observation |
|---|---:|---:|---:|---|---|---|
| rest | â€” | 0.0 | â€” | none | high | symmetric fissures, folds, commissures after recheck |
| raise_eyebrows | 5 | 0.0 | 0 | none | high | bilateral brow/forehead, symmetric |
| gentle_eye_closure | 5 | 0.0 | 0 | none | high | complete, symmetric closure; no co-contraction |
| forced_eye_closure | 5 | 0.0 | 1 | none | high | complete closure with effort; mouth corners pull down/in |
| repeated_blinking | 5 | 0.0 | 0 | unknown | high | 3 complete cycles in 2.6 s; no associated movement |
| gentle_smile | 4 | 0.2 | 0 | image-left | moderate | image-right excursion/fold greater; no clear synk |
| big_smile | 4 | 0.4 | 1 | image-left | high | image-left minimal excursion; image-right eye narrowing during hold |
| nose_wrinkle | 4 | 0.1 | 1 | bilateral | high | symmetric nasal wrinkle; bilateral eye squint (may be effort) |
| puff_cheeks | 3 | 0.6 | 0 | image-left | high | image-left under-inflated; image-right full |
| raise_upper_lip | 3 | 0.8 | 0 | image-left | high | image-right upper lip/tooth exposure; image-left markedly reduced |
| depress_lower_lip | 5 | 0.0 | 0 | none | high | symmetric lower-lip depression and lower teeth |
| platysma | 3 | 0.2 | 0 | unknown | moderate | faint bilateral neck banding/jaw depression; subtle |
| lip_pucker | 3 | 0.6 | 0 | image-right | high | image-right protrusion/rounding reduced; mouth pulls image-left |

Continuous video (8 fps) was used for onset/offset and synkinesis; 3 keyframes
(onset/peak/offset) anchored evidence.

---

## 3. Cross-clip consistency and re-analysis

First pass was followed by a **video recheck of 8 clips**:
rest, gentle_smile, big_smile, puff_cheeks, raise_upper_lip, lip_pucker,
forced_eye_closure, nose_wrinkle.

Changes after recheck:

| Clip | First pass | Final |
|---|---|---|
| rest | rest_eye 1, asymmetry 0.15, side right | rest_eye 0, asymmetry 0.0, side none |
| big_smile | movement 3, side right | movement 4, side left |
| puff_cheeks | movement 4, asymmetry 0.2 | movement 3, asymmetry 0.6 |
| raise_upper_lip | movement 2, side right | movement 3, side left |
| gentle_smile | asymmetry 0.3, side unknown | asymmetry 0.2, side left |
| lip_pucker | movement 3, side right | unchanged (still image-right) |

Scores moved **Sunnybrook 72 â†’ 78** (mainly rest 1â†’0 and movement updates); HB
III and Sydney 13 were unchanged. This shows the value of re-watching before
locking scores.

### 3.1 Laterality pattern / conflict

- **Image-left weakness:** gentle_smile, big_smile, puff_cheeks, raise_upper_lip.
- **Image-right weakness:** lip_pucker.
- **Symmetric/none:** rest, raise_eyebrows, gentle/forced eye closure, blink,
  depress_lower_lip.
- **Bilateral or unknown:** nose_wrinkle (bilateral), platysma (unknown).

The lip_pucker direction is opposite to four other asymmetric clips. It
persisted on recheck, so it is **not resolved**. Possible explanations: a true
mixed pattern, a model side error, or a non-palsy cause. Under the user's rule
("A left, B right may not be facial palsy"), this should be reviewed by a
clinician; side-specific conclusions are low confidence. Totals are mostly
driven by movement/asymmetry, not the side label, so HB/Sunnybrook/Sydney
totals are less affected, but Sunnybrook's lip-pucker item (3) does depend on
that clip.

### 3.2 Synkinesis

- **forced_eye_closure:** mild mouth-corner pull during maximum effort (1).
- **big_smile:** mild image-right eye narrowing during hold (1), likely
  oculo-oral synkinesis.
- **nose_wrinkle:** bilateral eye squint (1); may be effort/squint rather than
  true synkinesis. It is not used for the Sunnybrook snarl synk item because
  raise_upper_lip is the preferred snarl source (synk 0), but it does contribute
  to the Sydney max (1).
- **Sydney synkinesis = 1/3**; **Sunnybrook synk sum = 2**.

At 8 fps (0.125 s), twitches shorter than ~0.125 s could be missed. A 10â€“12 fps
re-run of suspicious clips (especially lip_pucker and smiles) is advisable on a
local GPU.

---

## 4. Sampling, parallelism, tokens, time

### 4.1 Sampling frequency

| Stage | Sampling |
|---|---|
| Original video | 29 fps |
| Qwen4 clipping | full video at 4â€“6 fps (calibrated v3: 6 fps; fps-4 run same boundaries) |
| Per-expression analysis | **clip video at 8 fps** (0.125 s) + 3 keyframes |
| Synkinesis window | target movement + up to 3 s after offset |

Keyframes are evidence anchors; they are **not** sufficient for synkinesis.
8 fps is a compromise; 10â€“12 fps is recommended for local GPU if small twitches
matter.

### 4.2 Parallelism

- All 13 clips are independent and can run in parallel. We ran **4 workers**
  (API rate-limit friendly).
- First pass: 13 clips in **27.53 s**, 16 API calls (3 retries:
  rest, gentle_smile, raise_upper_lip).
- Cross-check pass: 8 clips in **14.82 s**, 8 calls.
- Total: **42.35 s**, 24 calls.
- Cross-clip adjudication is inherently **sequential after** the per-clip
  results; it was done as a second pass on selected clips.
- A local vLLM server can use continuous batching; the 13 independent requests
  can be queued/batched. On limited memory, start with 4â€“6 concurrent requests
  (`--max-num-seqs`), not all 13 at once.

### 4.3 Token consumption

| Run | Prompt tokens | Completion tokens | Video tokens | Wall time |
|---|---:|---:|---:|---:|
| First pass (13 clips, 16 calls) | 298,758 | 7,466 | 122,990 | 27.53 s |
| Cross-check (8 clips, 8 calls) | 146,430 | 3,745 | â€” | 14.82 s |
| **Total** | **445,188** | **11,211** | â€” | **42.35 s** |

Approximate Model Studio cost at China pricing ($0.057/1M input,
$0.339/1M output): input â‰ˆ $0.0254, output â‰ˆ $0.0038, total â‰ˆ **$0.03** for
this run. (Clipping tokens are separate.)

### 4.4 128 GB GPU estimate (not benchmarked)

Assumptions: 128 GB **GPU HBM** (H100/H200/B200 class), â‰¥64 GB host RAM (the
~20.5 GB N-gram table needs host memory), Qwen4-35B-A3B FP8 with vLLM, 8 fps
video, 4â€“6 concurrent requests.

- Weights â‰ˆ 35â€“40 GB; 128 GB leaves ample room for KV cache and image/video
  prefill.
- Prefill â‰ˆ 445k tokens; at 10â€“20k tok/s â†’ 22â€“45 s. Decode â‰ˆ 11k tokens; at
  150â€“400 tok/s aggregate â†’ 28â€“75 s. With batching, **â‰ˆ1â€“2 min** is a
  reasonable estimate for first-pass + recheck; single-stream could be
  **2â€“4 min**.
- Starting with 4â€“6 concurrent requests is safer than 13: per-request contexts
  are ~18â€“23k tokens; 13 at once may pressure KV cache or reduce throughput.
- Suggested vLLM flags: `--trust-remote-code`, `--kv-cache-dtype nvfp4`,
  `--attention-config.indexer_kv_dtype fp8`, Qwen4 MTP speculative config,
  `--engram-config '{"cpu_offload": true}'`, `--max-model-len 32768`,
  `--gpu-memory-utilization 0.9`, `--max-num-seqs 4` (then 6).
- Analysis settings: `temperature=0`, `seed=0`, `max_tokens=4096`,
  `reasoning_effort=none`, video fps 8, 3 keyframes, retry once on low
  confidence.

---

## 5. Reliability and limits

1. **Not a diagnosis.** HB rule table and Sydney crosswalk are project rules,
   not validated clinical algorithms; clinician confirmation required.
2. **Laterality conflict unresolved** (lip_pucker vs four other clips); camera
   mirroring unknown. Side-specific findings are low confidence.
3. **Synkinesis is subtle**; nose-wrinkle eye squint may be effort; forced
   closure mouth pull may be mass movement. 8 fps may miss faster twitches.
4. **Glasses** obscure periorbital detail; platysma banding is subtle.
5. **Retries**: 3 clips needed a retry; rest/first-pass side labeling changed
   after recheck, showing model instability.
6. **Data**: one 49s mock video; no multi-video replication. The user's
   multi-video corroboration rule is implemented as cross-clip recheck here;
   true multi-video validation is future work.
7. **Model self-report**: the model occasionally named other model/prompt
   versions in its JSON; validation kept the configured model and recorded
   the mismatch in raw uncertainties (filtered from the readable report).
8. **High-fps adjudication not completed**: a 12 fps lip_pucker-only recheck
   was attempted after the final report, but the Alibaba Model Studio free
   quota returned HTTP 403 `insufficient_quota`. The conflict therefore
   remains unresolved; no further API calls were possible. The failed attempt
   is recorded in `lip_pucker_highfps.json`.

---

## 6. Files

- Final report: `outputs/agent/qwen4_review_v3/report.md` / `report.json`
- First-pass report: `report.first_pass.md` / `report.first_pass.json`
- Final analyses: `analyses.json`; first pass: `analyses.first_pass.json`;
  recheck: `analyses.recheck.json`
- Run audit: `analysis_run.json`, `recheck_run.json`, `cross_check.json`
- Manifest (approved): `outputs/agent/qwen4_review_v3/manifest.json`
- Clips/frames: `clips/`, `frames/`

**Review page**: `http://127.0.0.1:8080/agent-review.html?run=outputs/agent/qwen4_review_v3/manifest.json`
