# Precision-first run (v5): critic + MediaPipe + normal-first

**Date**: 2026-12-14  
**API**: Alibaba Cloud Model Studio `qwen4-35b-a3b` (HTTP 200; recharge active)  
**Input**: 13 confirmed clips from `qwen4_review_v3`; **no per-expression analysis
was re-run beyond this precision pipeline**.  
**Result**: **HB I / Sunnybrook 100 / Sydney 15 + synkinesis 0** (research decision
support; clinician confirmation required).

---

## 1. What changed

1. **Thresholds (clinician-confirmed):** only `movement_0_5=5` is normal; **4 is
   mild but definite abnormality**. `ABNORMAL_MOVEMENT_MAX=4`,
   `ABNORMAL_ASYMMETRY_MIN=0.3`.
2. **Normal-first + clinical-significance gate** in skills/system prompt:
   if a facial-nerve expert would say "normal, natural asymmetry", score 5 /
   <=0.2 / 0. Four is not a soft "normal-ish" score.
3. **Critic pass:** every flagged clip (`movement<5`, `asymmetry>=0.3`,
   `synk>=1`, non-high confidence, failed) is re-watched by an independent
   critic with the first analysis, relevant examples and normalized MediaPipe
   evidence. Verdicts: agree / downgrade / recheck / insufficient; recheck gets
   one 12 fps critic retry.
4. **MediaPipe evidence:** descriptive, normalized to the patient's rest
   baseline; feature deltas, motion, left/right difference **magnitude**.
   Supportive only; not a standalone score. 478 landmarks do not measure the
   neck (platysma proxy is weak).
5. **Synkinesis:** unilateral + ipsilateral to affected side only; bilateral
   effort/contralateral = 0; severe = painful/strained expression; no confirmed
   side -> 0.
6. **Cross-expression consistency:** side votes require >=2 clear, same-side,
   independent actions; any opposite-side clear votes -> `mixed`; no votes and
   all normal -> `none`.
7. **Examples:** skill now maps uncertainty to examples (borderline 4 vs 5 ->
   normal/reduced smile; rest; eye closure). Library remains 5 examples; to be
   expanded later. Critic loads action-matching examples only.

---

## 2. Run v5 result

`outputs/agent/qwen4_precision_v5/`

### First pass

- 13 clips, 8 fps video + 3 keyframes, prompt v3, 4 workers.
- 15 API calls (2 retries), **23.06 s**.
- **291,664 prompt / 6,921 completion tokens**.
- First pass abnormal: only `lip_pucker` **4 / asym 0.3 / synk 0**.
- Non-high-confidence flags: `raise_upper_lip` (moderate), `platysma` (moderate).

### Critic pass

Flagged: `raise_upper_lip`, `platysma`, `lip_pucker` (3 clips).

| Clip | First pass | Critic verdict | Final |
|---|---|---|---|
| raise_upper_lip | 5 / 0.1 / 0, moderate | agree (not significant) | 5 / 0.1 / 0 |
| platysma | 5 / 0.1 / 0, moderate | agree (bilateral, weak proxy) | 5 / 0.1 / 0 |
| lip_pucker | **4 / 0.3 / 0**, high | **downgrade** (not clinically significant) | **5 / 0.0 / 0** |

Critic tokens: **52,317 prompt / 1,451 completion** (3 calls, 10â€“12 s each,
parallel).

For `lip_pucker`, normalized MediaPipe evidence did not support a clinically
significant side difference: cheek-width L/R difference decreased during the
clip, lip-corner-lift difference increased only ~0.011, and mouth-width change
was symmetric/central. Critic: the protrusion was functional and sustained
across three blow-kiss cycles; the apparent mild asymmetry was not clinically
significant. It used the synthetic normal pucker reference as calibration.

`raise_upper_lip` and `platysma` were flagged only for moderate confidence;
critic agreed they were normal bilateral movements. MediaPipe motion/geometry
showed no significant lateralized asymmetry; neck is not measured by face
landmarks, so platysma was treated as weak-proxy only.

### Final

- All 13: **5 / <=0.1 / 0** (rest: 0/0/0).
- Side consensus: **none** (0 clear side votes).
- Synkinesis: **0** everywhere.
- **HB I** (rule 6: all movement 5, synk 0, rest_raw 0)
- **Sunnybrook 100** (VM 100, RS 0, SYNK 0)
- **Sydney 15/15**, synkinesis **0/3** (separate)
- Report confidence: moderate (P1 rules/crosswalk cap), data completeness 12/12.

---

## 3. Reproducibility and variability

- v4 (previous precision run) also finished normal, but flagged
  `gentle_smile` (first pass 4/0.3 -> critic downgraded) and `platysma`; v5
  flagged `lip_pucker` (4/0.3 -> downgraded) and two moderate-confidence clips.
  The model first pass is not fully deterministic across runs, even at
  temperature 0; the critic + rules kept both runs at normal.
- Both v4 and v5 directories are preserved; `v5` is the current final.
- Audit files: `analyses.first_pass.json`, `analyses.json`, `critic_results.json`,
  `critic_summary.json`, `mediapipe_evidence.json`, `cross_check.json`,
  `precision_run.json`, `report.json`, `report.md`.
- Tests: 479 unit tests pass (with full local access for test temp dirs).

---

## 4. Limits / next validation

1. **One normal video only; no positive-control (true palsy) video.** A
   precision-first pipeline can become too conservative; the 4-abnormal threshold
   and critic must be validated on mild/moderate/severe palsy cases so that real
   abnormalities are not downgraded to normal.
2. Critic can be wrong; it is a second opinion, not ground truth. Human review
   remains mandatory.
3. 8 fps analysis / 10-12 fps critic; very fast synkinesis can still be missed.
4. MediaPipe features are affected by glasses/head pose/lighting; neck is not
   measured.
5. Example library is still small (5 synthetic); no dedicated bilateral-effort,
   synk severity, artefact or side-conflict examples yet.
6. API cost for this run: ~$0.02 (344k prompt + 8k completion); first pass 23s,
   critic ~12s parallel. On a local 128GB GPU, expected ~1-2 min; not benchmarked.

---

## 5. Files

- Current final: `outputs/agent/qwen4_precision_v5/report.md`
- First pass: `outputs/agent/qwen4_precision_v5/analyses.first_pass.json`
- Final analyses: `outputs/agent/qwen4_precision_v5/analyses.json`
- Critic: `critic_results.json`, `critic_summary.json`
- MediaPipe evidence: `mediapipe_evidence.json`
- Audit: `precision_run.json`, `cross_check.json`
- Prior precision run: `outputs/agent/qwen4_precision_v4/`
- Original (old-rule) run: `outputs/agent/qwen4_review_v3/` (still preserved)
