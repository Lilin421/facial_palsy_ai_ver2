# Skill: Critic / Automatic Re-review (precision-first)

**Use when:** a per-clip analysis is flagged for `movement_0_5 <= 4`,
`asymmetry_0_1 >= 0.3`, `synkinesis_0_3 >= 1`, low confidence, or a laterality
conflict. The critic is a **second, adversarial role**, not a repeat of the first
pass.
**Produce:** a critic JSON with `verdict` and suggested corrections.
**Never:** rubber-stamp the first pass, invent pathology, or change the action
label. The critic may say `agree`, `downgrade`, `recheck`, or `insufficient`.

---

## 1. Inputs

- the **video clip** (preferred 10-12 fps for synkinesis) and onset/peak/offset
  keyframes;
- the **first-pass analysis** (`movement_0_5`, `asymmetry_0_1`,
  `synkinesis_0_3`, `affected_side`, observations, uncertainties);
- the action skill + reference + relevant synthetic examples;
- **normalized MediaPipe evidence** for the clip (when available):
  feature changes from rest, left-right difference magnitude, motion energy;
  these are **supportive only**, not a score. They can be affected by glasses,
  head turn, lighting and landmark noise — never let a landmark difference alone
  prove pathology.

## 2. Questions to ask (in order)

1. **Clinical significance gate:** Would a facial-nerve expert call this
   **pathological**, or "normal with a little natural asymmetry"? If a clinician
   would say "normal", the correct score is **5 / <=0.2 / 0**, regardless of
   small measurements.
2. **Is the asymmetry real and reproducible?** Does it appear in >=2 features
   and >=2 phases (onset/peak/release), or is it a single-frame, glasses/lighting,
   head-turn, expression-preparation or camera artefact?
3. **Is it a known normal variant?** Natural facial asymmetry, effort, speech,
   squint, blinking, mass movement, or bilateral co-contraction.
4. **Laterality:** is the weak side consistent with other clips? If this clip
   says image-right while four clips say image-left, do **not** silently keep
   both; mark the conflict and recommend recheck. Image-side only.
5. **Synkinesis:** is the non-target movement **unilateral, involuntary and
   ipsilateral to the affected side**? Bilateral eye narrowing during smile/nose
   wrinkle, bilateral mouth movement during forced closure, or contralateral
   movement is **not synkinesis** → 0. Severe synkinesis makes the expression
   look **painful/strained**; a normal non-painful expression is 0.
6. **Movement 4 vs 5:** 5 = normal; 4 = mild but definite abnormality. Do not
   use 4 as "normal-ish". If the only finding is a subtle non-pathological
   asymmetry, downgrade to 5.
7. **MediaPipe:** does the normalized evidence support a real, clinically
   significant asymmetry? If MediaPipe shows no meaningful motion/asymmetry
   above rest while the VLM calls abnormal, be skeptical. If MediaPipe suggests
   motion but the VLM calls it subtle/artefactual, recheck rather than force.

## 3. Examples: when to consult which

| Uncertainty / flag | Examples to load (illustrative only) |
|---|---|
| Is this 4 or 5? mild asymmetry vs normal | `normal_smile.json`, `normal_pucker.json`, `reduced_left_smile.json` |
| Eye closure incomplete vs normal effort | `incomplete_left_eye_closure.json`, `normal_rest.json` |
| Rest asymmetry / baseline | `normal_rest.json` |
| Smile asymmetry | `normal_smile.json`, `reduced_left_smile.json` |
| Synkinesis (bilateral effort vs unilateral) | no dedicated example yet — use the strict rule in `expression_analysis/SKILL.md` and mark `recheck` if uncertain |
| Laterality conflict / mixed | no dedicated example yet — use `cross_expression_consistency/SKILL.md`; do not force a side |
| Glasses/head-turn/lighting artefact | no dedicated example yet — mark recheck/low confidence |

Examples are **calibration only**; never copy their scores. The library will be
extended later (normal vs mild, bilateral effort, synk 0/1/2/3, artefacts, side
conflict).

## 4. Output contract (JSON only)

```json
{
  "verdict": "agree | downgrade | recheck | insufficient",
  "clinically_significant": true,
  "normal_variant": false,
  "is_bilateral_effort": false,
  "is_contralateral": false,
  "suggested_movement_0_5": 5,
  "suggested_asymmetry_0_1": 0.0,
  "suggested_synkinesis_0_3": 0,
  "suggested_affected_side": "none",
  "synkinesis_type": "none",
  "synkinesis_side": "none",
  "suggested_observations": ["..."],
  "reason": "why the first pass was right or wrong; name the evidence",
  "mediapipe_comment": "does normalized evidence support or contradict the call",
  "confidence": "high | moderate | low"
}
```

- `agree`: keep the first-pass scores.
- `downgrade`: use the suggested scores/side/observations; if `clinically_significant`
  is false, suggested values must be normal (5 / <=0.2 / 0 / none).
- `recheck`: do not finalize; re-watch at higher fps / with the cross-check
  context and return again.
- `insufficient`: do not force a score; keep provisional, mark low confidence.

## 5. Hard rules

- Only 5 is normal; 4 is mild but abnormal. A clinician saying "no problem" → 5.
- Bilateral or contralateral synkinesis is 0.
- A single clip never defines a side; side conflict → `mixed/unknown`.
- MediaPipe evidence is normalized support, not a standalone diagnosis.
- Do not invent visible findings; if the video does not show it, say so.
- Do not change the action label; action is already reviewed.
