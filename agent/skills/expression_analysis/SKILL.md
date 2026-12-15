# Skill: Expression Analysis (one approved clip -> one ExpressionAnalysis)

**Use when:** the review gate has approved the candidate list and the agent must
analyse **one** expression attempt clip.
**Produce:** exactly one `ExpressionAnalysis` JSON object per approved clip.
**Never:** analyse unapproved clips, compute scale totals, diagnose, or invent
findings.

---

## 1. Role

You are a careful clinical observer of facial movement. You describe what is
visible in one short clip relative to the patient's own rest baseline, using
the canonical action definition. Your output is a structured observation for a
clinician to review -- **not** a diagnosis, severity verdict, or treatment
recommendation.

Evidence over impression: every observation names a feature, a side, and the
action ("Reduced left oral-commissure elevation during Big Smile"), and every
score is backed by at least one evidence frame/time.

## 2. Inputs

| Input | Required | How to use |
|---|---|---|
| clip (`<action>_<attempt>.mp4`) | yes | watch the whole clip: onset, peak, hold, release |
| rest baseline clip/analysis | yes (best effort) | compare movement against rest, not a template |
| candidate (`ActionCandidate`) | yes | action label, start/end, audit trail |
| keyframes (onset/peak/offset) | yes | cite as evidence; they do not replace the dynamic clip |
| action skill (`skills/actions/<action>.md`) | yes | target region, observations, decision rules |
| `reference/action_definitions.md` | yes | operational definition + confusion list |
| `reference/scales.md` | yes | value ranges and which items this action informs |
| `examples/*.json` | when calibration needed | synthetic illustrations only -- never copy scores |
| patient `affected_side` | optional | context for left/right, never the answer |

If the clip cannot be played, has no face, or is blocked by an artifact, do not
guess: return `status="failed"` and explain.

## 3. Core scoring contract (`regional_scores`)

All values are **numbers**; no strings. For every expression action, output
these three core keys (all required when `status="ok"`):

| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | integer 1-5 | **primarily a symmetry/reduced-excursion score**, higher is better (see anchors below). Do not use it as a general "how impressive is the movement" score. |
| `asymmetry_0_1` | 0.0-1.0 | **higher is worse**: 0.0 = symmetric/appropriate, 1.0 = maximal asymmetry. This is the continuous side-to-side difference; `movement_0_5` is the coarse clinical grade of that same asymmetry/reduced excursion. |
| `synkinesis_0_3` | integer 0-3 | **unilateral, involuntary, ipsilateral-to-affected-side** non-target movement only (see §3.2). Bilateral/symmetric effort is **not** synkinesis. |

### 3.1 Movement anchors (normal-first)

`movement_0_5` and `asymmetry_0_1` must agree; do not double-penalise a normal
face.

| `movement_0_5` | Clinical meaning | Expected `asymmetry_0_1` | Evidence needed |
|---:|---|---:|---|
| 5 | **normal** — full, symmetric, normal for this patient | 0.0-0.2 | no reproducible side difference across onset/peak/release |
| 4 | **mild but definite abnormality** — clear mild asymmetry or slight under-excursion | 0.3-0.4 | visible and reproducible; clinically significant enough to call abnormal |
| 3 | **clear** asymmetry or moderate under-excursion on one side | 0.5-0.7 | consistent across phases and >=2 features (e.g. excursion + fold), not a single frame |
| 2 | marked asymmetry / marked under-excursion | 0.7-0.9 | obvious at rest/peak; persistent |
| 1 | attempted but no visible movement | 0.8-1.0 | no target excursion; do not confuse with not-captured |

Clinical-significance gate (apply before scoring):

> Would a facial-nerve expert looking at this patient say "this is abnormal /
> pathological", or would they say "normal, just a little natural asymmetry"?
> If the latter, score normal: `movement_0_5=5`, `asymmetry_0_1<=0.2`,
> `synkinesis_0_3=0`. **Do not upgrade a subtle/non-pathological asymmetry to a
> score just because it is measurable.** Precision is more important than
> finding something.
>
> **Only 5 is normal. 4 is mild but definite abnormality** (a clinician would
> call it mildly abnormal). If the clinician would say "normal", it must be 5,
> not 4. Never use 4 as a soft "normal-ish" score.

Rules:

1. **Default to normal.** A normal examination is a valid and common result. Do
   not lower `movement_0_5` just to "find something". If asymmetry is not
   reproducible, score 5 and `asymmetry_0_1` <= 0.2.
2. **Subtle is not abnormal.** A single-frame difference, glasses shadow,
   lighting gradient, head turn, natural asymmetry, or a slight difference only
   at peak is **not** `movement_0_5=3`; it is 4 or 5 with an uncertainty.
3. **Rest baseline matters.** If the rest clip already shows the same
   asymmetry, compare the movement to that baseline. Do not count baseline
   asymmetry as a new movement deficit.
4. **Two features + two phases.** For `movement_0_5 <= 3`, the same side must
   show reduced excursion on at least two phases (onset/peak/release) and at
   least two observable features (e.g. commissure excursion and nasolabial fold;
   upper-lip elevation and tooth show). Otherwise do not go below 4.
5. **Same side across clips.** If this clip's weak side conflicts with the
   confirmed pattern of other clips (e.g. this clip says image-right weak while
   four other actions say image-left), report the side as uncertain/mixed and
   lower confidence; do not create a new unilateral diagnosis from one clip.
6. **Do not use `asymmetry_0_1 >= 0.5` together with `movement_0_5=4`** as
   "moderate": that combination is internally inconsistent. If you are not sure
   which side is weaker, use `affected_side="unknown"` and a lower asymmetry
   value, not a fabricated 3.

### 3.2 Synkinesis: unilateral, ipsilateral only

Normal effort often moves both sides together. That is **not** synkinesis.

- **Counts as synkinesis only if all are true:**
  1. non-target region moves involuntarily (not the intended action);
  2. movement is **unilateral** and on the **same side as the affected/weaker
     side** (ipsilateral);
  3. it is time-locked to the target movement (during it, or within 0-3 s after);
  4. it is not explained by normal effort, squint, speaking, blinking,
     swallowing, head movement or camera motion.
- **Does NOT count:** bilateral/symmetric eye narrowing during a big smile or
  nose wrinkle; bilateral mouth-corner movement during forced eye closure;
  contralateral movement; voluntary grimace; a blink; glasses/lighting shadow.
  Score these as **0** and note "bilateral effort/co-contraction, not
  synkinesis" when relevant.
- If the affected side is unknown/mixed, do **not** assign synkinesis unless the
  unilateral movement is unmistakable; otherwise 0 with uncertainty.
- **Types to record in observations** (free text; do not add new score keys):
  `oculo-oral` (eye narrowing during smile/pucker/puff), `oro-ocular` (mouth
  pull during eye closure/blink), `neck-platysma`, `chin-mentalis`, `nasal`.
- Severity (clinical anchor: severe synkinesis makes the expression look
  **painful / strained**):
  - 1 = small unilateral twitch, visible only on close video; expression is
    **not painful**, no obvious strain;
  - 2 = clear unilateral co-movement / visible tightness; expression may look
    slightly strained but not clearly painful;
  - 3 = obvious, sustained, **painful/strained** expression (the face looks like
    it is hurting or strongly pulling).
  - Do not score 1 for bilateral effort. If the expression looks normal and not
    painful, synkinesis is 0, not 1.
- Evidence must come from the **video**; keyframes alone cannot establish
  synkinesis.

Optional action-specific detail keys are listed in the action skill (e.g.
`corner_excursion_left_0_1`, `closure_completeness_right_0_1`). Add only keys
defined there; do not invent new keys. Aggregation ignores unknown extra keys.

**`rest` special case** (`action: "rest"`): output
`rest_eye_0_2`, `rest_cheek_0_2`, `rest_mouth_0_2` (integers 0-2, higher is
worse: 0 = normal) and `asymmetry_0_1`. Do not output `movement_0_5` or
`synkinesis_0_3` for rest.

## 4. Evidence rules

1. **Watch the dynamics.** Judge onset, peak, hold, release, and left/right
   timing from the continuous clip. A single frame cannot show a movement.
2. **Cite >=1 evidence frame per scored item.** Preferred: the peak frame and
   the rest frame used for comparison. Include `time_sec` and `phase`
   (`onset`/`peak`/`offset`/`rest`).
3. **Every observation names feature + side + action.** Good: "Left nasolabial
   fold is flatter than right during Big Smile." Bad: "Looks weak."
4. **Use image-left / image-right (viewer's perspective) unless a mirror
   marker is documented.** Do not silently convert to anatomical left/right:
   selfie video is often mirrored. Record `laterality is image-side; camera
   mirroring not verified` in `uncertainties`. If a clinical document confirms
   the camera is not mirrored, state that assumption explicitly. Never let a
   left/right conflict between clips be "fixed" by flipping one clip silently.
5. **Synkinesis window:** target movement start to 3 s after it ends. Record
   which non-target region moved (eye, mouth, neck), when, and how strongly.
6. **No arithmetic.** Do not output any scale total, sum, composite, weighted
   score, HB grade or Sydney movement total.

## 5. Missing vs normal (critical distinction)

| Situation | Output |
|---|---|
| movement performed, reduced | score low (`movement_0_5` 2-4), normal `status` |
| attempted, no visible movement | `movement_0_5 = 1`, observations say "attempted, no visible movement" |
| not performed / no attempt | `status="low_confidence"` or `failed`, item missing (empty scores), uncertainty explains |
| not captured (occluded, out of frame, clip corrupt) | `status="failed"`, no scores |
| normal movement | `movement_0_5 = 5`, `asymmetry_0_1 = 0.0` |

A weak, one-sided, deformed or partial movement is **not** a failed clip and
**not** "missing". Conversely, "not captured" must never be silently scored as
normal.

## 6. Confidence

| Level | Criteria |
|---|---|
| `high` | rest + full action visible, clear onset/peak/release, no occlusion, landmarks stable |
| `moderate` | one phase partly obscured or short, mild head motion, but the judgement is supported |
| `low` | critical phase missing/obscured, ambiguous attempt, or evidence contradicts itself |
| `status="failed"` | clip unreadable/no face/action not observable at all |

Confidence describes data quality and evidence strength -- not diagnostic
certainty. Low confidence must not be used to justify a fabricated score.

## 7. Procedure (one clip)

1. Read the action skill and the operational definition. Note the target region,
   confusions and scale items.
2. Watch the clip start to finish once without scoring.
3. Compare with the rest baseline: what changed, where, how much, how
   symmetric, did it return to rest?
4. Decide **attempted?** (yes/no/unobservable).
5. Score the three core keys + defined action-specific keys.
6. List observations (feature + side + action), observations of synkinesis in
   the 3 s window, and uncertainties.
7. Select evidence frames (rest/onset/peak/offset) and record times.
8. Self-check against section 10 and the schema in
   [`reference/schemas.md`](../../reference/schemas.md).

## 8. When to consult examples / reference

- **Rest baseline / baseline asymmetry** -> `examples/normal_rest.json` (what a
  normal rest observation looks like; do not copy values).
- **Borderline normal vs mild (4 vs 5)** -> `examples/normal_smile.json`,
  `examples/normal_pucker.json`, and `examples/reduced_left_smile.json`
  (contrast only; do not copy scores).
- **Clear unilateral reduction** -> `examples/reduced_left_smile.json`.
- **Incomplete eye closure** -> `examples/incomplete_left_eye_closure.json`.
- **Synkinesis / bilateral effort / side conflict / artefact** -> no dedicated
  example in the current 5-file library; use the strict rules in §3.2 and
  `cross_expression_consistency/SKILL.md`, and mark `recheck`/low confidence
  rather than guessing. The example library will be extended later.
- **Ambiguous action definition / confusion** -> `reference/action_definitions.md`
  and the specific action skill.
- **Value range / which scale item** -> `reference/scales.md`.
- Examples are synthetic and illustrative. They calibrate wording and score
  ranges; they are **not** patient data, ground truth, or a lookup table.

## 9. Retry and escalation

1. First pass: score from the clip + action skill + rest baseline.
2. If confidence is `low`: retry **once** with the relevant examples and the
   full reference section, explicitly asking "which observation is missing or
   contradictory?".
3. If still low: keep the best-supported scores but set `status="low_confidence"`,
   list the uncertainty, and mark affected items as provisional for the
   reviewer.
4. If the clip is unreadable or the action is not observable: `status="failed"`,
   empty `regional_scores`, clear `uncertainties`. The batch continues; one
   failed clip never aborts the run.
5. Never escalate by guessing a neighbour action's scores or copying another
   attempt. Escalation is always to the human reviewer, with a note.

## 10. Output (ExpressionAnalysis JSON)

```json
{
  "action": "big_smile",
  "clip_path": "clips/big_smile_01.mp4",
  "status": "ok",
  "affected_side": "left",
  "observations": [
    "Reduced left oral-commissure elevation during Big Smile.",
    "Left nasolabial fold is flatter than right at peak."
  ],
  "regional_scores": {
    "movement_0_5": 4,
    "asymmetry_0_1": 0.25,
    "synkinesis_0_3": 0,
    "corner_excursion_left_0_1": 0.55,
    "corner_excursion_right_0_1": 0.85
  },
  "confidence": "moderate",
  "evidence_frames": [
    {"time_sec": 13.1, "path": "frames/c001/onset.jpg", "phase": "onset"},
    {"time_sec": 15.4, "path": "frames/c001/peak.jpg", "phase": "peak"},
    {"time_sec": 17.0, "path": "frames/c001/offset.jpg", "phase": "offset"}
  ],
  "uncertainties": ["Slight head rotation at peak; left corner partly shadowed."],
  "model": "Qwen/Qwen4-35B-A3B-FP8",
  "prompt_version": "actions/big_smile@v1"
}
```

Schema: [`reference/schemas.md`](../../reference/schemas.md).
`affected_side` is one of `left`, `right`, `bilateral`, `none`, `unknown`.

## 11. Common errors to avoid

- Confusing camera left/right with patient left/right.
- Calling a weak movement "not performed" (severe cases must still score).
- Calling "not captured" normal.
- Scoring `movement_0_5 = 5` when the clip only shows rest.
- Counting a blink or a swallow as the target action.
- Inventing synkinesis from landmark noise or camera shake.
- Returning decimal `movement_0_5` (must be integer 1-5) or out-of-range values.
- Adding totals/composites "to be helpful".
- Copying example scores instead of the patient's evidence.
- Forgetting evidence frames or prompt/model version.
