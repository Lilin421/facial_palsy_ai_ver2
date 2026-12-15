# Skill: Cross-Expression Consistency (affected side + synkinesis type)

**Use when:** all per-expression analyses for one video (or several videos) are
available and the agent must decide whether a **side** and a **synkinesis type**
are supported by more than one action.
**Produce:** a small consistency object (`affected_side`, `side_evidence`,
`mixed_laterality`, `synkinesis_events`, `synkinesis_types`, `recheck_targets`,
`confidence`) for the report.
**Never:** turn a single clip, a bilateral effort movement, or a side conflict
into a unilateral palsy diagnosis. This is a **cross-check layer**, not another
per-clip score.

---

## 1. Load

- per-action analyses: `action`, `movement_0_5`, `asymmetry_0_1`,
  `affected_side`, `synkinesis_0_3`, `confidence`, observations, video evidence;
- rest analysis (baseline asymmetry);
- clip timings and whether the video may be mirrored (selfie vs fixed camera).

All side labels are **image-side** unless a mirror marker is documented.

## 2. Affected-side inference

### 2.1 What counts as side evidence

A clip can vote for a side only if:

1. the asymmetry is **clear and reproducible**, not a single-frame or mild
   natural difference;
2. the same side shows reduced excursion on **>=2 features** (e.g. commissure
   excursion + nasolabial fold; upper-lip lift + tooth show) and **>=2 phases**
   (onset/peak/release);
3. glasses/lighting/head turn are not a better explanation;
4. the action is side-localisable (exclude rest, nose wrinkle, platysma,
   repeated blinking and midline-dominant actions from side voting);
5. confidence is high or moderate.

Weight by how clear the finding is (e.g. `movement<=2` and `asym>=0.7` is a
strong vote; `movement=3`, `asym=0.5` is a weak vote; `movement=4` is not a
vote). The rest clip can support a side only when it shows a clear, stable
asymmetry that matches the movement pattern.

### 2.2 Consensus rules

| Situation | `affected_side` | Action |
|---|---|---|
| >=2 independent, strong votes on the same side; no comparable opposite-side vote | that side (e.g. `image-left`) | report side + evidence list |
| >=2 weak votes on same side, no opposite vote | "possible <side>" | mark low side-confidence; recheck |
| clear votes on **both** sides (A weak left, B weak right) | `mixed/indeterminate` | recheck both clips; do not call palsy |
| 0-1 weak votes, rest symmetric | `none` / `unknown` | normal-first; do not call palsy |
| rest already asymmetric | account for baseline | only movement change above baseline counts |

**Do not** let a 4-vs-1 vote automatically overrule the video. If the video is
judged normal by a clinician, four weak model calls are still false positives:
raise the evidence bar, do not lower it to "win" a vote.

### 2.3 What to report

- `affected_side`: `none` | `image-left` | `image-right` | `mixed` | `unknown`
  (keep an explicit image-side prefix; do not silently convert to anatomical).
- `side_evidence`: list of `{action, side, movement, asymmetry, confidence,
  strength}`.
- `mixed_laterality`: boolean.
- `side_confidence`: high/moderate/low, based on number/strength/consistency.
- `recheck_targets`: clips that conflict or are weak.

## 3. Synkinesis classification

### 3.1 Inclusion rule (strict)

Count an event only when **all** are true:

1. target movement is happening;
2. a **non-target** region moves involuntarily;
3. the movement is **unilateral** and on the **same side as the affected side**
   (ipsilateral);
4. it is time-locked to the target movement (during it or 0-3 s after);
5. normal effort, squint, speech, blink, swallow, head motion or camera shake
   do not explain it.

**Not synkinesis:** bilateral/symmetric eye narrowing during big smile or nose
wrinkle; bilateral mouth movement during forced eye closure; contralateral
movement; voluntary grimace; a blink. Score `synkinesis_0_3 = 0` and note the
reason. If the affected side is unknown/mixed, do not assign synkinesis unless
the unilateral movement is unmistakable; otherwise 0 + uncertainty.

### 3.2 Types

| Type | Trigger | Non-target movement (affected side) | Typical scale use |
|---|---|---|---|
| `oculo-oral` | smile, pucker, puff | eye narrowing / squint | `sb.synk_smile`, `syd.synkinesis` |
| `oro-ocular` | eye closure, blink | mouth corner pull/down, lip narrowing | `sb.synk_eye_closure`, `syd.synkinesis` |
| `neck-platysma` | smile, eye closure | neck banding/tightening | `syd.synkinesis`, `sb.synk_*` |
| `chin-mentalis` | smile, eye closure | chin dimpling | `sb.synk_*`, `syd.synkinesis` |
| `nasal` | eye closure, smile | nostril flare | `sb.synk_*`, `syd.synkinesis` |

For each event record: `type`, `side` (image side), `trigger_action`,
`onset`, `offset`, `severity_0_3`, `unilateral` (true), `evidence` (video time
range), `confidence`. Keep **one event per type/side**; merge repeated twitches
within the same trigger.

### 3.3 Severity

- 1 = small unilateral twitch, only clear on close video;
- 2 = clear unilateral co-movement, noticeable;
- 3 = obvious, sustained, functionally relevant.

A bilateral effort movement is **0**, not 1.

## 4. Output object (proposal for the consistency stage)

```json
{
  "affected_side": "mixed",
  "side_evidence": [
    {"action": "big_smile", "side": "image-left", "movement": 4, "asymmetry": 0.4, "strength": "weak"}
  ],
  "mixed_laterality": true,
  "side_confidence": "low",
  "recheck_targets": ["lip_pucker"],
  "synkinesis_events": [
    {"type": "oculo-oral", "side": "image-left", "trigger_action": "big_smile",
     "onset": 2.6, "offset": 2.8, "severity_0_3": 1, "unilateral": true}
  ],
  "synkinesis_types": ["oculo-oral"],
  "notes": ["bilateral eye squint during nose wrinkle = effort, not synkinesis"]
}
```

## 5. Recheck loop

1. If `mixed_laterality` or a weak/conflicting side, re-watch the conflicting
   clips with the video at higher fps (10-12 fps), explicit image-side rule and
   the first-pass observations.
2. Ask the model to report the weak **image side** and two supporting features;
   do not let it "copy" the majority side.
3. If the conflict persists, keep `mixed`/`unknown` and low confidence; do not
   average or force a side. Recompute totals only from the unchanged
   movement/asymmetry values; side labels do not enter the arithmetic.
4. For synkinesis, re-watch the full video (not keyframes) and check whether
   the non-target movement is unilateral and ipsilateral. If bilateral or
   contralateral, set 0.
5. Report what changed and why; keep first-pass outputs for audit.

## 6. Current-case notes (2026-12-14)

- **Old-rule run (v3):** side votes were image-left in gentle_smile, big_smile,
  puff_cheeks, raise_upper_lip and image-right in lip_pucker; rest symmetric.
  That was a **mixed-laterality conflict**, not a clean unilateral palsy; a
  naive majority would have been wrong. The laterality-conflict and synkinesis
  flags were model over-calls on a video the clinician judged normal.
- **Precision-first run (v5):** normal-first + critic; first pass gave only
  lip_pucker 4/0.3, which the critic downgraded to 5/0 using normalized
  MediaPipe evidence; side votes = 0 -> `affected_side=none`; all synkinesis 0.
- **Synkinesis:** forced_eye_closure (bilateral mouth corners), big_smile
  (image-right eye narrowing; contralateral to the earlier image-left pattern),
  nose_wrinkle (bilateral eye squint) are **not** unilateral ipsilateral
  synkinesis and must be 0. The critic/recheck must confirm this on video.
- If the video is normal, the correct consistency result is
  `affected_side=none`, `synkinesis=0`; per-clip positives from the old prompt
  were model over-calls, not evidence of palsy.
