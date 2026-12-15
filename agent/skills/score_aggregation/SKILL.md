# Skill: Score Aggregation (per-action observations -> three scale reports)

**Use when:** every approved clip has an `ExpressionAnalysis` and the agent must
produce the final HB / Sunnybrook / Sydney report.
**Produce:** `AggregatedReport` (`report.json`) + `report.md`.
**Rule:** the rule engine does all arithmetic. The VLM's item observations are
inputs; its totals (if any) are ignored.

---

## 1. Inputs and preconditions

- `manifest.json` with `status="approved"`; analyses for all approved candidates.
- Per action, the **default attempt** is the last complete attempt
  (`attempt_index` highest with `is_complete`/quality acceptable). All attempts
  stay available for audit; the report states which attempt was used.
- If an approved action has no analysis or the analysis `status="failed"`, the
  action is **missing** (not normal).
- Never re-open the VLM from this stage; totals must be reproducible offline.

## 2. Value mapping (regional scores -> scale items)

All values below are **integers** in the stated ranges. `movement_0_5` is
higher-is-better; `asymmetry_0_1` and `synkinesis_0_3` are higher-is-worse.

### 2.1 Sunnybrook

| Scale item | Source action analysis | Field |
|---|---|---|
| `sb.vol_forehead` | raise_eyebrows | `movement_0_5` |
| `sb.vol_eye_closure` | best attested of gentle_eye_closure / forced_eye_closure | `movement_0_5` |
| `sb.vol_smile` | best attested of gentle_smile / big_smile | `movement_0_5` |
| `sb.vol_snarl` | best attested of nose_wrinkle / raise_upper_lip / depress_lower_lip (tie-break: raise_upper_lip > nose_wrinkle > depress_lower_lip) | `movement_0_5` |
| `sb.vol_lip_pucker` | lip_pucker | `movement_0_5` |
| `sb.synk_forehead` | raise_eyebrows | `synkinesis_0_3` |
| `sb.synk_eye_closure` | eye-closure analysis used above | `synkinesis_0_3` |
| `sb.synk_smile` | smile analysis used above | `synkinesis_0_3` |
| `sb.synk_snarl` | snarl analysis used above | `synkinesis_0_3` |
| `sb.synk_lip_pucker` | lip_pucker | `synkinesis_0_3` |
| `sb.rest_eye` | rest analysis | `rest_eye_0_2` |
| `sb.rest_cheek` | rest analysis | `rest_cheek_0_2` |
| `sb.rest_mouth` | rest analysis | `rest_mouth_0_2` |

"Best attested" = valid, non-failed analysis with the highest confidence; on a
tie prefer the more specific action (big_smile over gentle_smile, forced over
gentle closure, raise_upper_lip over the other snarl expressions).

`repeated_blinking` has no Sunnybrook voluntary item; its eye-closure quality
may support `sb.vol_eye_closure` only if no closure clip exists (note it), and
its oculo-oral movement feeds `synk` evidence and Sydney.

### 2.2 Sydney (original: movement 0-15 + synkinesis 0-3 **separate**)

Branch = best valid expression mapped to that branch; do not average branches
and do not add synkinesis into the movement total.

| Branch item | Source actions | Crosswalk |
|---|---|---|
| `syd.temporal` | raise_eyebrows | movement 1-5 -> 0-3 |
| `syd.zygomatic` | gentle_eye_closure / forced_eye_closure / repeated_blinking | movement -> 0-3 |
| `syd.buccal` | gentle_smile / big_smile / puff_cheeks / nose_wrinkle / raise_upper_lip / lip_pucker | movement -> 0-3 |
| `syd.marginal_mandibular` | depress_lower_lip | movement -> 0-3 |
| `syd.cervical` | platysma | movement -> 0-3 |
| `syd.synkinesis` | max `synkinesis_0_3` over all analyses | 0-3 (higher is worse) |

**P1 crosswalk (project-operational, NOT a validated conversion):**

| `movement_0_5` | `syd.*` branch |
|---|---|
| 5 | 3 |
| 4 | 2 |
| 3 | 2 |
| 2 | 1 |
| 1 | 0 |

The 4 -> 2 step is intentionally conservative: "almost complete with mild
asymmetry" is not a normal branch. The coarseness is recorded in the report
notes and caps mapped Sydney confidence at `moderate`; a clinician must review
both scales. The crosswalk is versioned with the rule engine and must not be
presented as a validated Sunnybrook->Sydney conversion.

A branch is missing only when **every** mapped action is missing; otherwise use
the available expressions and note the reduced evidence.

### 2.3 HB (global grade I-VI, higher is worse)

The P1 rule engine derives a candidate grade from the aggregate findings. This
is an explicit project rule table -- **not** a validated HB algorithm -- and a
clinician must always confirm it.

Definitions (from available expression analyses only):

- `mv_eye` = max movement among gentle/forced eye closure.
- `mv_brow`, `mv_smile`, `mv_snarl`, `mv_pucker` = mapped movement as in 2.1.
- `mv_min` / `mv_mean` = min / mean over all available expression `movement_0_5`.
- `rest_raw` = `rest_eye_0_2 + rest_cheek_0_2 + rest_mouth_0_2` (0-6);
  unavailable if any rest item is missing.
- `synk_max` = max `synkinesis_0_3` over analyses (0 if all are 0, `None` if no
  analysis provides it).
- `n_expr` = number of available expression analyses.

Rule table, **first match wins**:

| Order | Grade | Condition |
|---|---|---|
| 1 | `None` | `n_expr < 6` or `rest_raw is None` -> insufficient; provisional |
| 2 | VI | `n_expr >= 8` and all available movement `== 1` and `synk_max in (None, 0)` and `rest_raw >= 3` |
| 3 | V | `mv_min <= 2` and `mv_eye <= 2` and `mv_smile <= 2` |
| 4 | IV | (`mv_eye <= 3` and `mv_brow <= 3`) or `synk_max >= 3` or (`rest_raw >= 3` and `mv_eye <= 3`) |
| 5 | III | `mv_eye >= 3` and (`mv_brow`, `mv_smile`, `mv_snarl` or `mv_pucker` `<= 3`, or `rest_raw >= 1`) |
| 6 | I | all available movement `== 5` and `synk_max == 0` and `rest_raw == 0` |
| 7 | II | all available movement `>= 4` and `synk_max <= 1` and `rest_raw == 0` |
| 8 | `None` | no rule matched -> inconsistent/insufficient; provisional |

Support items (descriptive evidence, no arithmetic): `hb.rest_symmetry` from
`rest_raw` (`0->0`, `1-2->1`, `3-4->2`, `5-6->3`), `hb.voluntary_motion` from
`mv_mean` (`>=4.5->0`, `>=3.5->1`, `>=2.5->2`, else `3`), `hb.synkinesis` =
`synk_max` (or missing). Every HB grade must cite the supporting observations.

## 3. Deterministic arithmetic (use `fp.scales`, never your own sums)

```python
from fp.scales import build_scale_scores, validate_scores

scores = build_scale_scores({
    "HB": hb_items,                  # {"hb.grade": grade, "hb.rest_symmetry": rest_s}
    "Sunnybrook": sunnybrook_items,  # item ids from section 2.1
    "Sydney": sydney_items,          # five branches + syd.synkinesis
})
issues = validate_scores(scores)     # [] means internally consistent
```

Formulas implemented by `fp/scales` (do not re-derive):

- Sunnybrook resting symmetry `RS = 5 * (rest_eye + rest_cheek + rest_mouth)`,
  clamped 0-20.
- Sunnybrook voluntary movement `VM = 4 * (vol_forehead + vol_eye_closure +
  vol_smile + vol_snarl + vol_lip_pucker)`, 20-100.
- Sunnybrook synkinesis `SYNK = sum(5 items)`, 0-15.
- Sunnybrook composite `VM - RS - SYNK`, clamped 0-100 (negative -> 0 with a
  note).
- Sydney movement total `= sum(5 branch items)`, 0-15; `synkinesis_total` is the
  separate 0-3.
- HB total = grade 1-6.

If a required item is missing, the builder emits `missing=True` and a `None`
total (provisional). Never interpolate or "borrow" a value.

## 4. Missing data rules

1. Missing action -> its mapped scales/items become missing; derived totals
   become `None`; the report is `provisional`.
2. A missing expression does not invalidate the whole video: report per-item
   completeness and the affected sub-scores only.
3. Never substitute the contralateral side, the previous attempt, or a "normal"
   default. A `failed` analysis is missing evidence, not a normal score.
4. Report `data_completeness`: `available_actions / 12` and per-scale
   `evaluable_items / required_items`.

## 5. Isolated-abnormality rule (required)

Definitions:

- `abnormal_actions` = analyses whose mapped Sunnybrook voluntary item `<= 4`
  (only 5 is normal; 4 is mild but definite abnormality), or whose
  `asymmetry_0_1 >= 0.3`.
- `rest_abnormal` = any `sb.rest_eye` / `sb.rest_cheek` / `sb.rest_mouth` `>= 1`.
- `synk_abnormal` = any `synkinesis_0_3 >= 1` (SB or Sydney synkinesis).

Rule:

- If `len(abnormal_actions) == 1` **and** rest is normal **and** no synkinesis:
  - `consistency.isolated_abnormality = true`;
  - cap report confidence at `moderate` (never `high`);
  - add note: "Single abnormal action with normal rest and no synkinesis; this
    may be a normal variant, a clip artefact, or a focal deficit. Do not upgrade
    severity from one clip; clinician review required.";
  - if the HB table would return grade IV or worse because of that single
    action, set the HB result to provisional and state the dependency.
- If `>= 2` abnormal actions, or rest is abnormal, or synkinesis is present:
  the finding is consistent; no confidence cap (normal confidence rules apply).
- A human reviewer may override the flag; record the override (reviewer, reason)
  in `review.json` and in the report notes.

This implements `docs/03_requirements_v0.3.md` FR-10/D11 and
`docs/11_agent_architecture.md` section 7. It prevents one noisy clip from
driving a severe grade.

### 5.1 Normal-first and consistency overlay (skill target; code pending)

The clinical reviewer has clarified two rules that are now in the analysis and
cross-expression skills:

1. **Movement is primarily a symmetry/reduced-excursion grade.** A normal exam
   must stay 5/0; a single-frame, glasses/lighting or natural asymmetry must not
   lower it. **Only 5 is normal; 4 is mild but definite abnormality.**
   The critic must decide whether a 4 is clinically significant; if not, it
   should be 5.
2. **Synkinesis is unilateral and ipsilateral to the affected side.** Bilateral
   effort (both eyes narrowing during smile/nose wrinkle, both mouth corners
   during forced closure) is **0**; contralateral movement is not synkinesis.
3. **Side is a cross-expression decision.** A weak single clip does not define a
   side; conflicting clips (A left, B right) become `mixed/indeterminate`, not a
   palsy diagnosis. See
   [`../cross_expression_consistency/SKILL.md`](../cross_expression_consistency/SKILL.md).

**Implementation status:** the aggregate thresholds are now
`movement_0_5 <= 4 OR asymmetry_0_1 >= 0.3` (only 5 is normal). The
cross-expression / critic stages still need to enforce the unilateral-synkinesis
and mixed-laterality rules before final scores; treat side-level and synkinesis
claims as provisional until the critic/recheck has run. Do not change scores
silently; record each override and require clinician review.

## 6. Cross-checks (flag, never auto-correct)

Run after building the three `ScaleScore` objects:

1. `validate_scores(scores) == []`. Any issue -> `needs_review=true`, keep the
   report provisional, do not publish.
2. Sydney: `syd.movement_total == sum(5 branches)` and `0-15`;
   `synkinesis_total` separate `0-3`. If a value looks like branch sum +
   synkinesis (0-18), flag "revised composite detected; original Sydney is
   0-15 + separate 0-3".
3. Sunnybrook: composite equals `VM - RS - SYNK`; ranges respected.
4. HB vs Sunnybrook / Sydney (informational notes):
   - HB I with Sunnybrook composite `< 90` -> inconsistency note.
   - HB II with Sunnybrook composite `< 75` -> note.
   - HB V/VI with Sunnybrook composite `> 40` -> note.
   - HB I/II with Sydney movement `< 12` -> note.
   - HB VI with any synkinesis `> 0` -> note (HB VI implies no synkinesis).
   - Sydney synkinesis `>= 2` while Sunnybrook synkinesis total `<= 2` -> note.
5. HB support items (`hb.rest_symmetry`, `hb.voluntary_motion`,
   `hb.synkinesis`) must be consistent with the grade's rationale.
6. Evidence: every scored item points to at least one analysis/clip/frame.

Cross-check failures set `consistency.needs_review=true`; they never change a
score silently.

## 7. Output

`AggregatedReport` (see
[`reference/schemas.md`](../../reference/schemas.md)):

```json
{
  "video": "data/video/mock_video.mp4",
  "scores": {"HB": {"total": 2, "items": []}, "Sunnybrook": {"total": 72, "items": []}, "Sydney": {"total": 12, "items": [], "synkinesis_total": 1}},
  "analyses": [],
  "consistency": {
    "isolated_abnormality": false,
    "needs_review": false,
    "issues": [],
    "data_completeness": {"available_actions": 12, "required_actions": 12, "fraction": 1.0}
  },
  "confidence": "moderate",
  "notes": [],
  "created_at": "2026-12-14T00:00:00+00:00"
}
```

`report.md` must contain, in this order: video id; data completeness; HB grade +
supporting findings; Sunnybrook raw items, subscores and composite; Sydney
branches, movement total and separate synkinesis; confidence; missing items;
consistency flags (especially isolated abnormality); evidence links; model /
prompt / rule versions; "research decision support, not a diagnosis" statement.

## 8. Worked example (synthetic, illustrative only)

Inputs: rest eye 0, cheek 1, mouth 1; forehead 4; eye closure 4; smile 4; snarl
4; pucker 5; synkinesis 0,1,1,0,0; Sydney buccal best expression = pucker 5.

- `RS = 5 * (0+1+1) = 10`; `VM = 4 * (4+4+4+4+5) = 84`; `SYNK = 2`;
  composite = `84 - 10 - 2 = 72`.
- Crosswalk: temporal 4->2, zygomatic 4->2, buccal max(4->2, 5->3) = 3,
  marginal (depress lower lip) 4->2, cervical (platysma) 5->3 -> movement total
  `12`; synkinesis `1` (separate).
- HB rule: `rest_raw = 2`, `mv_eye = 4 >= 3`, `rest_raw >= 1` -> **III**
  (first matching rule after VI/V/IV fail).
- Not isolated: multiple abnormal actions (rest abnormal, synkinesis present).
- Report marked `provisional` only if any required item is missing; confidence
  `moderate` because of the P1 crosswalk and single-rater context.

## 9. Self-check

- [ ] Totals computed only by `fp.scales`; `validate_scores` empty.
- [ ] Sydney movement and synkinesis are separate; no 0-18.
- [ ] Missing items explicit; affected totals `None`/provisional.
- [ ] Isolated-abnormality rule evaluated and recorded.
- [ ] Every item has evidence or a missing marker.
- [ ] Model, prompt and rule versions recorded.
- [ ] No diagnosis, prognosis or treatment language.
