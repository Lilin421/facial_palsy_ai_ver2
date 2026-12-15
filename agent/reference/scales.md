# Reference: Scales (HB, Sunnybrook, Sydney)

Three scales are reported at item level, then totalled by the deterministic rule
engine (`src/fp/scales/`, FR-10/FR-11). Item ids are frozen in
`src/fp/scales/items.py`; do not rename them.

## 1. Direction conventions

| Scale | Direction | Normal |
|---|---|---|
| House-Brackmann (HB) | higher is worse | I |
| Sunnybrook | higher is better | 100 |
| Sydney regional movement | higher is better | 15/15 |
| Sydney synkinesis | higher is worse | 0/3 |

Internally store severity as "higher is worse" and convert only when rendering
the scale's native direction. Never mix the directions in the same calculation.

## 2. House-Brackmann (HB)

HB is an ordinal global grade I-VI. The VLM proposes the grade from whole-face
findings; the rule engine stores it and validates the range. It is **not**
computed by arithmetic.

| Grade | Meaning (summary) |
|---|---|
| I | Normal symmetrical function in all areas. |
| II | Mild dysfunction: slight weakness on close inspection, minimal synkinesis, normal resting tone, complete eye closure with minimal effort. |
| III | Moderate dysfunction: obvious but not disfiguring weakness; may not lift brow; complete eye closure with effort; asymmetric mouth; obvious but not disfiguring synkinesis/mass movement. |
| IV | Moderately severe: obvious disfiguring weakness; inability to lift brow; incomplete eye closure; asymmetric mouth with maximal effort; severe synkinesis/mass movement/spasm. |
| V | Severe: barely perceptible motion; incomplete eye closure; slight mouth-corner movement. |
| VI | Total paralysis: no movement, loss of tone, no synkinesis. |

Item ids:

| Item id | Type | Range | Notes |
|---|---|---|---|
| `hb.grade` | integer | 1-6 | **Total** is this grade; higher is worse |
| `hb.rest_symmetry` | descriptive number | 0-3 (0.5 steps allowed) | 0 normal, 3 severe resting asymmetry |
| `hb.voluntary_motion` | descriptive number | 0-3 (0.5 steps allowed) | 0 normal, 3 no movement |
| `hb.synkinesis` | descriptive number | 0-3 (0.5 steps allowed) | 0 none, 3 severe |

The three support items are evidence for the grade, not extra arithmetic. The
P1 aggregate rule table for deriving a candidate grade is in
`skills/score_aggregation/SKILL.md` (project-operational, clinician confirms).

## 3. Sunnybrook Facial Grading System

Items (13 required for a computable composite):

| Group | Item id | Allowed value | Meaning |
|---|---|---|---|
| Resting symmetry | `sb.rest_eye` | 0/1 (accepted 0-2) | 0 normal; 1 narrow/wide/eyelid surgery |
| | `sb.rest_cheek` | 0/1/2 | 0 normal; 1 less/more pronounced fold; 2 absent |
| | `sb.rest_mouth` | 0/1 (accepted 0-2) | 0 normal; 1 corner dropped or pulled up/out |
| Voluntary movement | `sb.vol_forehead` | 1-5 | 1 unable/none, 5 complete/normal |
| | `sb.vol_eye_closure` | 1-5 | gentle eye closure |
| | `sb.vol_smile` | 1-5 | open-mouth smile (teeth) |
| | `sb.vol_snarl` | 1-5 | snarl / lift upper lip / depress lower lip |
| | `sb.vol_lip_pucker` | 1-5 | lip pucker / blow kiss |
| Synkinesis | `sb.synk_forehead` | 0-3 | 0 none, 3 severe |
| | `sb.synk_eye_closure` | 0-3 | |
| | `sb.synk_smile` | 0-3 | |
| | `sb.synk_snarl` | 0-3 | |
| | `sb.synk_lip_pucker` | 0-3 | |
| Derived | `sb.composite` | 0-100 | computed, never VLM-supplied |

### 3.1 Operational rules for movement and synkinesis (project)

These rules are a clinical-safety overlay for the agent; they do not change the
published Sunnybrook arithmetic.

- **Clinical-significance gate:** only call a finding abnormal if a facial-nerve
  expert would call it pathological, not "normal with a little natural
  asymmetry". If the clinician would say "normal", use movement 5, asymmetry
  <=0.2, synkinesis 0.
- **Movement (1-5) is primarily a symmetry/reduced-excursion grade.** **Only 5
  is normal.** 4 = mild but definite abnormality; 3 = clear asymmetry or
  moderate under-excursion; 2 = marked; 1 = no movement. A normal exam is a
  valid result: default to 5 when there is no reproducible asymmetry. Do not
  assign 4/3 for a single-frame difference, glasses shadow, lighting, head
  turn, or natural asymmetry. `asymmetry_0_1` and `movement_0_5` must agree
  (normal 5 with <=0.2; mild abnormal 4 with 0.3-0.4; clear 3 with >=0.5).
- **Synkinesis is unilateral, involuntary, ipsilateral to the affected side**,
  time-locked to the target movement (0-3 s after included). Bilateral/symmetric
  effort (both eyes narrowing during smile/nose wrinkle; both mouth corners
  moving during forced closure) is **not** synkinesis and scores 0.
  Contralateral movement is not synkinesis. Severity anchor: 1 = subtle
  unilateral twitch, expression not painful; 2 = clear unilateral co-movement /
  tightness; 3 = obvious, sustained, **painful/strained** expression. Severe
  synkinesis makes the face look painful; a normal, non-painful expression is 0.
- If the affected side is unknown/mixed, do not assign synkinesis unless the
  unilateral movement is unmistakable; otherwise 0 + uncertainty.
- Video is required for both; keyframes alone are insufficient.

Formulas (implemented in `src/fp/scales/sunnybrook.py`):

```
RS   = 5 * (rest_eye + rest_cheek + rest_mouth)        # clamped 0-20
VM   = 4 * (vol_forehead + vol_eye_closure + vol_smile
            + vol_snarl + vol_lip_pucker)              # 20-100
SYNK = sum(5 synkinesis items)                         # 0-15
Composite = VM - RS - SYNK                             # clamped 0-100
```

A missing required item makes the affected derived score and the composite
`None` (provisional); no silent interpolation. `ScaleScore.total` is the
composite (0-100, higher is better).

## 4. Sydney Facial Nerve Grading System

Original Sydney: five nerve branches, each 0-3 (integers), regional movement
**0-15 (15 = normal)**; synkinesis is a **separate 0-3** score (higher = worse).
**There is no 0-18 total.** The revised composite that adds movement +
synkinesis is a different, non-original score; do not produce or mix it.

| Item id | Branch | Range | Meaning |
|---|---|---|---|
| `syd.temporal` | Temporal (T) | 0-3 | forehead/brow movement |
| `syd.zygomatic` | Zygomatic (Z) | 0-3 | eye closure/blink |
| `syd.buccal` | Buccal (B) | 0-3 | smile, midface, upper mouth |
| `syd.marginal_mandibular` | Marginal mandibular (M) | 0-3 | lower lip/chin |
| `syd.cervical` | Cervical (C) | 0-3 | platysma/neck |
| `syd.synkinesis` | synkinesis (separate) | 0-3 | 0 none, 3 severe |
| `syd.movement_total` | derived | 0-15 | sum of the five branches |

Branch scale: 0 = no movement (attempted but absent), 1 = small movement,
2 = moderate movement, 3 = normal movement. Score a branch from the
best-executed valid expression mapped to it (see the mapping table below).

Totals (implemented in `src/fp/scales/sydney.py`):

```
syd.movement_total = sum(5 branch items)     # 0-15, clamped
ScaleScore.synkinesis_total = syd.synkinesis # 0-3, SEPARATE
```

The original scale uses integer 0/1/2/3. A 0.5-step refinement exists in some
revised prompt versions; `validate_scores` rejects it for P1 and records a note.
A missing branch makes the movement total `None`; missing synkinesis makes
`synkinesis_total` `None`.

## 5. Action -> scale item mapping

| Action | Sunnybrook voluntary | Sunnybrook synkinesis | Sydney branch |
|---|---|---|---|
| raise_eyebrows | `sb.vol_forehead` | `sb.synk_forehead` | `syd.temporal` |
| gentle_eye_closure | `sb.vol_eye_closure` | `sb.synk_eye_closure` | `syd.zygomatic` |
| forced_eye_closure | `sb.vol_eye_closure` (best-evidenced closure) | `sb.synk_eye_closure` | `syd.zygomatic` |
| repeated_blinking | support for closure only, no own item | oculo-oral synkinesis evidence | `syd.zygomatic` |
| gentle_smile | `sb.vol_smile` (best-evidenced smile) | `sb.synk_smile` | `syd.buccal` |
| big_smile | `sb.vol_smile` (preferred when valid) | `sb.synk_smile` | `syd.buccal` |
| puff_cheeks | no own item | -- | `syd.buccal` |
| nose_wrinkle | `sb.vol_snarl` (best-evidenced snarl) | `sb.synk_snarl` | `syd.buccal` |
| raise_upper_lip | `sb.vol_snarl` (tie-break preference) | `sb.synk_snarl` | `syd.buccal` |
| depress_lower_lip | `sb.vol_snarl` (support) | `sb.synk_snarl` | `syd.marginal_mandibular` |
| platysma | no own item | -- | `syd.cervical` |
| lip_pucker | `sb.vol_lip_pucker` | `sb.synk_lip_pucker` | `syd.buccal` |

The 1-5 -> 0-3 Sydney crosswalk used by P1 aggregation is documented in
`skills/score_aggregation/SKILL.md`; it is project-operational, not validated.

## 6. Validation and GT comparison

```python
from fp.scales import (
    build_hb_score, build_sunnybrook_score, build_sydney_score,
    build_scale_scores, validate_scores, compare_gt,
)

scores = build_scale_scores({
    "HB": {"hb.grade": 2},
    "Sunnybrook": {
        "sb.rest_eye": 0, "sb.rest_cheek": 1, "sb.rest_mouth": 1,
        "sb.vol_forehead": 4, "sb.vol_eye_closure": 4, "sb.vol_smile": 4,
        "sb.vol_snarl": 4, "sb.vol_lip_pucker": 5,
        "sb.synk_forehead": 0, "sb.synk_eye_closure": 1, "sb.synk_smile": 1,
        "sb.synk_snarl": 0, "sb.synk_lip_pucker": 0,
    },
    "Sydney": {
        "syd.temporal": 2, "syd.zygomatic": 2, "syd.buccal": 3,
        "syd.marginal_mandibular": 2, "syd.cervical": 3, "syd.synkinesis": 1,
    },
})
issues = validate_scores(scores)   # [] == internally consistent
# expected here: SB composite 72, Sydney movement 12 + synkinesis 1
```

`validate_scores` returns human-readable issues (never auto-fixes): out-of-range
values, non-integer values, derived-total mismatches, Sydney 0-18 mixing,
missing items with a non-provisional total, duplicate/unknown item ids, and
`synkinesis_total` used outside Sydney.

GT comparison is per item (`compare_gt(scores, gt)` -> list of `GTComparison`
with `gt_value`, `ai_value`, `delta`, `agree`). The current reference is a
single senior clinician's item scores; reports must say "AI vs single-rater
reference", not "validated accuracy". Total-score comparison never substitutes
for item-level comparison.

## 7. Common scale errors

- Adding Sydney synkinesis to the movement total (0-18) -- **forbidden** in P1.
- Reporting Sunnybrook `VM - RS + SYNK` or forgetting the negative clamp.
- Treating HB as a 0-100 score or reversing its direction.
- Filling a missing item with 0 or with the contralateral value.
- Letting the VLM output `sb.composite`/`syd.movement_total`; the rule engine
  overrides and records the override.
- Presenting a P1 rule-table HB grade or a crosswalked Sydney branch as a
  validated result.
