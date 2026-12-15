# Synthetic Examples (illustrative only)

**These are synthetic, hand-written illustrative examples. They are NOT patient
data, NOT ground truth, and NOT a validated reference standard.** They exist to
calibrate wording, value ranges and confidence levels for the per-clip analysis
stage, and to give downstream agents a concrete shape to imitate.

Do not copy their scores into a report. Always analyse the actual clip.

## Files

| File | Action | What it illustrates | Expected interpretation (illustrative) |
|---|---|---|---|
| `normal_rest.json` | `rest` | symmetric neutral face | rest items 0; no synkinesis; high confidence |
| `normal_smile.json` | `big_smile` | complete symmetric smile | `sb.vol_smile=5`, `sb.synk_smile=0`, `syd.buccal=3` |
| `reduced_left_smile.json` | `big_smile` | unilateral left midface reduction | `sb.vol_smile=4`; possible isolated abnormality only if rest/synk are normal |
| `incomplete_left_eye_closure.json` | `gentle_eye_closure` | incomplete left closure | `sb.vol_eye_closure=4`; incomplete closure is an HB boundary, not a diagnosis |
| `normal_pucker.json` | `lip_pucker` | complete lip pucker | `sb.vol_lip_pucker=5`, `sb.synk_lip_pucker=0`, `syd.buccal` supported |

## Structure

Each file is a small envelope:

```json
{
  "example_type": "synthetic_illustrative_example",
  "disclaimer": "Synthetic illustrative example ... not patient data ...",
  "expected_interpretation": "One-sentence reading of what this example shows.",
  "analysis": { "...": "a valid ExpressionAnalysis object (see schemas.md)" }
}
```

Read `analysis` when using an example as few-shot context. The wrapper metadata
is for humans and must never be treated as an observation.

## How to use these examples

- **Per-clip analysis** (`skills/expression_analysis/SKILL.md`): when a clip is
  ambiguous or confidence is low, compare its pattern with the closest example
  to calibrate language and score ranges. Do not copy values.
- **Rest baseline**: `normal_rest.json` shows how a clean rest observation is
  written.
- **Unilateral reduction**: `reduced_left_smile.json` shows the "attempted,
  reduced" language (not "missing", not "not performed").
- **Incomplete closure**: `incomplete_left_eye_closure.json` shows how to report
  residual sclera without over-calling severity.
- **Aggregation** (`skills/score_aggregation/SKILL.md`): use the expected
  interpretation column as a sanity check for the mapping, not as data.

## Hard rules

1. Synthetic only. Never add a real patient's clip, frames or scores here.
2. Every example must remain schema-valid (`reference/schemas.md`, schema 4 for
   the inner `analysis` object).
3. Values are illustrative: `movement_0_5` integers 1-5, `asymmetry_0_1` 0-1,
   `synkinesis_0_3` integers 0-3, action-specific extras 0-1.
4. If a rule or score range changes, update the examples in the same change so
   the knowledge base stays consistent.
5. Do not let an example's `affected_side` or scores bias the analysis of a
   different patient.

## Validation

```bash
python -c "import json, glob; [json.load(open(p, encoding='utf-8')) for p in glob.glob('agent/examples/*.json')]; print('examples: valid JSON')"
```

The workflow for a new example: make the clinical pattern concrete, check the
inner `analysis` against `reference/schemas.md`, then update the table above.
