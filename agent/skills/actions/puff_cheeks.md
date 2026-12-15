# Action: Puff Cheeks (`puff_cheeks`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral eye narrowing during a puff is effort, not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** buccinator, orbicularis oris (lip seal), cheek elevators; cheeks/mouth
(buccal branch). **Attempt:** lips sealed, both cheeks inflated with air and held
>=1 s. Blowing, exhaling or puckering is not this action.

## What to observe
- Rest: cheek volume, lip seal, nasolabial folds, mouth symmetry.
- Onset: lip seal first, then air inflation; symmetry of inflation.
- Peak: cheek inflation L/R (outward volume, tautness, rounding), lip seal,
  air leak (loss of inflation, sound, one-sided deflation), nasal flaring.
- Hold/release: ability to hold without leaking; deflation pattern.
- Synkinesis (movement + 0-3 s): eye narrowing, forehead, chin/neck movement.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare outward cheek fullness and tautness; the affected side may
  inflate less or leak through an incompetent lip seal.
- **Caveat:** a small one-sided puff or immediate leak is still an attempt -
  score partial inflation, note the leak. Seal failure is distinct from absent
  buccinator movement; describe both.

## Common confusions
- **Blow kiss (often repeated 3x): that is `lip_pucker`, not puff cheeks.**
  Cheeks are not inflated; the lips protrude/pucker.
- Blowing/exhaling: lips open or pursed, air escapes intentionally.
- Lip pucker: lips protrude without cheek inflation.
- Sniffing/nasal breathing: slight cheek movement without a held puff.
- Speech: changing mouth shapes, not a held puff; eye narrowing (oro-ocular) is synkinesis.

## Decision rules
1. Require a sealed-lip, held inflation to call it a full attempt.
2. Score inflation amount, symmetry and seal integrity.
3. If the patient leaks and cannot hold, score lower and note the leak side.
4. Puff cheeks supports `syd.buccal`; it does not replace the smile item for
   Sunnybrook.
5. Score oro-ocular/neck synkinesis 0-3 separately.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | cheek inflation quality |
| `asymmetry_0_1` | 0-1 | L/R inflation asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `cheek_inflation_left_0_1` | 0-1 | 0 none, 1 full inflation |
| `cheek_inflation_right_0_1` | 0-1 | 0 none, 1 full inflation |
| `lip_seal_0_1` | 0-1 | 0 leaking/open, 1 complete seal |

**Informs:** `syd.buccal`, `syd.synkinesis`, HB support. Not a Sunnybrook
voluntary item on its own.

## Output example (synthetic, illustrative only)
```json
{
  "action": "puff_cheeks", "status": "ok", "affected_side": "left",
  "observations": ["Left cheek inflates less and leaks air at the left mouth corner.", "Right cheek inflates fully and holds."],
  "regional_scores": {"movement_0_5": 3, "asymmetry_0_1": 0.45, "synkinesis_0_3": 0,
                      "cheek_inflation_left_0_1": 0.5, "cheek_inflation_right_0_1": 0.9,
                      "lip_seal_0_1": 0.6},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 22.1, "path": "frames/c007/peak.jpg", "phase": "peak"}]
}
```
