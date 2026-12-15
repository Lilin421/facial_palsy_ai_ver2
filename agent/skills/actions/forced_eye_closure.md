# Action: Forced Eye Closure (`forced_eye_closure`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral mouth-corner movement during forced closure is effort/mass movement, not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** orbicularis oculi (orbital part) with corrugator, procerus and cheek
elevators; periorbital (zygomatic branch). **Attempt:** maximal-effort lid
closure with visible force signs, held >=1 s.

## What to observe
- Rest: fissure width, brow tone, cheek position.
- Onset: recruitment speed, brow furrow, cheek rise.
- Peak: lid contact, residual scleral show, eyelash inversion, periorbital
  wrinkling, cheek elevation.
- Hold/release: persistence of force signs, return to rest, rebound.
- Synkinesis (movement + 0-3 s): mouth-corner pull, chin dimpling, neck bands.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare completeness, force signs and cheek elevation; the affected
  side may show absent force signs even with partial closure.
- **Caveat:** minimal movement or absent force signs in severe palsy is still an
  attempt. A patient may "cheat" by lowering the brow or lifting the cheek -
  describe the strategy; do not count it as normal closure.

## Common confusions
- Gentle closure (no force signs) - if unsure prefer gentle and note ambiguity.
- Bell's phenomenon (upward eye roll with lids open); squint/photophobia (narrowing without full closure).
- Botulinum toxin or prior surgery can weaken force signs; documented context
  only, never inferred.

## Decision rules
1. Use force signs to confirm the forced attempt and separate it from gentle.
2. Score completeness from lid contact, not from brow effort.
3. Complete closure with effort is not automatically normal: check symmetry and
   release.
4. If gentle and forced clips exist, report which informs `sb.vol_eye_closure`.
5. Score synkinesis 0-3 separately; it is often strong after forced closure.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | maximal-effort closure quality |
| `asymmetry_0_1` | 0-1 | L/R completeness/effort asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `closure_completeness_left_0_1` | 0-1 | 0 none, 1 complete |
| `closure_completeness_right_0_1` | 0-1 | 0 none, 1 complete |
| `scleral_show_left_0_1` | 0-1 | 0 none, 1 maximal visible sclera |
| `scleral_show_right_0_1` | 0-1 | 0 none, 1 maximal visible sclera |
| `force_signs_0_1` | 0-1 | 0 absent, 1 marked (furrow/cheek lift) |

**Informs:** `sb.vol_eye_closure`, `sb.synk_eye_closure`, `syd.zygomatic`, HB.

## Output example (synthetic, illustrative only)
```json
{
  "action": "forced_eye_closure", "status": "ok", "affected_side": "left",
  "observations": ["Left eye leaves a 2 mm residual fissure with effort.", "Force signs are weaker on the left."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 1,
                      "closure_completeness_left_0_1": 0.8, "force_signs_0_1": 0.7},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 10.4, "path": "frames/c003/peak.jpg", "phase": "peak"}]
}
```
