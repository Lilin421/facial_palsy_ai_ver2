# Action: Platysma (`platysma`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** platysma with jaw depression; neck/lower face (cervical branch).
**Attempt:** visible platysma contraction - neck bands, skin tension, jaw
depression - held >=1 s. Swallowing or head turning is not this action.

## What to observe
- Rest: neck contour, visible bands, jaw position; clothing/neckline visibility.
- Onset: neck skin tightening, banding, jaw starts to depress.
- Peak: band visibility/prominence L/R, jaw depression, lower-face tension,
  mouth-corner pull downward.
- Hold/release: sustained contraction, return to rest.
- Synkinesis (movement + 0-3 s): eye narrowing, mouth movement, other
  lower-face movement.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare band prominence and jaw depression; unilateral weakness shows
  as reduced banding or asymmetric jaw pull.
- **Caveat:** absent or barely visible banding despite clear effort is still an
  attempt - score low. If the neck is hidden (clothing, crop, posture), the
  action is **not captured**: do not score from the face alone.

## Common confusions
- Swallowing: laryngeal movement without sustained neck banding.
- Head turn/neck extension: contour change without platysma bands.
- Shoulder shrug/trapezius: upper shoulder movement, not neck bands.
- Speech/breathing: minimal movement, not a held contraction.
- Clothing/collar hides the neck -> "not captured", not "normal".

## Decision rules
1. Confirm the neck is visible; otherwise mark not captured and do not score.
2. Identify sustained banding and/or jaw depression, not posture change.
3. Score band prominence and symmetry; jaw depression supports the movement.
4. This maps to `syd.cervical`; it has no Sunnybrook voluntary item.
5. Score lower-face/eye synkinesis 0-3 separately.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | platysma contraction quality |
| `asymmetry_0_1` | 0-1 | L/R banding/jaw asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `neck_band_visibility_0_1` | 0-1 | 0 none, 1 prominent bands |
| `jaw_depression_0_1` | 0-1 | 0 none, 1 clear jaw depression |

**Informs:** `syd.cervical`, `syd.synkinesis`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "platysma", "status": "ok", "affected_side": "left",
  "observations": ["Neck bands are prominent on the right and faint on the left.", "Jaw depression is asymmetric, weaker on the left."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "neck_band_visibility_0_1": 0.6, "jaw_depression_0_1": 0.7},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 30.1, "path": "frames/c011/peak.jpg", "phase": "peak"}]
}
```
