# Action: Depress Lower Lip (`depress_lower_lip`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** depressor labii inferioris, depressor anguli oris, mentalis; lower
lip/chin (marginal mandibular branch). **Attempt:** active downward lower-lip
pull with lower-tooth exposure and possible chin dimpling, held >=1 s. Not
simply opening the mouth.

## What to observe
- Rest: lower-lip height, chin crease, lower-tooth display, mouth symmetry.
- Onset: downward pull direction, mentalis recruitment.
- Peak: lower-lip depression, lower-tooth exposure L/R, lip eversion, chin
  dimpling, commissure position (depressor anguli oris can pull it down).
- Hold/release: sustained depression, return to rest.
- Synkinesis (movement + 0-3 s): eye narrowing, forehead, neck banding.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare lower-lip height and tooth exposure; unilateral marginal
  mandibular weakness produces a droop with reduced depression on that side,
  clearest at peak.
- **Caveat:** no visible movement despite clear effort is "attempted, no visible
  movement", not a failed clip. Do not require full tooth show; distinguish
  active lip depression from passive jaw opening.

## Common confusions
- Mouth opening/jaw drop: lower lip moves passively, jaw opens, tongue visible.
- Lip pucker/purse: lips protrude, lower lip does not depress.
- Speaking/grimace: variable movement, not held.
- Mentalis overactivity at rest can create a dimple unrelated to command.

## Common command wording
- "Show your bottom teeth", "show bottom tooth", "show lower teeth" are
  `depress_lower_lip` commands. Do not label this sequence as lip pucker or
  puff cheeks.

## Decision rules
1. Require active lower-lip depression, not passive jaw opening.
2. Score depression height and tooth exposure; chin dimpling supports the finding.
3. If jaw movement dominates, lower confidence and describe it.
4. This maps to `sb.vol_snarl` and `syd.marginal_mandibular`.
5. Score synkinesis 0-3 separately with timing.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | lower-lip depression quality |
| `asymmetry_0_1` | 0-1 | L/R depression asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `lower_lip_depression_0_1` | 0-1 | 0 none, 1 full depression |
| `lower_teeth_visibility_0_1` | 0-1 | 0 none, 1 broad lower-tooth display |
| `chin_dimple_0_1` | 0-1 | 0 none, 1 marked mentalis dimpling |

**Informs:** `sb.vol_snarl`, `sb.synk_snarl`, `syd.marginal_mandibular`, HB.

## Output example (synthetic, illustrative only)
```json
{
  "action": "depress_lower_lip", "status": "ok", "affected_side": "left",
  "observations": ["Lower lip depresses on the right with visible lower teeth; left depression is reduced.", "Chin dimpling is slightly weaker on the left."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "lower_lip_depression_0_1": 0.7, "lower_teeth_visibility_0_1": 0.5},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 28.2, "path": "frames/c010/peak.jpg", "phase": "peak"}]
}
```
