# Action: Raise Upper Lip (`raise_upper_lip`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** levator labii superioris, zygomaticus minor, levator anguli oris;
upper lip/midface (buccal branch). **Attempt:** active upward upper-lip
displacement with upper-tooth exposure; little nasal wrinkling; held >=1 s.

## What to observe
- Rest: upper-lip length, tooth display, nasolabial fold, nose position.
- Onset: upward pull direction, which side leads.
- Peak: upper-lip elevation (subnasale-to-lip shortening), upper-tooth exposure
  L/R, nasolabial fold depth, nostril shape (minimal if isolated).
- Hold/release: sustainable lift, return to rest.
- Synkinesis (movement + 0-3 s): eye narrowing, forehead, chin/neck movement.

## Left/right comparison and severity-adapted caveat
- **L/R:** one side may lift while the other stays low, slanting the lip line;
  compare tooth exposure and lip height at peak vs rest.
- **Caveat:** slight or one-sided lift is still an attempt - score residual
  elevation. Dentures/missing teeth/high lip line limit tooth show; do not
  require full display. Do not require nasal movement.

## Common confusions
- Nose wrinkle/snarl: nasal dominance, less upper-lip movement.
- Big smile: lateral commissure excursion and cheek elevation dominate.
- Disgust/grimace: combines lip raise, nose wrinkle, brow lowering.
- Speaking: variable lip shapes, not a held commanded lift.

## Decision rules
1. Confirm the dominant movement is upper-lip elevation.
2. Score elevation height, tooth exposure and fold deepening; keep nasal
   involvement as a note.
3. If nose-wrinkle and upper-lip clips exist, score both; aggregation uses the
   best snarl evidence (raise_upper_lip preferred on a tie).
4. This maps to `sb.vol_snarl` and `syd.buccal`.
5. Score eye/mouth synkinesis 0-3 separately.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | upper-lip movement quality |
| `asymmetry_0_1` | 0-1 | L/R elevation asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `upper_lip_elevation_0_1` | 0-1 | 0 none, 1 full elevation |
| `upper_teeth_visibility_0_1` | 0-1 | 0 none, 1 broad upper-tooth display |

**Informs:** `sb.vol_snarl`, `sb.synk_snarl`, `syd.buccal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "raise_upper_lip", "status": "ok", "affected_side": "left",
  "observations": ["Upper lip elevates on the right with clear tooth exposure; left lift is reduced.", "Left nasolabial fold deepens less."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "upper_lip_elevation_0_1": 0.7, "upper_teeth_visibility_0_1": 0.5},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 26.3, "path": "frames/c009/peak.jpg", "phase": "peak"}]
}
```
