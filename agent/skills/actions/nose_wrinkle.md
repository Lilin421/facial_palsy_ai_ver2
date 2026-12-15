# Action: Nose Wrinkle (`nose_wrinkle`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral eye squint during nose wrinkle is normal effort, not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** levator labii superioris alaeque nasi, procerus, nasalis; nose/upper
midface (buccal branch). **Attempt:** active wrinkling of the nasal
dorsum/alae with movement centred on the nose, held >=1 s.

## What to observe
- Rest: nasal bridge, alar creases, nostril shape, upper-lip position.
- Onset: procerus/nasalis recruitment, direction of pull.
- Peak: nasal dorsum wrinkling, alar elevation/narrowing, nostril flare, nasal
  root furrow, how much the upper lip participates.
- Hold/release: sustained wrinkle, return to rest.
- Synkinesis (movement + 0-3 s): eye narrowing, mouth-corner pull, chin/neck.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare dorsum creasing and alar movement L/R; wrinkles are often
  bilateral but asymmetric.
- **Caveat:** absent or one-sided nasal movement with clear effort is an
  attempt - score low. Do not require a deep wrinkle; do not mark "not
  performed" for a faint but visible nasal effort.

## Common confusions
- Raise upper lip / snarl: upper-lip elevation dominates, nose moves little.
- Sniff/inspiration: brief nostril movement, not a held wrinkle.
- Squint/photophobia: periorbital movement only.
- Disgust expression combines nose wrinkle with lip raise - note if not isolated.
- Glasses/facial hair can hide wrinkles.

## Decision rules
1. Confirm the movement is centred on the nose (dorsum/alar) rather than the lip.
2. Score wrinkle depth, symmetry and alar movement together.
3. If nose-wrinkle and upper-lip clips are hard to separate, score both and let
   aggregation use the best snarl evidence.
4. Texture/landmarks are less reliable here - lower confidence if unclear.
5. Score eye/mouth synkinesis 0-3 separately.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | nose-wrinkle movement quality |
| `asymmetry_0_1` | 0-1 | L/R wrinkle/alar asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `nasal_wrinkle_0_1` | 0-1 | 0 none, 1 deep/diffuse wrinkle |
| `nasal_wrinkle_left_0_1` | 0-1 | 0 none, 1 marked left ala |
| `nasal_wrinkle_right_0_1` | 0-1 | 0 none, 1 marked right ala |

**Informs:** `sb.vol_snarl`, `sb.synk_snarl`, `syd.buccal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "nose_wrinkle", "status": "ok", "affected_side": "left",
  "observations": ["Nasal dorsum wrinkles clearly on the right, faintly on the left.", "Left ala elevates less than right."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "nasal_wrinkle_0_1": 0.6, "nasal_wrinkle_left_0_1": 0.3, "nasal_wrinkle_right_0_1": 0.8},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 24.0, "path": "frames/c008/peak.jpg", "phase": "peak"}]
}
```
