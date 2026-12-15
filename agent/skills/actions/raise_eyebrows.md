# Action: Raise Eyebrows (`raise_eyebrows`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** frontalis, forehead/brow (temporal branch). **Attempt:** sustained
(>=1 s) bilateral brow elevation with forehead wrinkles, not a surprised flash.

## What to observe
- Rest: brow height, forehead tone, pre-existing asymmetry or ptosis.
- Onset: effort, delay, side-to-side timing.
- Peak: brow elevation height L/R, forehead wrinkle presence/depth L/R.
- Release: return to rest, overshoot, associated eye/mouth movement.
- Synkinesis (movement + 0-3 s): eye narrowing, mouth-corner pull, neck bands.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare each brow with the patient's own rest and contralateral brow;
  use the anatomical side, not camera side.
- **Caveat:** a faint, one-sided or wrinkle-free brow lift is still an attempt:
  score low, never "not performed". Hair fringe, glasses or a hat can hide the
  forehead; record occlusion.

## Common confusions
- Surprise flash (<1 s) is not a sustained attempt; low brow at rest is not
  necessarily weak frontalis.
- Healthy-side frontalis overactivity can exaggerate asymmetry.
- Eye narrowing during the raise is synkinesis, not part of the action.

## Decision rules
1. Attempted if visible frontalis effort or any brow/forehead movement occurs.
2. `movement_0_5` from peak brow elevation plus wrinkle development, relative to
   the patient's best-observed side.
3. `asymmetry_0_1` from the peak difference, not from rest.
4. Documented brow surgery/botulinum is context only; never infer it from image.
5. Score synkinesis separately with the non-target region and timing.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | brow/forehead movement quality |
| `asymmetry_0_1` | 0-1 | L/R peak asymmetry (higher worse) |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `brow_elevation_left_0_1` | 0-1 | 0 none, 1 full elevation |
| `brow_elevation_right_0_1` | 0-1 | 0 none, 1 full elevation |
| `forehead_wrinkle_left_0_1` | 0-1 | 0 none/flat, 1 deep wrinkles |
| `forehead_wrinkle_right_0_1` | 0-1 | 0 none/flat, 1 deep wrinkles |

**Informs:** `sb.vol_forehead`, `sb.synk_forehead`, `syd.temporal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "raise_eyebrows", "status": "ok", "affected_side": "left",
  "observations": ["Reduced left brow elevation at peak.", "Left forehead wrinkles are shallower than right."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "brow_elevation_left_0_1": 0.5, "brow_elevation_right_0_1": 0.9},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 6.2, "path": "frames/c001/peak.jpg", "phase": "peak"}]
}
```
