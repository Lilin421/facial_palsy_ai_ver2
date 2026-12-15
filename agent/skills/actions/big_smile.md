# Action: Big Smile (`big_smile`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral eye narrowing during a smile is effort, not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** zygomaticus major, risorius, levator labii superioris, buccinator;
midface/oral (zygomatic and buccal branches). **Attempt:** broad smile with
obvious commissure and cheek elevation and visible teeth, held >=1 s.

## What to observe
- Rest: commissure height, nasolabial fold, lip seal, cheek volume, teeth.
- Onset: corner initiation, delay, symmetry of recruitment.
- Peak: commissure excursion L/R, cheek elevation, fold depth/orientation,
  teeth per side, lip gap, gingival show.
- Hold/release: sustained peak, return to rest, corner overshoot.
- Synkinesis (movement + 0-3 s): eye narrowing, forehead/brow, chin/neck.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare excursion, cheek elevation, fold depth and tooth display;
  judge against own rest and contralateral side, not a template.
- **Caveat:** a small one-sided twitch without tooth display is still an attempt;
  score and describe. Dentures/missing teeth can hide teeth; compensatory eye
  closure is not part of the smile.

## Common confusions
- Gentle smile (closed lips, moderate lift) - use `gentle_smile`; grimace/laugh/speech are transient.
- Denture/lip support affects tooth display, not muscle; eye narrowing/forehead recruitment is synkinesis.

## Decision rules
1. Confirm a broad, sustained smile was attempted.
2. Score maximum commissure excursion, cheek elevation and fold development.
3. Teeth visibility supports the label but is not itself a movement score.
4. Use the best-evidenced smile for `sb.vol_smile`; report which clip informed.
5. Score synkinesis 0-3 separately with timing; it is common with strong smiles.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | smile movement quality |
| `asymmetry_0_1` | 0-1 | L/R excursion/fold asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `corner_excursion_left_0_1` | 0-1 | 0 none, 1 full |
| `corner_excursion_right_0_1` | 0-1 | 0 none, 1 full |
| `nasolabial_fold_left_0_1` | 0-1 | 0 flat/absent, 1 deep |
| `nasolabial_fold_right_0_1` | 0-1 | 0 flat/absent, 1 deep |
| `teeth_visibility_0_1` | 0-1 | 0 none, 1 broad display |
| `cheek_elevation_left_0_1` | 0-1 | 0 none, 1 full |
| `cheek_elevation_right_0_1` | 0-1 | 0 none, 1 full |

**Informs:** `sb.vol_smile`, `sb.synk_smile`, `syd.buccal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "big_smile", "status": "ok", "affected_side": "left",
  "observations": ["Left commissure lifts less and lags the right.", "Left nasolabial fold is flatter at peak."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.35, "synkinesis_0_3": 1,
                      "corner_excursion_left_0_1": 0.5, "corner_excursion_right_0_1": 0.9,
                      "teeth_visibility_0_1": 0.8},
  "confidence": "high",
  "evidence_frames": [{"time_sec": 15.5, "path": "frames/c006/peak.jpg", "phase": "peak"}]
}
```
