# Action: Gentle Smile (`gentle_smile`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral eye narrowing/forehead effort during a smile is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** zygomaticus major/minor, levator labii superioris; midface/oral
(zygomatic and buccal branches). **Attempt:** closed or slightly parted smile
with commissure elevation and mild nasolabial deepening, no clear teeth, >=1 s.

## What to observe
- Rest: commissure height, nasolabial fold, lip seal, cheek volume.
- Onset: which corner starts, delay, pre-movement asymmetry.
- Peak: commissure elevation/lateral excursion L/R, nasolabial fold depth and
  orientation L/R, cheek elevation, lip parting.
- Hold/release: sustained lift, return to rest, overshoot.
- Synkinesis (movement + 0-3 s): eye narrowing, forehead movement, chin/neck.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare each corner against rest and the other side; a flatter
  nasolabial fold during a "symmetric-looking" smile is meaningful.
- **Caveat:** a small or one-sided pull is an attempt - score reduced movement
  and describe it. Do not require normal shape/symmetry. Healthy-side
  overactivity is compensatory effort, not a separate deficit.

## Common confusions
- Big smile (tooth display, broad cheek elevation) - use `big_smile`.
- Speaking/mouthing words: asymmetric lip movement without a held smile.
- Grimace or embarrassment smile recruits eye/forehead - separate it.
- Dental/denture status affects tooth display, not muscle function.

## Clipping / onset rule
- Start the clip at the **first visible commissure/cheek lift**, not when the
  doctor begins speaking. Exclude preceding speech, nodding, and mouthing "yes".
- When the doctor says "smile ... a bigger one", split at the visible transition
  to tooth display / broad cheek elevation: gentle_smile before, big_smile after.
- If the reviewer says the front of the clip is too long, trim the start to the
  first visible lift rather than shortening the end.

## Decision rules
1. Confirm a sustained commanded smile, not a transient expression.
2. Score commissure elevation/excursion plus nasolabial fold development.
3. `movement_0_5 = 5` only if excursion and fold development are full for this
   patient and repeatable.
4. If a big-smile clip exists, analyse both; the smile item uses the
   best-evidenced smile (prefer big smile when both are valid).
5. Palpebral narrowing/forehead recruitment during the smile is synkinesis.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | smile movement quality |
| `asymmetry_0_1` | 0-1 | L/R excursion/fold asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `corner_excursion_left_0_1` | 0-1 | 0 none, 1 full lateral/upward excursion |
| `corner_excursion_right_0_1` | 0-1 | 0 none, 1 full lateral/upward excursion |
| `nasolabial_fold_left_0_1` | 0-1 | 0 flat/absent, 1 deep and well oriented |
| `nasolabial_fold_right_0_1` | 0-1 | 0 flat/absent, 1 deep and well oriented |

**Informs:** `sb.vol_smile`, `sb.synk_smile`, `syd.buccal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "gentle_smile", "status": "ok", "affected_side": "left",
  "observations": ["Left commissure lifts about half as far as right.", "Left nasolabial fold is shallower at peak."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.3, "synkinesis_0_3": 0,
                      "corner_excursion_left_0_1": 0.5, "corner_excursion_right_0_1": 0.9},
  "confidence": "high",
  "evidence_frames": [{"time_sec": 14.9, "path": "frames/c005/peak.jpg", "phase": "peak"}]
}
```
