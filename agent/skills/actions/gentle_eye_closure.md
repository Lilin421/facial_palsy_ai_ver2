# Action: Gentle Eye Closure (`gentle_eye_closure`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** orbicularis oculi (palpebral part), eyelids (zygomatic branch).
**Attempt:** light lid closure without effort signs, held >=1 s, then opened.

## What to observe
- Rest: palpebral fissure width L/R, scleral show, lid position, glasses glare.
- Onset: speed and symmetry of lid lowering, lag on the affected side.
- Peak: complete lid contact L/R, residual scleral show, Bell's phenomenon.
- Hold/release: sustained closure, reopening symmetry, rebound.
- Synkinesis (movement + 0-3 s): mouth-corner pull, chin dimpling, neck bands.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare completeness and speed against the patient's own rest
  fissure; a narrow resting fissure can mimic "more closed".
- **Caveat:** incomplete closure or lid flicker is an attempt with reduced
  completeness, not "not performed". If force signs appear, use the
  `forced_eye_closure` skill (or both) and say which clip informed the score.

## Common confusions
- Forced closure: brow furrow, cheek lift, eyelash inversion or squint.
- Repeated blinking: rapid cycles, not a sustained closure.
- Looking down or Bell's phenomenon: eye roll without lid closure.
- Glasses glare/shadow can hide residual scleral show.

## Decision rules
1. Judge complete lid contact and absent effort signs, not apparent effort.
2. Scleral show at peak is the main completeness signal.
3. If forced and gentle clips both exist, report which one informs
   `sb.vol_eye_closure`; never average them.
4. Attempted-but-no-movement -> `movement_0_5 = 1`, described explicitly.
5. Oculo-oral synkinesis is common; score 0-3 separately with timing.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | closure quality (5 = complete, effortless) |
| `asymmetry_0_1` | 0-1 | L/R completeness asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `closure_completeness_left_0_1` | 0-1 | 0 none, 1 complete |
| `closure_completeness_right_0_1` | 0-1 | 0 none, 1 complete |
| `scleral_show_left_0_1` | 0-1 | 0 none, 1 maximal visible sclera |
| `scleral_show_right_0_1` | 0-1 | 0 none, 1 maximal visible sclera |

**Informs:** `sb.vol_eye_closure`, `sb.synk_eye_closure`, `syd.zygomatic`, HB.

## Output example (synthetic, illustrative only)
```json
{
  "action": "gentle_eye_closure", "status": "ok", "affected_side": "left",
  "observations": ["Right eye closes completely.", "Left eye has a narrow residual fissure."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 0,
                      "closure_completeness_left_0_1": 0.8, "closure_completeness_right_0_1": 1.0},
  "confidence": "high",
  "evidence_frames": [{"time_sec": 8.6, "path": "frames/c002/peak.jpg", "phase": "peak"}]
}
```
