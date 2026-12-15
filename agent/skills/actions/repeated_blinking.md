# Action: Repeated Blinking (`repeated_blinking`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral effort is not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** orbicularis oculi and levator palpebrae, eyelids (zygomatic branch).
**Attempt:** >=3 complete open-close cycles within 5 s; a single blink is not
this action.

**Sampling caveat:** measure at native frame rate (>=15 fps). A 2 fps VLM sample
cannot see 100-400 ms blinks; use the MediaPipe EAR series. If native-rate
landmarks are unavailable, mark `low_confidence`, do not guess.

## What to observe
- Rest: fissure width, spontaneous blink rate.
- Cycles: number of complete cycles / 5 s, per-cycle completeness and amplitude,
  L/R symmetry, inter-blink interval.
- Speed: closing/opening velocity, lag on the affected side.
- After: residual narrowing, tearing, associated mouth movement.
- Synkinesis (movement + 0-3 s): oculo-oral movement (mouth corner, chin,
  platysma) - a classic synkinetic sign.

## Left/right comparison and severity-adapted caveat
- **L/R:** compare per-blink completeness and speed; the affected lid may close
  incompletely (lagophthalmos) or blink less often.
- **Caveat:** partial or absent blinks despite clear effort are still an
  attempt; score low and describe. Do not count camera motion, squints or lid
  twitches as blinks.

## Common confusions
- Single blink, squint/photophobia, or camera shake/twitch on a still face.
- Bell's phenomenon during attempted closure; speech-related blinking.

## Decision rules
1. Count only complete open-close cycles in the 5 s window.
2. Score mean completeness and rhythm; report the count as `blink_count`.
3. Fewer than 3 cycles -> `movement_0_5 = 1-2`; note "not a repeated-blink attempt" (reviewer may relabel).
4. Oculo-oral synkinesis matters even when completeness is normal: score 0-3.
5. Cite native-fps frame times as evidence, not only VLM keyframes.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | blink completeness/rhythm quality |
| `asymmetry_0_1` | 0-1 | L/R completeness/timing asymmetry |
| `synkinesis_0_3` | 0-3 | oculo-oral/neck associated movement |
| `blink_count` | integer 0-10 | complete cycles in the window |
| `blink_completeness_mean_0_1` | 0-1 | mean closure completeness |

**Informs:** `syd.zygomatic`, `syd.synkinesis`, HB support. No dedicated
Sunnybrook voluntary item; do not substitute its value for `sb.vol_eye_closure`.

## Output example (synthetic, illustrative only)
```json
{
  "action": "repeated_blinking", "status": "ok", "affected_side": "left",
  "observations": ["Four blink cycles in 5 s; left closure is incomplete each cycle.", "Mild left mouth-corner movement during the third blink."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 1,
                      "blink_count": 4, "blink_completeness_mean_0_1": 0.85},
  "confidence": "moderate",
  "evidence_frames": [{"time_sec": 11.8, "path": "frames/c004/native_fps_peak.jpg", "phase": "peak"}]
}
```
