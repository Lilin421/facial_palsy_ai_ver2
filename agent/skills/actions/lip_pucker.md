# Action: Lip Pucker (`lip_pucker`)

> **Global rules (2026-12-14):** Synkinesis counts only if **unilateral, involuntary and ipsilateral to the affected side**; bilateral eye narrowing during a blow-kiss/pucker is effort, not synkinesis (score 0). Movement: only 5 is normal; 4 is mild but definite abnormality; 3 only for clear reproducible asymmetry. See `../expression_analysis/SKILL.md` Â§3.1-3.2 and `../cross_expression_consistency/SKILL.md`.

**Target:** orbicularis oris, mentalis, buccinator; mouth (buccal branch).
**Attempt:** both lips protrude forward and purse into a rounded shape, held
>=1 s. Talking, a brief whistle or a smile is not this action.

## What to observe
- Rest: lip position, mouth width, lip seal, philtrum, perioral tone.
- Onset: forward protrusion, rounding, mentalis recruitment.
- Peak: protrusion distance, mouth rounding, lip seal, perioral puckering,
  asymmetry (one side protrudes less / mouth pulls to one side).
- Hold/release: sustained pucker, return to rest.
- Synkinesis (movement + 0-3 s): eye narrowing (oro-ocular), forehead, chin/neck.

## Left/right comparison and severity-adapted caveat
- **L/R:** unilateral weakness often pulls the pucker toward the healthy side or
  the affected side fails to protrude; compare with rest and the other side.
- **Caveat:** barely protruding lips despite clear effort is still an attempt -
  score the partial movement. Do not require a full kiss shape. Do not count a
  speech-related mouth shape as the commanded pucker.

## Common confusions
- **Blow-kiss sequence (often 3 kisses): this is `lip_pucker`; keep the whole
  repeated sequence as one attempt unless the reviewer splits it.**
- Puff cheeks: cheeks inflate, lips seal but do not protrude forward; a
  blow-kiss must never be labelled `puff_cheeks`.
- Speaking/mouthing a word: rapid changes, not a held pucker.
- Smile: corners move laterally/upward, lips do not purse forward.
- Whistle: similar shape, may involve jaw/breath; note the actual command.
- Eye narrowing during pucker (oro-ocular) is synkinesis.

## Decision rules
1. Require forward lip protrusion/rounding held for the commanded duration.
2. Score protrusion amount, rounding and symmetry.
3. If a puff-cheeks clip exists, analyse separately; do not merge them.
4. This maps to `sb.vol_lip_pucker` and `syd.buccal`.
5. Score oro-ocular synkinesis 0-3 with timing; it is a classic sign.

## Regional scores
| Key | Range | Meaning |
|---|---|---|
| `movement_0_5` | 1-5 | pucker movement quality |
| `asymmetry_0_1` | 0-1 | L/R protrusion asymmetry |
| `synkinesis_0_3` | 0-3 | associated non-target movement |
| `lip_protrusion_0_1` | 0-1 | 0 none, 1 full forward protrusion |
| `mouth_rounding_0_1` | 0-1 | 0 wide/flat, 1 fully rounded |
| `lip_seal_0_1` | 0-1 | 0 open, 1 complete lip seal |

**Informs:** `sb.vol_lip_pucker`, `sb.synk_lip_pucker`, `syd.buccal`, HB support.

## Output example (synthetic, illustrative only)
```json
{
  "action": "lip_pucker", "status": "ok", "affected_side": "left",
  "observations": ["Lips protrude and round fully during Lip Pucker.", "Pucker is slightly pulled toward the right."],
  "regional_scores": {"movement_0_5": 4, "asymmetry_0_1": 0.2, "synkinesis_0_3": 0,
                      "lip_protrusion_0_1": 0.8, "mouth_rounding_0_1": 0.9, "lip_seal_0_1": 1.0},
  "confidence": "high",
  "evidence_frames": [{"time_sec": 32.0, "path": "frames/c012/peak.jpg", "phase": "peak"}]
}
```
