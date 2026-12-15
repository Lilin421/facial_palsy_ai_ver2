# Audio semantic mapping: LLM + alias prompt

**Date**: 2026-12-15  
**Question addressed**: why was audio handling so poor, and how do we use the
LLM's semantic understanding of the doctor's commands?

---

## 1. Root cause: audio was not being read by an LLM

Before this change:

```text
faster-whisper tiny.en
 -> raw ASR segments
 -> deterministic split + keyword/fuzzy mapping (audio.py)
 -> audio_commands.json with action hints
 -> clipping prompt appended "start-end action | text" as a weak hint
```

The LLM saw only the **rule-mapped action hint**, not the raw sentence. Long ASR
segments were split heuristically and mapped independently, losing context. In
the mock run this produced:

| raw ASR text | deterministic mapping |
|---|---|
| `and then can you give me a smile please` | split to `you give me` -> gentle_smile, text lost |
| `a bigger one please, can you describe your nose` | `can you describe` -> big_smile |
| `and then pop on your cheeks, and then give you a end to your neck` | `a end to` -> platysma; second puff mislabeled |
| `your eyes please, yes` | gentle_eye_closure (actually lip_pucker) |

The ASR itself (`tiny.en`) is also noisy. But the main "LLM semantics" failure was
that no LLM was doing the semantic mapping; it was regex/fuzzy rules.

The video call does **not** send raw audio: usage reports `video_tokens` and
`text_tokens` only, no audio tokens. So "LLM hears audio" currently means "LLM
reads ASR text". Direct audio input would need an audio-capable model/endpoint.

---

## 2. What changed

### New prompt: `agent/prompts/qwen4_audio_map_v1.txt`

- Reads **raw ASR segments** (start/end/text), including merged/truncated text.
- Contains an alias table with examples:
  - `nose_wrinkle`: wrinkle nose, scrunch nose, **screw up nose**, rabbit nose,
    `describe your nose` (ASR variant);
  - `raise_upper_lip`: raise/lift upper or top lip, show upper/top teeth,
    **show top lip**, `show me your` in upper-lip context;
  - `depress_lower_lip`: show bottom/lower teeth, pull lower lip down;
  - `lip_pucker`: purse/pucker lips, blow kiss, `your eyes please` (ASR variant);
  - and the remaining canonical actions.
- Splits multi-command ASR segments semantically.
- Has a **sequence / duplicate guard**: the standard exam order is known; if a
  phrase appears to repeat an action while a canonical action between them is
  missing, it is treated as ambiguous/low confidence, not a duplicate. Example:
  after `show me your` (upper lip), a garbled `pop on your cheeks` may be
  `show your bottom teeth`; prefer low confidence over a duplicate puff.
- Outputs `audio_commands.llm.json` (canonical action, approximate command
  window, raw text, confidence, evidence) + audit metadata.

### New code

- `src/fp/agent/audio_llm.py` — text-only LLM mapping, validation, audit files.
- `scripts/qwen4_audio_map.py` — CLI wrapper.
- `run_workflow.py` now defaults to `--audio-mapper llm`; deterministic
  `audio_commands.json` remains as fallback and audit.
- Clipping prompt default: `qwen4_clipping_v2_2_aliases.txt`, which adds the
  same alias table and an explicit "raw text / visual wins / do not duplicate"
  rule.
- Deterministic alias table in `audio.py` gained `show top lip`, `show top
  teeth`, `screw up nose`, `wrinkle nose`, etc., for fallback.

---

## 3. Mock result: 2 fps, generic prompt, LLM audio map

Raw ASR: 5 segments / 10 deterministic commands. LLM audio map produced **12
commands covering all 12 expression actions** (no missing expression):

```text
raise_eyebrows        raise your eyebrow
gentle_eye_closure    and then close your eyes
forced_eye_closure    close your eyes as tight as you can
repeated_blinking     blink, blink, blink, blink, blink
gentle_smile          can you give me a smile please
big_smile             a bigger one please
nose_wrinkle          can you describe your nose
puff_cheeks           pop on your cheeks please
raise_upper_lip       can you show me your          (low confidence)
depress_lower_lip     and then pop on your cheeks   (low confidence, sequence guard)
platysma              give you a end to your neck
lip_pucker            your eyes please              (misheard "purse your lips")
```

Clipping with **generic** alias prompt + this audio map at 2 fps:

- **13/13 clips, 13/13 action labels correct, 0 missing, 0 extra**;
- start error mean **0.28 s**, max 2.5 s (`gentle_smile` starts early);
- end error mean **0.27 s**, max 0.8 s;
- final: **HB I / Sunnybrook 100 / Sydney 15 + synk 0/3**;
- critic: `gentle_smile` downgrade, `platysma` downgrade, `lip_pucker` agree;
- without LLM audio map, generic 2 fps missed `raise_upper_lip`, duplicated
  `gentle_eye_closure`, and mislabeled the 34.5–39.8 s and 44–47.5 s clips.

So the LLM semantic layer matters: rule-mapped audio gave 9/12 actions; the
LLM map recovered all 12, including `raise_upper_lip` from truncated
`show me your`, `lip_pucker` from `your eyes please`, and `depress_lower_lip`
from the sequence/context guard.

---

## 4. Token cost

| Step | Prompt | Completion |
|---|---:|---:|
| LLM audio map (5 raw segments -> 12 commands) | 1,967 | 1,301 |
| Clipping (2 fps, 13 clips, alias prompt) | 30,866 | 1,170 |
| First analysis pass (20 calls, retries) | 292,977 | 10,060 |
| Critic (3 flagged) | 41,062 | 1,618 |
| **Full generic run total** | **366,872** | **14,149** |

The audio map is cheap (~2k prompt). The full generic run is **more expensive
than the calibrated 2 fps run (244,309)** because the analysis stage made 20
calls instead of 15 (validation/low-confidence retries), and the early
`gentle_smile` boundary includes more lead-in. For the calibrated prompt the
exact boundaries avoid that cost; for a new video the generic alias+LLM audio
path now finds all labels, with human review and token headroom as the trade-off.

---

## 5. Remaining limits

1. **ASR is still tiny.en.** LLM can repair some paraphrases, but
   `show top lip`, `show bottom teeth` and `purse your lips` were misheard or
   dropped. A larger ASR (small/medium) or an audio-capable model would be the
   next accuracy gain.
2. **Audio is a weak prior.** Direct audio is not sent to Qwen4 in this path;
   only the raw ASR text is. The video clipper still decides labels/boundaries.
3. **`gentle_smile` can start too early** when the command says "give me a
   smile" and the patient's first visible commissure lift is ~2 s later.
4. **Retries cost tokens**: generic runs may retry low-confidence/validation
   failures. Keep calibrated prompts for known protocols and human review.
5. **Local token usage**: the audio map's raw response/prompt/usage is stored in
   `audio_map/run_metadata.json`; no audio or key is written.
