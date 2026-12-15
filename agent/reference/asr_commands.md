# Reference: ASR Command Lexicon and Fuzzy Mapping

The doctor's spoken instructions are a **weak prior**: they help locate and
disambiguate attempts, but they never decide a label alone. Visual movement
wins on conflict `(docs/03_requirements_v0.3.md` FR-03/FR-04).

## 0. Semantic LLM mapping (default since 2026-12-15)

The deterministic lexicon/fuzzy mapping in `audio.py` is now the **fallback**.
The default path runs the text LLM over **raw ASR segments** with
`agent/prompts/qwen4_audio_map_v1.txt`, an alias table, and a
sequence/duplicate guard (see `docs/19_audio_semantic_mapping.md`). Examples of
aliases that must be understood semantically:

- `wrinkle your nose`, `scrunch your nose`, `screw up your nose`,
  `describe your nose` (ASR) -> `nose_wrinkle`;
- `raise/lift your upper lip`, `show your top lip/teeth`,
  `show your upper teeth` -> `raise_upper_lip`;
- `show your bottom teeth`, `pull your lower lip down` -> `depress_lower_lip`;
- `purse your lips`, `blow a kiss`, ASR `your eyes please` -> `lip_pucker`.

The LLM has no raw audio in the current video call (`usage` reports only
`video_tokens` and `text_tokens`); it reads ASR text. Direct audio would need an
audio-capable model/endpoint. Visual movement remains authoritative.

Every command becomes an `AudioCommand`:

```json
{
  "start_sec": 12.4,
  "end_sec": 14.9,
  "text": "give me a gentle smile please",
  "action": "gentle_smile",
  "confidence": 0.9,
  "source": "asr",
  "notes": ""
}
```

## 1. Normalisation before mapping

1. Lowercase; replace `-`, `_`, `/` with spaces; strip punctuation.
2. Collapse whitespace; drop filler phrases that do not change meaning:
   `please`, `now`, `okay`, `ok`, `go ahead`, `can you`, `could you`, `i want
   you to`, `let's`, `let me see`, `one more time`, `again`, `thank you`.
3. Convert number words to digits (`three` -> 3) for blink counts.
4. Keep the raw normalised text in `notes` when a mapping is uncertain.

## 2. Command lexicon (canonical + aliases)

| Canonical action | Canonical phrases | Common aliases |
|---|---|---|
| `rest` | "relax your face", "at rest", "let your face relax", "don't move", "neutral face" | "stop", "hold still", "rest" |
| `raise_eyebrows` | "raise your eyebrows", "lift your eyebrows", "raise your brows" | "look surprised", "wrinkle your forehead", "eyebrows up", "raise both eyebrows" |
| `gentle_eye_closure` | "close your eyes gently", "gently close your eyes" | "close your eyes softly", "softly close your eyes", "gentle eye closure", "close your eyes and relax" |
| `forced_eye_closure` | "close your eyes tightly", "squeeze your eyes shut", "force your eyes closed" | "close them as hard as you can", "squeeze your eyes", "tightly close your eyes", "close your eyes with force", "maximal eye closure" |
| `repeated_blinking` | "blink repeatedly", "keep blinking", "blink a few times" | "blink several times", "blink 3 times", "blink your eyes repeatedly", "open and close your eyes several times" |
| `gentle_smile` | "smile gently", "give me a gentle smile" | "small smile", "slight smile", "smile softly", "just a little smile" |
| `big_smile` | "big smile", "smile broadly", "show me your teeth" | "smile as wide as you can", "big broad smile", "grin", "give me a big smile" |
| `puff_cheeks` | "puff your cheeks", "blow out your cheeks" | "fill your cheeks with air", "hold your breath and puff your cheeks", "blow your cheeks", "cheeks full of air" |
| `nose_wrinkle` | "wrinkle your nose", "scrunch your nose", "screw up your nose" | "wrinkle your nose like a rabbit", "wriggle your nose", "sniff and wrinkle your nose" |
| `raise_upper_lip` | "raise your upper lip", "lift your upper lip", "show your upper teeth" | "lift your top lip", "curl your upper lip", "snarl", "show me your upper teeth" |
| `depress_lower_lip` | "depress your lower lip", "pull your lower lip down", "show your lower teeth" | "lower your bottom lip", "push your lower lip down", "show me your bottom teeth" |
| `platysma` | "tighten your neck", "tense your neck", "platysma" | "show me your neck muscles", "angry neck", "make your neck muscles pop", "flex your neck" |
| `lip_pucker` | "pucker your lips", "purse your lips", "blow a kiss" | "kiss the camera", "make a kiss face", "round your lips", "push your lips forward" |

## 3. ASR mishearings (realistic, not exhaustive)

ASR models confuse acoustically similar words, especially with accents and
non-native English. The mapper must accept these when the rest of the phrase
supports the action.

| Heard text | Map to | Why |
|---|---|---|
| "rays your eyebrows", "raise your eye brows", "rise your eyebrows" | `raise_eyebrows` | "raise" / "rays" |
| "close your eyes gently", "gently close your ice" | `gentle_eye_closure` | "eyes"/"ice" |
| "close your eyes tightly", "squeeze your eyes short" | `forced_eye_closure` | "shut"/"short" |
| "blink repeat", "blink three times", "blink tree times" | `repeated_blinking` | "repeated" / number words |
| "small smile", "slight smile", "smile jelly" | `gentle_smile` | "gently" degraded |
| "bag smile", "pig smile", "smile big" | `big_smile` | vowel confusion |
| "show me your t's", "show me your tease", "show your teech" | `big_smile` | "teeth" |
| **"scrub your legs"** | `puff_cheeks` | command "puff your cheeks" badly misheard; phonetic collapse |
| "punch your cheeks", "pop your cheeks", "puff your chicks" | `puff_cheeks` | "puff" confusion |
| "blow your cheeks out", "fill your cheeks with air" | `puff_cheeks` | paraphrase |
| "scrub your nose", "screw your nose", "scrunch your noes" | `nose_wrinkle` | "screw/scrunch" |
| **"show your octave teeth"** | `raise_upper_lip` | "upper teeth" -> "octave teeth"; upper-lip command |
| "raise your upper leap", "lift your top leap", "snarl" | `raise_upper_lip` | "lip" / snarl |
| "louver your bottom lip", "the press your lower lip" | `depress_lower_lip` | "lower"/"depress" |
| "show me your bottom teech", "show your lower teeth" | `depress_lower_lip` | lower teeth |
| "angry next", "hungry neck", "tense your next" | `platysma` | "neck" |
| "plasma", "platisma", "platysma" | `platysma` | medical term misrecognised |
| "pucker your hips", "pick up your lips", "pursue your lips" | `lip_pucker` | "pucker/purse" |
| "blow a case", "blow your kiss", "kiss the camera" | `lip_pucker` | "kiss" |
| "relax", "at rest", "hold still" | `rest` | rest command |

The two bold examples are known failure cases from this project's reference
material; they must be covered by tests.

## 4. Ambiguity resolution (hard keyword overrides)

Apply these **before** fuzzy scoring; they encode clinical distinctions:

1. **Eye closure family**
   - contains `gentle`, `softly`, `soft`, `relax`, `lightly` -> `gentle_eye_closure`
   - contains `tight`, `tightly`, `hard`, `squeeze`, `force`, `maximal`,
     `as hard as` -> `forced_eye_closure`
   - if both present: `forced_eye_closure` wins, note the ambiguous text.
2. **Smile family**
   - contains `big`, `broad`, `wide`, `grin`, `teeth`, `tooth` ->
     `big_smile`
   - contains `gentle`, `small`, `slight`, `little`, `soft` -> `gentle_smile`
   - if both: `big_smile` wins, note it.
3. **Snarl family**
   - `nose`, `nasal`, `scrunch`, `screw` -> `nose_wrinkle`
   - `upper lip`, `top lip`, `upper teeth` -> `raise_upper_lip`
   - `lower lip`, `bottom lip`, `lower teeth`, `chin` -> `depress_lower_lip`
4. **Mouth-shape family**
   - `cheek`, `cheeks`, `air`, `puff`, `inflate` -> `puff_cheeks`
   - `pucker`, `purse`, `kiss`, `whistle`, `round` -> `lip_pucker`
5. **Blinks**
   - `blink` + (`repeat`, `several`, `times`, `again`, `keep`) ->
     `repeated_blinking`
   - bare `blink` once -> low confidence; treat as repeated_blinking only if
     the visual window shows >=3 cycles.
6. **Negative cues**: if text contains `don't`, `stop`, `relax`, `wait`, or is a
   doctor's feedback ("good", "perfect", "again"), do not map it to an action
   unless the rest of the phrase clearly commands one.

## 5. Fuzzy mapping algorithm

Deterministic, no ML dependency:

```python
from difflib import SequenceMatcher

FILLERS = ["please", "now", "okay", "ok", "go ahead", "can you", "could you",
           "i want you to", "let's", "let me see", "one more time", "again",
           "thank you"]

def normalize(text: str) -> str:
    text = text.lower().replace("-", " ").replace("_", " ").replace("/", " ")
    for filler in FILLERS:
        text = text.replace(filler, " ")
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(text.split())
```

Scoring for each action:

1. `exact`: the normalised text equals or contains a full canonical phrase ->
   `1.0`.
2. `keyword`: hard-override keywords from section 4 fire -> `0.95`.
3. `token`: Jaccard overlap of content tokens with the action's phrase tokens.
4. `sequence`: `SequenceMatcher(None, text, phrase).ratio()` against each
   phrase.
5. Combine: `score = max(0.6 * sequence + 0.4 * token, sequence)` and clamp to
   `[0, 1]`.
6. Thresholds:
   - `>= 0.72` -> accept, `confidence = score`;
   - `0.55-0.72` -> accept with `confidence = 0.5 * score`, note "low-confidence
     ASR mapping";
   - `< 0.55` -> `action = None`, keep raw text, `confidence = 0.0`.
7. If two actions are within 0.05 of each other, apply section 4 overrides; if still
   ambiguous, choose the higher-region action and record both in `notes`
   (`ambiguous: gentle_smile vs big_smile`).

## 6. Timing and window rules

- Map each ASR segment `[start, end]` to a movement search window
  `[start - 1.0 s, end + 2.0 s]`. The patient's movement usually starts shortly
  after the command and may continue after speech ends.
- A visual candidate overlaps a command if any part of the candidate interval
  falls inside that window.
- Merge repeated commands for the same action within 2 s into one command.
- If two commands for the same action are separated by a return to rest, treat
  them as different attempts (the visual stage assigns `attempt_index`).
- Never stretch a command across an unrelated action's clip.

## 7. Fallback rules

1. **No audio track** -> no `AudioCommand`s; visual-only run; note in manifest.
2. **ASR unavailable** (`asr_python` not configured, `faster-whisper` missing,
   worker timeout) -> empty list; visual-only run; note the reason.
3. **ASR worker crash** -> empty list; never crash the prepare stage.
4. **No textual match** -> keep `AudioCommand(action=None, confidence=0.0,
   notes="unmapped: <text>")` for audit; no candidate is created from it.
5. **Audio label vs visual label conflict** -> keep the visual label, lower
   confidence, record both in `notes`.
6. **Audio-only candidate** (movement below visual threshold but a clear
   command) -> low-confidence candidate, `source="audio"`, confidence cap 0.4;
   the human reviewer decides whether a clip is real.
7. **Patient speech / overlapping speakers** -> if speaker diarization is
   available, keep doctor segments only; otherwise accept the risk and lower
   confidence; never treat patient speech as a command.
8. **Language other than English** -> mapping table is English-only for P1;
   unmapped text stays in notes. Do not guess.
9. **No visual evidence at all** -> do not create clips from audio alone unless
   the reviewer explicitly adds them.

## 8. Output contract and tests

`AudioCommand` fields: `start_sec`, `end_sec`, `text`, `action`, `confidence`,
`source` (`asr`/`manual`/`fallback`), `notes`.

Unit tests must cover at least: `raise eyebrows`, `gentle` vs `forced` eye
closure, `repeated blinking`, `gentle` vs `big` smile, `puff cheeks` (including
"scrub your legs"), `nose wrinkle` ("screw up your nose"), `upper lip` (including
"octave teeth"), `lower lip`, `platysma`, `pucker`, `rest`, the no-match
fallback, and the audio/visual conflict note.
