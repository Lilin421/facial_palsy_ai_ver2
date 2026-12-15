# Reference: Action Definitions (13 states)

Operational definitions for the 13 canonical examination states: `rest` + 12
expressions. Canonical labels are frozen in `src/fp/core/labels.py`. These
definitions are for standardised, doctor-commanded frontal examination videos;
they are **not** diagnostic criteria and must not be applied as a "normal-face"
template to a patient with facial palsy.

Hold time is a minimum guidance for labelling an attempt, not a scoring rule.

| # | Canonical label | Operational definition | Minimum hold |
|---|---|---|---|
| 0 | `rest` | No intentional facial expression; lips closed, gaze natural, face relaxed and stable. Speaking, preparation and transition frames are not rest. | 1 s stable |
| 1 | `raise_eyebrows` | Active bilateral brow elevation with forehead wrinkles. Not a momentary surprised flash. | 1 s |
| 2 | `gentle_eye_closure` | Light eyelid closure without effort signs (no brow furrow, cheek lift or eyelash inversion). | 1 s |
| 3 | `forced_eye_closure` | Maximal-effort eyelid closure with force signs (brow furrow, cheek lift, eyelash inversion, strong squint). | 1 s |
| 4 | `repeated_blinking` | >=3 complete open-close cycles within 5 s. A single blink is not this state. | 3 cycles / 5 s |
| 5 | `gentle_smile` | Oral-commissure elevation and mild nasolabial fold deepening, lips closed or slightly parted, no clear tooth display. | 1 s |
| 6 | `big_smile` | Broad smile with obvious commissure elevation, cheek elevation and visible teeth. Dentures/missing teeth do not disqualify the attempt. | 1 s |
| 7 | `puff_cheeks` | Lips sealed, both cheeks inflated with air and held. Not blowing, exhaling or puckering. | 1 s |
| 8 | `nose_wrinkle` | Active wrinkling of nasal dorsum/alae, movement centred on the nose. | 1 s |
| 9 | `raise_upper_lip` | Active upper-lip elevation with upper-tooth exposure and fold deepening; little nasal involvement. | 1 s |
| 10 | `depress_lower_lip` | Active lower-lip depression with lower-tooth exposure and possible chin dimpling; not jaw opening. | 1 s |
| 11 | `platysma` | Visible platysma contraction: neck bands, skin tension, jaw depression. Not swallowing or head turning. | 1 s |
| 12 | `lip_pucker` | Lips protrude forward and purse into a rounded shape. Not speaking or smiling. | 1 s |

## Anatomical mapping

| State | Main muscles | Nerve branch (approx.) | Sydney branch |
|---|---|---|---|
| `rest` | resting tone of all groups | all | all |
| `raise_eyebrows` | frontalis | temporal | temporal |
| `gentle_eye_closure` | orbicularis oculi (palpebral) | zygomatic | zygomatic |
| `forced_eye_closure` | orbicularis oculi (orbital) + corrugator/procerus/cheek | zygomatic | zygomatic |
| `repeated_blinking` | orbicularis oculi, levator palpebrae | zygomatic (CN III for levator) | zygomatic |
| `gentle_smile` | zygomaticus major/minor, levator labii superioris | zygomatic, buccal | buccal |
| `big_smile` | zygomaticus major, risorius, levator labii superioris, buccinator | zygomatic, buccal | buccal |
| `puff_cheeks` | buccinator, orbicularis oris | buccal | buccal |
| `nose_wrinkle` | levator labii superioris alaeque nasi, procerus, nasalis | buccal | buccal |
| `raise_upper_lip` | levator labii superioris, zygomaticus minor | buccal | buccal |
| `depress_lower_lip` | depressor labii inferioris, depressor anguli oris, mentalis | marginal mandibular | marginal mandibular |
| `platysma` | platysma | cervical | cervical |
| `lip_pucker` | orbicularis oris, mentalis, buccinator | buccal | buccal |

Branch attribution is approximate anatomy for orientation. Do not use it to
diagnose a lesion site.

## General principles (facial palsy)

1. **Attempt first, quality second.** A patient who tries counts as an attempt
   even when movement is absent, weak, deformed or one-sided. Severe cases
   (HB IV-VI) are in scope and must never be excluded for "looking still".
2. **No normal-face template.** Judge movement relative to the patient's own
   rest baseline and contralateral side, not against a standard smile.
3. **Use audio + video context.** The doctor's command helps disambiguate, but
   the visual movement decides the label. Audio is a weak prior.
4. **Distinguish four failure modes:**
   - `attempted but no movement` -- clear effort, no displacement;
   - `attempted, reduced` -- movement present but smaller/asymmetric;
   - `not performed` -- no attempt in the commanded window;
   - `not captured` -- movement may have occurred but the region/frame is
     occluded, cropped or unusable.
   These have different meanings and must never be collapsed into "normal" or
   "missing" by default.
5. **Surgery, botulinum toxin and synkinesis change appearance.** Do not apply
   symmetry rules as if the face were untreated; look at baseline and change.

## Pathological deformation caveats

- Post-palsy movement can be **asymmetric, co-contracted, smaller and delayed**;
  a deformed movement is still a valid attempt.
- **Synkinesis** is **unilateral, involuntary, ipsilateral-to-affected-side**
  co-movement in a non-target muscle, time-locked to the target action. It can
  make a target action look larger, or make a non-target region move during
  another action. Score it separately; never count it as target movement.
  **Bilateral/symmetric effort** (both eyes narrowing during smile/nose wrinkle,
  both mouth corners moving during forced closure) is **not** synkinesis.
  Contralateral movement is not synkinesis either. If the affected side is
  unknown/mixed, do not score synkinesis unless the unilateral movement is
  unmistakable.
- **Mass movement / contracture** can pull the mouth or eye during any action;
  describe the direction and timing rather than re-labelling the action.
- **Surgical changes** (nerve transfer, muscle transfer, brow lift, gold weight,
  tarsorrhaphy) alter resting position and movement patterns. Note documented
  surgery; never infer it from the image alone.
- **Botulinum toxin** can weaken overactive muscles or synkinesis; the current
  examination reflects the treated state. Note documented injections.
- **Dentures, missing teeth, facial hair, glasses, makeup** affect visibility of
  teeth, wrinkles, and sclera. Record as uncertainty, not as a finding.
- **Camera mirroring** flips left/right. For this project, report **image-side**
  (image-left / image-right) unless a mirror marker/document proves otherwise;
  do not silently convert. Record "laterality is image-side; camera mirroring
  not verified"; if the side is uncertain or conflicts across clips, use
  `affected_side="unknown"`/mixed and note it.

## Action boundary and synkinesis window

- **Attempt boundary:** from movement onset to the return to rest, with ~1 s of
  context before onset and after offset. Do not include the doctor's command or
  the patient's preparation in the scored movement.
- **Synkinesis window:** the target movement plus **0-3 s after it ends**. Record
  the non-target region, direction, delay, magnitude and **whether it is
  unilateral on the affected side**. Bilateral symmetric movement is effort, not
  synkinesis.
- **Rest baseline:** choose a stable, low-motion interval (>=1 s) that is not
  speech or preparation. Prefer start/middle/end rest windows.

## Priority and confusion table

| Confusable pair | Distinguishing feature | Tie-break |
|---|---|---|
| `gentle_eye_closure` vs `forced_eye_closure` | force signs: brow furrow, cheek lift, eyelash inversion, squint | if force signs present -> forced; if all cues present -> forced, note ambiguity |
| `gentle_smile` vs `big_smile` | tooth display, commissure excursion, cheek elevation | teeth visible + broad lift -> big; closed lips + moderate lift -> gentle |
| `nose_wrinkle` vs `raise_upper_lip` | movement centre: nose dorsum/ala vs upper lip | nasal dominance -> nose wrinkle; upper-lip dominance -> raise upper lip |
| `puff_cheeks` vs `lip_pucker` | cheek inflation + lip seal vs forward lip protrusion | inflated cheeks -> puff; protruding lips with no inflation -> pucker |
| `raise_upper_lip` vs `big_smile` | smile has lateral commissure excursion; lip raise is vertical | lateral pull -> smile; vertical lift only -> raise upper lip |
| `depress_lower_lip` vs mouth opening | active lip depression vs passive jaw drop | jaw opens + tongue visible -> mouth opening, not the action |
| `platysma` vs swallowing/head turn | sustained neck bands vs transient laryngeal/neck movement | no sustained bands -> not platysma |
| `repeated_blinking` vs single blink/squint | >=3 complete cycles / 5 s, rhythmic | fewer cycles -> not repeated blinking |
| `rest` vs preparation/speech | stable neutral face >=1 s | movement/speech present -> not rest |
| Any action vs synkinesis | target vs non-target region, timing after movement, **unilateral ipsilateral** | unilateral non-target movement -> synkinesis; bilateral effort -> not synkinesis |

## Missing vs normal (decision table)

| Observation | State output | Not output |
|---|---|---|
| clear attempt, normal amplitude | action present, high movement score | -- |
| clear attempt, reduced amplitude | action present, low movement score | "missing" |
| clear attempt, no displacement | action present, `movement_0_5 = 1` | "not performed" |
| no attempt in commanded window | `not performed` note, action missing | normal score |
| region hidden / clip unusable | `not captured`, status failed | normal score |
| movement only through synkinesis | target action missing/low + synkinesis scored | inflated target score |
