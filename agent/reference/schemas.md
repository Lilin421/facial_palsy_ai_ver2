# Reference: JSON Schemas (stage contracts)

These schemas mirror the dataclasses in `src/fp/agent/models.py` (and
`src/fp/core/models.py` for scale items). JSON written by `to_dict()` /
`fp.core.jsonio.dump_json` must validate against them. Times are seconds on the
video timeline; paths are relative to the video's output directory unless
absolute. All keys are snake_case and all text is English.

The agent must **fail loudly** on invalid JSON instead of coercing values.

---

## 1. AudioCommand

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "AudioCommand",
  "type": "object",
  "additionalProperties": false,
  "required": ["start_sec", "end_sec", "text"],
  "properties": {
    "start_sec": {"type": "number", "minimum": 0},
    "end_sec": {"type": "number", "minimum": 0},
    "text": {"type": "string"},
    "action": {
      "oneOf": [
        {"type": "null"},
        {
          "type": "string",
          "enum": [
            "rest", "raise_eyebrows", "gentle_eye_closure",
            "forced_eye_closure", "repeated_blinking", "gentle_smile",
            "big_smile", "puff_cheeks", "nose_wrinkle", "raise_upper_lip",
            "depress_lower_lip", "platysma", "lip_pucker"
          ]
        }
      ]
    },
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "source": {"type": "string", "enum": ["asr", "manual", "fallback"]},
    "notes": {"type": "string"}
  }
}
```

`action = null` means the text could not be mapped (kept for audit). An ASR
command never creates a clip on its own.

---

## 2. ActionCandidate

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ActionCandidate",
  "type": "object",
  "additionalProperties": false,
  "required": ["candidate_id", "action", "start_sec", "end_sec"],
  "properties": {
    "candidate_id": {"type": "string", "pattern": "^c[0-9]{3,}$"},
    "action": {
      "type": "string",
      "enum": [
        "rest", "raise_eyebrows", "gentle_eye_closure", "forced_eye_closure",
        "repeated_blinking", "gentle_smile", "big_smile", "puff_cheeks",
        "nose_wrinkle", "raise_upper_lip", "depress_lower_lip", "platysma",
        "lip_pucker"
      ]
    },
    "start_sec": {"type": "number", "minimum": 0},
    "end_sec": {"type": "number", "minimum": 0},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "audio_confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "visual_confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "source": {"type": "string", "enum": ["audio", "visual", "fusion", "manual"]},
    "asr_text": {"type": "string"},
    "feature_summary": {
      "type": "object",
      "additionalProperties": {"type": "number"}
    },
    "attempt_index": {"type": "integer", "minimum": 0},
    "review_status": {
      "type": "string",
      "enum": ["pending", "approved", "rejected", "edited"]
    },
    "clip_path": {"oneOf": [{"type": "null"}, {"type": "string"}]},
    "keyframes": {"type": "array", "items": {"type": "string"}},
    "notes": {"type": "string"},
    "provenance": {
      "type": "object",
      "properties": {
        "audio": {"type": "boolean"},
        "mediapipe": {"type": "boolean"},
        "qwen": {"type": "boolean"},
        "details": {"type": "object"}
      },
      "additionalProperties": true
    }
  }
}
```

`provenance` records which stage found/refined the clip: audio coarse range,
MediaPipe visual candidate, and/or Qwen4 video pass.

Post-prepare invariants (enforced by code, not expressible in the schema):
`start_sec < end_sec`; `clip_path` and keyframes non-empty unless a note
explains export failure; candidates do not overlap.

---

## 3. ReviewManifest

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ReviewManifest",
  "type": "object",
  "additionalProperties": false,
  "required": ["video", "duration_sec", "candidates", "status"],
  "properties": {
    "video": {"type": "string"},
    "duration_sec": {"type": "number", "minimum": 0},
    "candidates": {"type": "array", "items": {"$ref": "#/$defs/ActionCandidate"}},
    "status": {"type": "string", "enum": ["pending_review", "approved"]},
    "reviewer": {"oneOf": [{"type": "null"}, {"type": "string"}]},
    "reviewed_at": {"oneOf": [{"type": "null"}, {"type": "string"}]},
    "created_at": {"type": "string"},
    "notes": {"type": "array", "items": {"type": "string"}}
  },
  "$defs": {
    "ActionCandidate": {"$comment": "see schema 2 above"}
  }
}
```

`status="approved"` requires a non-empty `reviewer` and at least one candidate
whose `review_status != "rejected"`. `review.json` is an append-only audit log
of `{timestamp, reviewer, candidate_id, decision, reason}` entries.

---

## 4. ExpressionAnalysis

One object per approved candidate, written to
`analyses/<action>_<attempt>.json`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ExpressionAnalysis",
  "type": "object",
  "additionalProperties": false,
  "required": ["action", "clip_path", "status", "confidence"],
  "properties": {
    "action": {
      "type": "string",
      "enum": [
        "rest", "raise_eyebrows", "gentle_eye_closure", "forced_eye_closure",
        "repeated_blinking", "gentle_smile", "big_smile", "puff_cheeks",
        "nose_wrinkle", "raise_upper_lip", "depress_lower_lip", "platysma",
        "lip_pucker"
      ]
    },
    "clip_path": {"type": "string"},
    "status": {"type": "string", "enum": ["ok", "low_confidence", "failed"]},
    "affected_side": {
      "type": "string",
      "enum": ["left", "right", "bilateral", "none", "unknown"]
    },
    "observations": {"type": "array", "items": {"type": "string"}},
    "regional_scores": {
      "type": "object",
      "additionalProperties": {"type": "number"},
      "patternProperties": {"^[a-z][a-z0-9_]*$": {"type": "number"}}
    },
    "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
    "evidence_frames": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["time_sec", "path", "phase"],
        "properties": {
          "time_sec": {"type": "number", "minimum": 0},
          "path": {"type": "string"},
          "phase": {
            "type": "string",
            "enum": ["rest", "onset", "peak", "offset", "synkinesis"]
          }
        }
      }
    },
    "uncertainties": {"type": "array", "items": {"type": "string"}},
    "model": {"type": "string"},
    "prompt_version": {"type": "string"},
    "raw": {"oneOf": [{"type": "null"}, {"type": "object"}]}
  }
}
```

Value contract for `regional_scores` (validated by the agent, not by generic
JSON Schema):

| Status | Required keys |
|---|---|
| expression action, `status="ok"` | `movement_0_5` (int 1-5), `asymmetry_0_1` (0-1), `synkinesis_0_3` (int 0-3) |
| `rest` | `rest_eye_0_2`, `rest_cheek_0_2`, `rest_mouth_0_2` (ints 0-2), `asymmetry_0_1` |
| `status="failed"` | `regional_scores` must be `{}` |
| `status="low_confidence"` | same keys as `ok`, but items are provisional |

Action-specific extra keys (e.g. `corner_excursion_left_0_1`,
`closure_completeness_left_0_1`) are defined only in
`skills/actions/<action>.md`; ranges are 0-1 unless stated. Unknown keys are
ignored by aggregation but should not be invented.

---

## 5. AggregatedReport

`report.json`. The rule engine always emits all three scales (missing values
explicitly marked), never model-computed totals.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "AggregatedReport",
  "type": "object",
  "additionalProperties": false,
  "required": ["video", "scores", "analyses", "consistency", "confidence"],
  "properties": {
    "video": {"type": "string"},
    "scores": {
      "type": "object",
      "required": ["HB", "Sunnybrook", "Sydney"],
      "properties": {
        "HB": {"$ref": "#/$defs/ScaleScore"},
        "Sunnybrook": {"$ref": "#/$defs/ScaleScore"},
        "Sydney": {"$ref": "#/$defs/ScaleScore"}
      },
      "additionalProperties": false
    },
    "analyses": {
      "type": "array",
      "items": {"$comment": "ExpressionAnalysis objects, see schema 4"}
    },
    "consistency": {
      "type": "object",
      "additionalProperties": false,
      "required": ["isolated_abnormality", "needs_review", "issues"],
      "properties": {
        "isolated_abnormality": {"type": "boolean"},
        "needs_review": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "overrides": {"type": "array", "items": {"type": "object"}},
        "data_completeness": {
          "type": "object",
          "properties": {
            "available_actions": {"type": "integer", "minimum": 0, "maximum": 12},
            "required_actions": {"type": "integer", "minimum": 0, "maximum": 12},
            "fraction": {"type": "number", "minimum": 0, "maximum": 1},
            "evaluable_items": {"type": "object"}
          }
        }
      }
    },
    "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
    "notes": {"type": "array", "items": {"type": "string"}},
    "created_at": {"type": "string"}
  },
  "$defs": {
    "ScaleScore": {
      "type": "object",
      "required": ["scale", "total", "items", "confidence"],
      "properties": {
        "scale": {"type": "string", "enum": ["HB", "Sunnybrook", "Sydney"]},
        "total": {"oneOf": [{"type": "null"}, {"type": "number"}]},
        "items": {"type": "array", "items": {"$ref": "#/$defs/ItemScore"}},
        "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
        "notes": {"type": "string"},
        "synkinesis_total": {"oneOf": [{"type": "null"}, {"type": "number"}]}
      }
    },
    "ItemScore": {
      "type": "object",
      "required": ["item_id", "value"],
      "properties": {
        "item_id": {"type": "string"},
        "value": {"oneOf": [{"type": "null"}, {"type": "number"}]},
        "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
        "rationale": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "boolean"}
      }
    }
  }
}
```

Report invariants:

- `HB.total` is `hb.grade` (1-6); `Sunnybrook.total` is `sb.composite` (0-100);
  `Sydney.total` is `syd.movement_total` (0-15) and
  `Sydney.synkinesis_total` is the **separate** 0-3.
- Any missing required item -> affected total `null` and the report is
  `provisional`.
- `consistency.isolated_abnormality=true` caps `confidence` at `moderate`.
- `consistency.needs_review=true` means the report must not be published.
- Every scored item has `evidence_ids` or `missing=true`.

## 6. Cross-reference to dataclasses

| Schema | Dataclass | Module |
|---|---|---|
| AudioCommand | `AudioCommand` | `src/fp/agent/models.py` |
| ActionCandidate | `ActionCandidate` | `src/fp/agent/models.py` |
| ReviewManifest | `ReviewManifest` | `src/fp/agent/models.py` |
| ExpressionAnalysis | `ExpressionAnalysis` | `src/fp/agent/models.py` |
| AggregatedReport | `AggregatedReport` | `src/fp/agent/models.py` |
| `$defs.ScaleScore` | `ScaleScore` | `src/fp/core/models.py` |
| `$defs.ItemScore` | `ItemScore` | `src/fp/core/models.py` |

When a dataclass and a schema disagree, the dataclass wins and the schema must
be updated; never add fields only on one side.
