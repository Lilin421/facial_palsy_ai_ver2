"""Audio branch of the facial-palsy agent.

The doctor narrates the examination ("raise your eyebrows", "give me a gentle
smile", ...).  These spoken commands are a **weak prior**: they help locate and
label attempts, but visual movement always wins on conflict (see
``docs/11_agent_architecture.md`` and ``agent/reference/asr_commands.md``).

This module implements three stages:

1. :func:`extract_audio` -- ffmpeg turns the examination video into a 16 kHz
   mono PCM16 WAV.
2. :func:`transcribe_commands` -- faster-whisper (run in a separate interpreter
   through :mod:`fp.agent.asr_worker`, or in-process when it happens to be
   importable) returns timestamped segments, which are mapped to
   :class:`~fp.agent.models.AudioCommand` objects.  Every optional failure
   (no audio track, no ASR interpreter, timeout, crash, no speech) degrades to
   an empty list plus a diagnostic note -- it never aborts the prepare stage.
3. :func:`map_command_to_action` -- deterministic keyword + fuzzy matcher that
   converts one transcript line into ``(action, confidence, matched_terms)``.
   The mapping is conservative: clinically ambiguous text maps to ``None`` or
   to a low confidence, so fusion keeps visual evidence in charge.

No network access is performed here: model downloads would happen inside the
ASR worker/interpreter and are disabled by default.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence

from fp.core.jsonio import load_json

from .models import AudioCommand

__all__ = [
    "ACCEPT_CONFIDENCE",
    "ALIASES",
    "AUDIO_ACTIONS",
    "CANONICAL_ACTIONS",
    "CANONICAL_PHRASES",
    "DEFAULT_ASR_TIMEOUT",
    "FILLERS",
    "LOW_CONFIDENCE",
    "MERGE_GAP_SEC",
    "AudioExtractionError",
    "extract_audio",
    "merge_commands",
    "map_command_to_action",
    "normalize_command_text",
    "transcribe_commands",
]

logger = logging.getLogger(__name__)

#: The 12 expression states the doctor can command (``rest`` is not commanded
#: as a movement; it is included in :data:`CANONICAL_ACTIONS` for completeness).
AUDIO_ACTIONS: tuple[str, ...] = (
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
)

#: All 13 canonical states, matching :data:`fp.core.labels.LABELS`.
CANONICAL_ACTIONS: tuple[str, ...] = ("rest",) + AUDIO_ACTIONS

#: Fuzzy scores at or above this value are accepted with their own confidence.
ACCEPT_CONFIDENCE = 0.72

#: Fuzzy scores in ``[LOW_CONFIDENCE, ACCEPT_CONFIDENCE)`` are accepted with
#: half confidence and a "low-confidence" note; below that the text is unmapped.
LOW_CONFIDENCE = 0.55

#: Keyword/hard-override confidence (the mapping is a weak prior, never 1.0).
KEYWORD_CONFIDENCE = 0.95

#: Segments for the same action closer than this are merged into one command.
MERGE_GAP_SEC = 2.0

#: Default subprocess timeout for the ASR worker (seconds).
DEFAULT_ASR_TIMEOUT = 300.0

#: Default subprocess timeout for ffmpeg audio extraction (seconds).
DEFAULT_FFMPEG_TIMEOUT = 120.0

#: Filler words that do not change a command's meaning (``asr_commands.md`` 1.2).
FILLERS: tuple[str, ...] = (
    "please",
    "now",
    "okay",
    "ok",
    "go ahead",
    "can you",
    "could you",
    "i want you to",
    "let's",
    "let me see",
    "one more time",
    "again",
    "thank you",
)

#: Number words converted to digits for blink counts (``asr_commands.md`` 1.3).
NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

#: Tokens ignored when computing token overlap between text and a phrase.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "can",
        "could",
        "do",
        "for",
        "have",
        "i",
        "in",
        "is",
        "it",
        "let",
        "me",
        "my",
        "of",
        "on",
        "please",
        "the",
        "to",
        "up",
        "with",
        "you",
        "your",
        "yourself",
    }
)

# --------------------------------------------------------------------------- #
# Command lexicon (canonical phrases + aliases + known ASR mishearings)
# --------------------------------------------------------------------------- #
#: Canonical phrases from ``agent/reference/asr_commands.md`` section 2.
CANONICAL_PHRASES: dict[str, tuple[str, ...]] = {
    "rest": (
        "relax your face",
        "at rest",
        "let your face relax",
        "don't move",
        "neutral face",
    ),
    "raise_eyebrows": (
        "raise your eyebrows",
        "lift your eyebrows",
        "raise your brows",
    ),
    "gentle_eye_closure": (
        "close your eyes gently",
        "gently close your eyes",
    ),
    "forced_eye_closure": (
        "close your eyes tightly",
        "squeeze your eyes shut",
        "force your eyes closed",
    ),
    "repeated_blinking": (
        "blink repeatedly",
        "keep blinking",
        "blink a few times",
    ),
    "gentle_smile": (
        "smile gently",
        "give me a gentle smile",
    ),
    "big_smile": (
        "big smile",
        "smile broadly",
        "show me your teeth",
    ),
    "puff_cheeks": (
        "puff your cheeks",
        "blow out your cheeks",
    ),
    "nose_wrinkle": (
        "wrinkle your nose",
        "scrunch your nose",
        "screw up your nose",
    ),
    "raise_upper_lip": (
        "raise your upper lip",
        "lift your upper lip",
        "show your upper teeth",
    ),
    "depress_lower_lip": (
        "depress your lower lip",
        "pull your lower lip down",
        "show your lower teeth",
    ),
    "platysma": (
        "tighten your neck",
        "tense your neck",
        "platysma",
    ),
    "lip_pucker": (
        "pucker your lips",
        "purse your lips",
        "blow a kiss",
    ),
}

#: Common aliases + realistic ASR mishearings (``asr_commands.md`` 2 and 3).
#: The two bold failure cases from the reference ("scrub your legs",
#: "show your octave teeth", "pop on your chest") are explicitly covered.
ALIASES: dict[str, tuple[str, ...]] = {
    "rest": (
        "stop",
        "hold still",
        "rest",
        "relax",
        "stop moving",
        "don't move your face",
        "dont move",
        "dont move your face",
        "do not move",
        "let your face rest",
    ),
    "raise_eyebrows": (
        "look surprised",
        "wrinkle your forehead",
        "eyebrows up",
        "raise both eyebrows",
        "rays your eyebrows",
        "raise your eye brows",
        "rise your eyebrows",
        "raise your eyebrow",
        "lift your brows",
        "brows up",
    ),
    "gentle_eye_closure": (
        "close your eyes softly",
        "softly close your eyes",
        "gentle eye closure",
        "close your eyes and relax",
        "gently close your ice",
        "close your ice gently",
        "softly close your ice",
        "gently shut your eyes",
    ),
    "forced_eye_closure": (
        "close them as hard as you can",
        "squeeze your eyes",
        "tightly close your eyes",
        "close your eyes with force",
        "maximal eye closure",
        "squeeze your eyes short",
        "close your eyes hard",
        "shut your eyes tightly",
        "squeeze your eyes tightly",
    ),
    "repeated_blinking": (
        "blink several times",
        "blink 3 times",
        "blink your eyes repeatedly",
        "open and close your eyes several times",
        "blink repeat",
        "blink three times",
        "blink tree times",
        "blink again",
        "keep blinking your eyes",
        "blink a bit",
        "blink multiple times",
    ),
    "gentle_smile": (
        "small smile",
        "slight smile",
        "smile softly",
        "just a little smile",
        "smile without showing teeth",
        "soft smile",
        "little smile",
        "smile jelly",
        "gentle smile",
        "smile a little",
    ),
    "big_smile": (
        "smile as wide as you can",
        "big broad smile",
        "grin",
        "give me a big smile",
        "bag smile",
        "pig smile",
        "smile big",
        "show me your t's",
        "show me your tease",
        "show your teech",
        "show me your teeth",
        "wide smile",
        "toothy smile",
        "smile widely",
    ),
    "puff_cheeks": (
        "fill your cheeks with air",
        "hold your breath and puff your cheeks",
        "blow your cheeks",
        "cheeks full of air",
        "puff your chicks",
        "punch your cheeks",
        "pop your cheeks",
        "blow your cheeks out",
        "puff out your cheeks",
        "scrub your legs",
        "scrub your leg",
        "pop on your chest",
        "pop your chest",
        "pop on the chest",
        "puff up your cheeks",
    ),
    "nose_wrinkle": (
        "wrinkle your nose like a rabbit",
        "wriggle your nose",
        "sniff and wrinkle your nose",
        "scrub your nose",
        "screw your nose",
        "scrunch your noes",
        "screw your nose up",
        "wrinkle your noes",
        "sniff your nose",
        "wrinkle up your nose",
        "screw up nose",
        "screw up your nose",
        "wrinkle nose",
        "scrunch nose",
    ),
    "raise_upper_lip": (
        "lift your top lip",
        "curl your upper lip",
        "snarl",
        "show me your upper teeth",
        "show your octave teeth",
        "raise your upper leap",
        "lift your top leap",
        "snarl your lip",
        "upper lip raise",
        "show me your octave teeth",
        "curl your top lip",
        "show top lip",
        "show your top lip",
        "show me your top lip",
        "show top teeth",
        "show your top teeth",
        "raise your top lip",
        "show your upper lip",
    ),
    "depress_lower_lip": (
        "lower your bottom lip",
        "push your lower lip down",
        "show me your bottom teeth",
        "louver your bottom lip",
        "the press your lower lip",
        "show me your bottom teech",
        "show your lower teeth",
        "depress your lower leap",
        "pull your bottom lip down",
        "depress your bottom lip",
        "lower your lower lip",
    ),
    "platysma": (
        "show me your neck muscles",
        "angry neck",
        "make your neck muscles pop",
        "flex your neck",
        "angry next",
        "hungry neck",
        "tense your next",
        "plasma",
        "platisma",
        "tighten your next",
        "flex your next",
        "show your neck muscles",
        "make your neck muscles pop",
    ),
    "lip_pucker": (
        "kiss the camera",
        "make a kiss face",
        "round your lips",
        "push your lips forward",
        "pucker your hips",
        "pick up your lips",
        "pursue your lips",
        "blow a case",
        "blow your kiss",
        "pucker up",
        "purse your lips",
        "make a kiss",
        "kiss face",
    ),
}

#: Feedback / negative phrases that are not commands (``asr_commands.md`` 4.6).
_FEEDBACK_TOKENS: frozenset[str] = frozenset(
    {
        "good",
        "great",
        "perfect",
        "nice",
        "excellent",
        "beautiful",
        "correct",
        "yes",
        "yeah",
        "yep",
        "right",
        "well",
        "done",
        "fine",
        "job",
        "very",
        "much",
        "thanks",
        "hmm",
        "mmm",
        "uh",
        "huh",
    }
)

#: Cues that mean "forced" vs "gentle" eye closure (override rules 4.1).
_FORCED_CUES: tuple[str, ...] = (
    "tight",
    "tightly",
    "hard",
    "squeeze",
    "squeezing",
    "squeezed",
    "force",
    "forced",
    "maximal",
    "maximum",
    "strongly",
    "strong",
)
_GENTLE_CUES: tuple[str, ...] = (
    "gentle",
    "gently",
    "soft",
    "softly",
    "relax",
    "relaxed",
    "lightly",
    "light",
)
_EYE_CLOSURE_BASE: tuple[str, ...] = (
    "close your eyes",
    "gently close your eyes",
    "eye closure",
    "close them",
    "squeeze your eyes",
)

#: Repetition cues for blinks (``asr_commands.md`` 4.5).
_BLINK_REPEAT_CUES: tuple[str, ...] = (
    "repeat",
    "repeated",
    "repeatedly",
    "several",
    "few",
    "times",
    "again",
    "keep",
    "open and close",
    "multiple",
    "three",
    "tree",
    "two",
    "four",
    "five",
    "blink repeat",
)

_UPPER_LIP_CUES: tuple[str, ...] = (
    "upper lip",
    "top lip",
    "upper teeth",
    "upper tooth",
    "octave teeth",
    "octave",
    "upper leap",
    "top leap",
    "snarl",
    "curl your upper lip",
    "raise your upper",
    "lift your upper",
    "curl your top lip",
)
_LOWER_LIP_CUES: tuple[str, ...] = (
    "lower lip",
    "bottom lip",
    "lower teeth",
    "lower tooth",
    "bottom teeth",
    "bottom tooth",
    "bottom teech",
    "lower teech",
    "chin",
    "depress",
    "louver",
    "lower leap",
    "press your lower lip",
    "pull your lower",
    "push your lower",
)

_NOSE_CUES: tuple[str, ...] = (
    "wrinkle",
    "wrinkled",
    "wrinkling",
    "scrunch",
    "scrunching",
    "screw",
    "scrub",
    "sniff",
    "sniffing",
    "wriggle",
    "wriggling",
    "rabbit",
    "screw up",
)

_SMILE_SIGNALS: tuple[str, ...] = (
    "smile",
    "smiles",
    "smiling",
    "grin",
    "grinning",
    "teeth",
    "tooth",
    "teech",
    "tease",
    "show me your t s",
    "show your t s",
)
_BIG_SMILE_CUES: tuple[str, ...] = (
    "big",
    "broad",
    "wide",
    "grin",
    "grinning",
    "teeth",
    "tooth",
    "teech",
    "tease",
    "show me your t s",
    "show your t s",
    "as wide as",
    "toothy",
)
_GENTLE_SMILE_CUES: tuple[str, ...] = (
    "gentle",
    "gently",
    "small",
    "slight",
    "little",
    "soft",
    "softly",
    "jelly",
    "without showing",
)
#: Single tokens that only express "a smile" without telling gentle vs big.
_SMILE_TOKEN_SIGNALS: frozenset[str] = frozenset(
    word
    for phrase in _SMILE_SIGNALS
    for word in phrase.split()
    if word not in STOPWORDS
)

_PUFF_CUES: tuple[str, ...] = (
    "cheek",
    "cheeks",
    "puff",
    "puffed",
    "puffing",
    "inflate",
    "inflated",
    "scrub your legs",
    "scrub your leg",
    "pop on your chest",
    "pop your chest",
    "pop on the chest",
    "cheeks full",
)
_PUCKER_CUES: tuple[str, ...] = (
    "pucker",
    "puckered",
    "puckering",
    "purse",
    "pursed",
    "pursing",
    "kiss",
    "kissing",
    "whistle",
    "round your lips",
    "push your lips forward",
    "pucker up",
)

_EYEBROW_WORDS: tuple[str, ...] = ("eyebrow", "eyebrows", "brow", "brows")
_EYEBROW_CUES: tuple[str, ...] = (
    "raise",
    "raised",
    "raising",
    "lift",
    "lifted",
    "lifting",
    "up",
    "rays",
    "rise",
    "rising",
    "surprised",
    "wrinkle your forehead",
    "forehead",
    "higher",
)

_PLATYSMA_MEDICAL_CUES: tuple[str, ...] = ("platysma", "platisma", "plasma")
_PLATYSMA_NECK_CUES: tuple[str, ...] = (
    "tense",
    "tighten",
    "tight",
    "flex",
    "flexing",
    "angry",
    "hungry",
    "muscle",
    "muscles",
    "pop",
    "show",
    "make",
)
_NEXT_AS_NECK_CUES: tuple[str, ...] = (
    "angry",
    "hungry",
    "tense",
    "tighten",
    "tight",
    "flex",
    "muscle",
    "pop",
)

#: Rest cues are stored post-normalisation ("don't" -> "don t").
_REST_STRONG_CUES: tuple[str, ...] = (
    "relax your face",
    "let your face relax",
    "at rest",
    "neutral face",
    "hold still",
    "stop moving",
    "do not move",
    "dont move",
    "don t move",
    "dont move your face",
    "don t move your face",
    "let your face rest",
)
_REST_WEAK_CUES: tuple[str, ...] = ("relax", "rest", "stop", "relaxed")


def _merge_phrase_table() -> dict[str, tuple[str, ...]]:
    """Normalise and merge the canonical/alias tables into one lookup."""
    merged: dict[str, tuple[str, ...]] = {}
    for action in CANONICAL_ACTIONS:
        phrases: list[str] = []
        for phrase in CANONICAL_PHRASES.get(action, ()) + ALIASES.get(action, ()):
            normalized = normalize_command_text(phrase)
            if normalized and normalized not in phrases:
                phrases.append(normalized)
        merged[action] = tuple(phrases)
    return merged


# --------------------------------------------------------------------------- #
# Normalisation and small text helpers
# --------------------------------------------------------------------------- #
def normalize_command_text(text: str) -> str:
    """Normalise one ASR line for matching.

    Lowercase; replace ``-``/``_``/``/`` with spaces; remove filler phrases;
    convert number words to digits; strip punctuation; collapse whitespace.
    Implements ``agent/reference/asr_commands.md`` section 1.
    """
    if not text:
        return ""
    lowered = text.lower().replace("-", " ").replace("_", " ").replace("/", " ")
    for filler in FILLERS:
        lowered = re.sub(rf"(?<!\w){re.escape(filler)}(?!\w)", " ", lowered)
    for word, digit in NUMBER_WORDS.items():
        lowered = re.sub(rf"\b{word}\b", digit, lowered)
    stripped = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in lowered)
    return " ".join(stripped.split())


def _head(text: str) -> str:
    """Return *text* padded so phrase containment can use word boundaries."""
    return f" {text} "


def _has_phrase(text: str, phrase: str) -> bool:
    """True when the already-normalised *phrase* occurs as whole words."""
    return _head(phrase) in _head(text)


def _has_word(tokens: Sequence[str], *words: str) -> bool:
    """True when any of *words* is one of the normalised *tokens*."""
    return any(word in tokens for word in words)


def _starts_with_token(tokens: Sequence[str], prefix: str) -> bool:
    """True when any token starts with *prefix* (covers blink/blinking/blinks)."""
    return any(token.startswith(prefix) for token in tokens)


def _first_phrase(text: str, phrases: Iterable[str]) -> list[str]:
    """Return the phrases from *phrases* that occur in *text* (ordered, unique)."""
    matched: list[str] = []
    for phrase in phrases:
        if phrase not in matched and _has_phrase(text, phrase):
            matched.append(phrase)
    return matched


def _content_tokens(text: str) -> frozenset[str]:
    """Return meaningful tokens of *text* for Jaccard overlap."""
    return frozenset(token for token in text.split() if token not in STOPWORDS)


def _token_jaccard(left: str, right: str) -> float:
    """Jaccard overlap of the content tokens of two normalised strings."""
    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


# --------------------------------------------------------------------------- #
# Hard keyword overrides (``asr_commands.md`` section 4)
# --------------------------------------------------------------------------- #
# Every override returns ``(action, confidence, matched_terms)`` or ``None``
# when it does not apply.  They encode the clinical distinctions that fuzzy
# matching alone gets wrong, so they are evaluated before fuzzy scoring.

def _dedupe(items: Iterable[str]) -> list[str]:
    """Return *items* without duplicates, preserving order."""
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _is_feedback(text: str, tokens: Sequence[str]) -> bool:
    """True for praise/acknowledgement lines that are not commands."""
    if not tokens:
        return True
    if "wait" in tokens or "waiting" in tokens:
        return True
    return all(token in _FEEDBACK_TOKENS for token in tokens)


def _eye_closure_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map eye-closure commands, distinguishing gentle from forced closure."""
    closure_signal = _has_word(
        tokens,
        "close",
        "closed",
        "closing",
        "shut",
        "shuts",
        "shutting",
        "squeeze",
        "squeezing",
        "squeezed",
    ) and (
        _has_word(tokens, "eye", "eyes", "ice", "eyelid", "eyelids", "them")
        or _has_phrase(text, "eye closure")
    )
    if not closure_signal and not _has_phrase(text, "eye closure"):
        return None
    forced = _first_phrase(text, _FORCED_CUES)
    gentle = _first_phrase(text, _GENTLE_CUES)
    base = _first_phrase(text, _EYE_CLOSURE_BASE) or ["close eyes"]
    if forced:
        # "tight/squeeze/hard/force" always wins over "gentle" (rule 4.1).
        return "forced_eye_closure", KEYWORD_CONFIDENCE, _dedupe(base + forced)
    if gentle:
        return "gentle_eye_closure", KEYWORD_CONFIDENCE, _dedupe(base + gentle)
    # Bare "close your eyes": clinically the default instruction is gentle.
    return "gentle_eye_closure", 0.5, base


def _blink_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map blinking commands; distinguish repeated from a bare single blink."""
    has_blink = _starts_with_token(tokens, "blink")
    open_close = _has_phrase(text, "open and close") and _has_phrase(text, "times")
    if not has_blink and not open_close:
        return None
    # Repetition cues are read from the raw line so the "again" filler removal
    # in normalisation does not hide "blink again".
    raw_lower = raw_text.lower()
    repeats = [
        cue
        for cue in _BLINK_REPEAT_CUES
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", raw_lower)
        or _has_phrase(text, cue)
    ]
    if repeats:
        return "repeated_blinking", KEYWORD_CONFIDENCE, _dedupe(["blink"] + repeats[:3])
    # Bare "blink" is ambiguous without a visual >=3-cycle check; keep it as a
    # low-confidence repeated_blinking hint for fusion.
    return "repeated_blinking", 0.4, ["blink"]


def _lip_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map upper/lower lip commands before the generic smile family."""
    upper = _first_phrase(text, _UPPER_LIP_CUES)
    lower = _first_phrase(text, _LOWER_LIP_CUES)
    if upper and not lower:
        return "raise_upper_lip", KEYWORD_CONFIDENCE, upper
    if lower and not upper:
        return "depress_lower_lip", KEYWORD_CONFIDENCE, lower
    if upper and lower:
        # "upper lip then lower lip" style phrasing: both regions are named,
        # so a single label would be a guess.  Let fuzzy/review decide.
        return None
    return None


def _nose_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map nose-wrinkle commands (nose/scrunch/screw/scrub family)."""
    if not _has_word(tokens, "nose", "noes", "nasal", "nostril", "nostrils"):
        return None
    cues = _first_phrase(text, _NOSE_CUES)
    if cues:
        return "nose_wrinkle", KEYWORD_CONFIDENCE, cues
    return None


def _smile_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map smile commands, distinguishing big/teeth smiles from gentle smiles."""
    signals = _first_phrase(text, _SMILE_SIGNALS)
    if not signals:
        return None
    big = _first_phrase(text, _BIG_SMILE_CUES)
    gentle = _first_phrase(text, _GENTLE_SMILE_CUES)
    base = signals[:1]
    if big:
        # Big/teeth cues always win over gentle cues (rule 4.2).
        return "big_smile", KEYWORD_CONFIDENCE, _dedupe(base + big)
    if gentle:
        return "gentle_smile", KEYWORD_CONFIDENCE, _dedupe(base + gentle)
    # Bare "smile" without an intensity cue is genuinely ambiguous: do not let
    # the weak audio prior pick between gentle and big.  Known degraded aliases
    # ("bag smile") are left to the fuzzy phrase table instead.
    residual = _content_tokens(text) - _SMILE_TOKEN_SIGNALS
    if residual:
        return None
    return None, 0.0, ["ambiguous: gentle_smile vs big_smile"]


def _mouth_shape_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map puff-cheeks vs lip-pucker commands (mouth-shape family, rule 4.4)."""
    puff = _first_phrase(text, _PUFF_CUES)
    pucker = _first_phrase(text, _PUCKER_CUES)
    if puff and not pucker:
        return "puff_cheeks", KEYWORD_CONFIDENCE, puff
    if pucker and not puff:
        return "lip_pucker", KEYWORD_CONFIDENCE, pucker
    if puff and pucker:
        # "blow out your cheeks" vs "blow a kiss": the noun disambiguates.
        if _has_word(tokens, "cheek", "cheeks"):
            return "puff_cheeks", 0.7, _dedupe(puff + pucker)
        if _has_word(tokens, "kiss"):
            return "lip_pucker", 0.7, _dedupe(puff + pucker)
        return None
    return None


def _eyebrow_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map eyebrow-raise commands, including the "rays/rise" mishearings."""
    brow = _has_word(tokens, *_EYEBROW_WORDS) or _has_phrase(text, "eye brow") or _has_phrase(
        text, "eye brows"
    )
    if brow:
        cues = _first_phrase(text, _EYEBROW_CUES)
        if cues:
            return "raise_eyebrows", KEYWORD_CONFIDENCE, cues
        return None
    if _has_phrase(text, "surprised") or _has_phrase(text, "look surprised"):
        return "raise_eyebrows", KEYWORD_CONFIDENCE, ["surprised"]
    if _has_phrase(text, "forehead") and _has_word(tokens, "wrinkle", "wrinkled"):
        return "raise_eyebrows", KEYWORD_CONFIDENCE, ["forehead"]
    return None


def _platysma_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map platysma/neck commands, including "plasma"/"angry next" mishearings."""
    medical = _first_phrase(text, _PLATYSMA_MEDICAL_CUES)
    if medical:
        return "platysma", KEYWORD_CONFIDENCE, medical
    neckish = _has_word(tokens, "neck", "necks")
    if not neckish and _has_word(tokens, "next"):
        neckish = _has_word(tokens, *_NEXT_AS_NECK_CUES)
    if not neckish:
        return None
    cues = _first_phrase(text, _PLATYSMA_NECK_CUES)
    if cues:
        return "platysma", KEYWORD_CONFIDENCE, cues
    return None


def _rest_override(
    raw_text: str, text: str, tokens: Sequence[str]
) -> tuple[str | None, float, list[str]] | None:
    """Map rest/relax commands; returns None for other text."""
    strong = _first_phrase(text, _REST_STRONG_CUES)
    if strong:
        return "rest", KEYWORD_CONFIDENCE, strong
    weak = _first_phrase(text, _REST_WEAK_CUES)
    if weak:
        return "rest", 0.7, weak
    return None


_OVERRIDES = (
    # Blinks come first: "open and close your eyes several times" contains an
    # eye-closure pattern but is a repeated-blink command.
    _blink_override,
    _eye_closure_override,
    _lip_override,
    _nose_override,
    _smile_override,
    _mouth_shape_override,
    _eyebrow_override,
    _platysma_override,
    _rest_override,
)

#: Normalised phrase table used by the fuzzy fallback.
_ACTION_PHRASES: dict[str, tuple[str, ...]] = _merge_phrase_table()


def _fuzzy_map(text: str) -> tuple[str | None, float, list[str]]:
    """Deterministic fuzzy mapping (``asr_commands.md`` section 5).

    Combines ``SequenceMatcher`` and token Jaccard overlap over every canonical
    phrase of every action.  Conservative thresholds:
    ``>= 0.72`` accept, ``0.55-0.72`` accept at half confidence, ``< 0.55``
    unmapped.
    """
    if not text:
        return None, 0.0, []
    scores: dict[str, float] = {}
    terms: dict[str, list[str]] = {}
    for action, phrases in _ACTION_PHRASES.items():
        best = 0.0
        best_phrases: list[str] = []
        for phrase in phrases:
            if text == phrase or _has_phrase(text, phrase):
                score = 1.0
            else:
                sequence = SequenceMatcher(None, text, phrase).ratio()
                token = _token_jaccard(text, phrase)
                score = max(0.6 * sequence + 0.4 * token, sequence)
            score = min(max(score, 0.0), 1.0)
            if score > best + 1e-9:
                best = score
                best_phrases = [phrase]
            elif abs(score - best) <= 1e-9 and phrase not in best_phrases:
                best_phrases.append(phrase)
        scores[action] = best
        terms[action] = best_phrases

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_action, best_score = ranked[0]
    if best_score < LOW_CONFIDENCE:
        return None, 0.0, []
    if best_score >= ACCEPT_CONFIDENCE:
        runner = ranked[1]
        if runner[1] >= LOW_CONFIDENCE and (best_score - runner[1]) < 0.05:
            # Two plausible actions within 0.05: do not guess.
            return None, 0.0, [
                f"ambiguous: {best_action} vs {runner[0]}",
                *(terms[best_action][:1]),
                *(terms[runner[0]][:1]),
            ]
        return best_action, round(best_score, 3), terms[best_action][:2]
    return best_action, round(0.5 * best_score, 3), terms[best_action][:2]


def map_command_to_action(text: str) -> tuple[str | None, float, list[str]]:
    """Map one transcript line to a canonical action.

    Parameters
    ----------
    text:
        Raw ASR transcript line, e.g. ``"give me a gentle smile please"``.

    Returns
    -------
    tuple
        ``(action, confidence, matched_terms)`` where ``action`` is one of
        :data:`CANONICAL_ACTIONS` or ``None`` when the line is not a command or
        is too ambiguous; ``confidence`` is a weak-prior score in ``[0, 1]``;
        ``matched_terms`` are the keyword/phrase fragments that drove the
        decision (useful for review audit).

    Notes
    -----
    Hard clinical overrides (forced vs gentle closure, big vs gentle smile,
    puff vs pucker, upper/lower lip) are applied before fuzzy scoring.  The
    mapping never raises on arbitrary text.
    """
    if not isinstance(text, str):
        return None, 0.0, []
    normalized = normalize_command_text(text)
    tokens = normalized.split()
    if not tokens:
        return None, 0.0, []
    if _is_feedback(normalized, tokens):
        return None, 0.0, []
    for override in _OVERRIDES:
        result = override(text, normalized, tokens)
        if result is not None:
            action, confidence, matched = result
            if action is None:
                return None, 0.0, list(matched)
            return action, round(min(max(float(confidence), 0.0), 1.0), 3), list(matched)
    return _fuzzy_map(normalized)


# --------------------------------------------------------------------------- #
# ffmpeg audio extraction
# --------------------------------------------------------------------------- #
class AudioExtractionError(RuntimeError):
    """Raised when ffmpeg cannot produce a usable 16 kHz mono WAV."""


def _tail(text: str, limit: int = 300) -> str:
    """Return the last *limit* characters of *text* on one line."""
    compact = " ".join((text or "").split())
    return compact[-limit:]


def extract_audio(
    video_path: str | Path,
    out_wav: str | Path,
    *,
    ffmpeg: str | None = None,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> Path:
    """Extract a 16 kHz mono PCM16 WAV from *video_path* with ffmpeg.

    Parameters
    ----------
    video_path:
        Input examination video.
    out_wav:
        Destination WAV path; parent directories are created.
    ffmpeg:
        Optional explicit ffmpeg executable.  Falls back to ``FP_FFMPEG`` and
        then to ``ffmpeg`` on ``PATH``.
    timeout:
        Subprocess timeout in seconds.

    Returns
    -------
    pathlib.Path
        The written WAV path.

    Raises
    ------
    AudioExtractionError
        When ffmpeg is missing, the input is missing, the video has no audio
        track, the conversion times out, or no usable WAV is produced.
    """
    ffmpeg_exe = (ffmpeg or os.environ.get("FP_FFMPEG", "") or "").strip() or shutil.which(
        "ffmpeg"
    )
    if not ffmpeg_exe:
        raise AudioExtractionError(
            "ffmpeg not found on PATH (required for audio extraction; "
            "install ffmpeg or set FP_FFMPEG)"
        )
    video = Path(video_path)
    if not video.is_file():
        raise AudioExtractionError(f"video not found: {video}")
    target = Path(out_wav)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError(
            f"ffmpeg timed out after {float(timeout):.0f}s extracting audio from {video}"
        ) from exc
    except OSError as exc:
        raise AudioExtractionError(f"cannot run ffmpeg ({ffmpeg_exe}): {exc}") from exc

    if completed.returncode != 0:
        stderr = completed.stderr or ""
        lowered = stderr.lower()
        if "does not contain any stream" in lowered or "matches no streams" in lowered:
            reason = "video has no audio track"
        else:
            reason = "ffmpeg audio extraction failed"
        detail = _tail(stderr)
        raise AudioExtractionError(f"{reason}: {detail}" if detail else reason)
    if not target.is_file() or target.stat().st_size <= 44:
        raise AudioExtractionError(f"ffmpeg produced no usable audio for {video}")
    return target


# --------------------------------------------------------------------------- #
# Worker / in-process transcription plumbing
# --------------------------------------------------------------------------- #
def _worker_script() -> Path:
    """Path of the standalone faster-whisper worker shipped next to this module."""
    return Path(__file__).with_name("asr_worker.py")


def _configured_python(config: Any) -> str:
    """Return the ASR interpreter configured on *config* or via the environment."""
    explicit = str(getattr(config, "asr_python", "") or "").strip()
    if explicit:
        return explicit
    return os.environ.get("FP_ASR_PYTHON", "").strip()


def _resolve_timeout(timeout: float | None) -> float:
    """Resolve the ASR timeout from the argument or ``FP_ASR_TIMEOUT``."""
    if timeout is not None:
        return float(timeout)
    raw = os.environ.get("FP_ASR_TIMEOUT", "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            logger.warning("ignoring invalid FP_ASR_TIMEOUT=%r", raw)
    return DEFAULT_ASR_TIMEOUT


def _note(diagnostics: list[str], message: str) -> None:
    """Record a human-readable degradation reason and log it as a warning."""
    diagnostics.append(message)
    logger.warning(message)


def _faster_whisper_module() -> Any:
    """Import faster-whisper from the current interpreter (raises ImportError)."""
    return importlib.import_module("faster_whisper")


def _run_in_process(wav_path: Path, *, model: str, language: str) -> dict[str, Any]:
    """Transcribe in the current interpreter via :mod:`fp.agent.asr_worker`."""
    from .asr_worker import transcribe_audio

    return transcribe_audio(str(wav_path), model=model, language=language)


def _validate_worker_payload(payload: Any, diagnostics: list[str]) -> dict[str, Any] | None:
    """Validate the worker JSON contract; return ``None`` when malformed."""
    if not isinstance(payload, dict):
        _note(diagnostics, "ASR worker wrote JSON that is not an object")
        return None
    segments = payload.get("segments")
    if not isinstance(segments, list):
        _note(diagnostics, "ASR worker JSON has no 'segments' list")
        return None
    clean: list[dict[str, Any]] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text", "") or "").strip()
        if not text:
            continue
        try:
            start = max(0.0, float(segment.get("start", 0.0) or 0.0))
            end = max(start, float(segment.get("end", start) or start))
        except (TypeError, ValueError):
            continue
        item: dict[str, Any] = {"start": start, "end": end, "text": text}
        raw_words = segment.get("words")
        if isinstance(raw_words, list):
            words: list[dict[str, Any]] = []
            for word in raw_words:
                if not isinstance(word, dict):
                    continue
                token = str(word.get("word", "") or "").strip()
                if not token:
                    continue
                try:
                    w_start = max(0.0, float(word.get("start", start) or start))
                    w_end = max(w_start, float(word.get("end", w_start) or w_start))
                except (TypeError, ValueError):
                    continue
                words.append({"start": w_start, "end": w_end, "word": token})
            if words:
                item["words"] = words
        clean.append(item)
    language = str(payload.get("language") or "en")
    return {"language": language, "segments": clean}


def _run_worker_subprocess(
    wav_path: Path,
    *,
    python_exe: str,
    model: str,
    language: str,
    timeout: float,
    work_dir: Path,
    diagnostics: list[str],
) -> dict[str, Any] | None:
    """Run :mod:`fp.agent.asr_worker` with *python_exe* and return its JSON."""
    out_json = work_dir / "asr_segments.json"
    command = [
        python_exe,
        str(_worker_script()),
        "--audio",
        str(wav_path),
        "--out",
        str(out_json),
        "--model",
        model,
        "--language",
        language,
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        _note(diagnostics, f"ASR worker timed out after {timeout:.0f}s")
        return None
    except OSError as exc:
        _note(diagnostics, f"ASR worker could not start ({python_exe}): {exc}")
        return None
    if completed.returncode != 0:
        detail = _tail(completed.stderr or "")
        suffix = f": {detail}" if detail else ""
        _note(diagnostics, f"ASR worker failed (exit code {completed.returncode}){suffix}")
        return None
    if not out_json.is_file():
        _note(diagnostics, "ASR worker exited successfully but wrote no JSON output")
        return None
    try:
        payload = load_json(out_json)
    except (OSError, ValueError) as exc:
        _note(diagnostics, f"cannot read ASR worker JSON {out_json}: {exc}")
        return None
    return _validate_worker_payload(payload, diagnostics)


def _transcribe_wav(
    wav_path: Path,
    config: Any,
    *,
    model: str,
    language: str,
    timeout: float,
    work_dir: Path,
    diagnostics: list[str],
) -> dict[str, Any] | None:
    """Transcribe *wav_path* through the configured worker or in-process."""
    python_exe = _configured_python(config)
    if python_exe:
        # Accept both an absolute interpreter path and a bare command resolved
        # through PATH (e.g. ``FP_ASR_PYTHON=python``).
        resolved = python_exe
        if not Path(python_exe).is_file():
            resolved = shutil.which(python_exe) or ""
        if resolved:
            return _run_worker_subprocess(
                wav_path,
                python_exe=resolved,
                model=model,
                language=language,
                timeout=timeout,
                work_dir=work_dir,
                diagnostics=diagnostics,
            )
        _note(
            diagnostics,
            f"configured ASR interpreter not found: {python_exe}; trying in-process fallback",
        )
    try:
        _faster_whisper_module()
    except ImportError as exc:
        _note(
            diagnostics,
            "ASR unavailable: faster-whisper is not installed in the current "
            "interpreter and no valid asr_python/FP_ASR_PYTHON is configured "
            f"({exc})",
        )
        return None
    try:
        return _run_in_process(wav_path, model=model, language=language)
    except Exception as exc:  # noqa: BLE001 - ASR must never abort the prepare stage
        _note(diagnostics, f"in-process ASR failed: {exc}")
        return None


# --------------------------------------------------------------------------- #
# AudioCommand assembly
# --------------------------------------------------------------------------- #
def merge_commands(
    commands: Iterable[AudioCommand], gap_sec: float = MERGE_GAP_SEC
) -> list[AudioCommand]:
    """Merge repeated commands for the same action within *gap_sec*.

    Implements ``asr_commands.md`` section 6: two commands for the same action
    separated by less than *gap_sec* become one command spanning both.  Unmapped
    commands (``action is None``) are never merged because they carry no label.
    """
    merged: list[AudioCommand] = []
    for command in sorted(commands, key=lambda item: (item.start_sec, item.end_sec)):
        if merged:
            previous = merged[-1]
            same_action = command.action is not None and command.action == previous.action
            if same_action and command.start_sec - previous.end_sec <= gap_sec:
                notes = " / ".join(
                    note for note in (previous.notes, command.notes) if note
                )
                merged[-1] = replace(
                    previous,
                    end_sec=max(previous.end_sec, command.end_sec),
                    confidence=max(previous.confidence, command.confidence),
                    notes=notes,
                )
                continue
        merged.append(command)
    return merged


_SPLIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(blink|blinks|blinking)\b"), "repeated_blinking"),
    (re.compile(r"\b(raise|lift)\b.*\b(eyebrow|eyebrows|brow|brows)\b"), "raise_eyebrows"),
    (re.compile(r"\b(close|shut|squeeze)\b.*\beyes?\b"), "eye_closure"),
    (re.compile(r"\bsmile\b|\bsmiling\b|\bgrin\b"), "smile"),
    (re.compile(r"\b(puff|pop|scrub|blow)\b.*\b(cheek|cheeks|chest|legs)\b"), "puff_cheeks"),
    (re.compile(r"\bnose\b|\bwrinkle\b|\bscrunch\b|\bscrew\b"), "nose_wrinkle"),
    (re.compile(r"\b(upper|top)\b.*\b(lip|teeth)\b"), "raise_upper_lip"),
    (re.compile(r"\b(show|bare)\b.*\bteeth\b"), "raise_upper_lip"),
    (re.compile(r"\b(lower|bottom)\b.*\blip\b"), "depress_lower_lip"),
    (re.compile(r"\b(drop|depress|pull)\b.*\blip\b"), "depress_lower_lip"),
    (re.compile(r"\b(neck|angry|platysma)\b"), "platysma"),
    (re.compile(r"\b(pucker|kiss|whistle)\b"), "lip_pucker"),
)


def _refine_split_action(text: str, hint: str) -> tuple[str, float]:
    """Resolve split clauses whose mapped action is intentionally ambiguous."""
    lower = text.lower()
    if hint == "eye_closure":
        forced = any(token in lower for token in ("tight", "force", "squeeze", "hard"))
        return ("forced_eye_closure" if forced else "gentle_eye_closure"), 0.85
    if hint == "smile":
        big = any(token in lower for token in ("big", "bigger", "teeth", "grin"))
        return ("big_smile" if big else "gentle_smile"), 0.8
    action, confidence, _ = map_command_to_action(text)
    return (action or hint), (confidence or 0.55)


def _split_segment_by_words(segment: dict[str, Any]) -> list[dict[str, Any]]:
    """Split one long Whisper segment at action-keyword clauses.

    Whisper often merges several doctor instructions into one 10-20 s segment
    ("raise your eyebrows ... close your eyes ... smile").  The worker now emits
    word timestamps; this helper cuts the segment where a new action phrase
    starts so the agent can map each clause to its own action and interval.
    Returns the original segment when it is short or no clear split is found.
    """
    words = segment.get("words")
    if not isinstance(words, list) or len(words) < 5:
        return [segment]
    tokens = [
        (str(word.get("word", "")).strip(), float(word.get("start", 0.0)), float(word.get("end", 0.0)))
        for word in words
        if isinstance(word, dict) and str(word.get("word", "")).strip()
    ]
    if len(tokens) < 5:
        return [segment]

    hits: list[tuple[int, str]] = []
    for index in range(len(tokens)):
        window = " ".join(token[0] for token in tokens[index : index + 5]).lower()
        for pattern, hint in _SPLIT_PATTERNS:
            if pattern.search(window):
                if not hits or hits[-1][1] != hint or index - hits[-1][0] > 2:
                    hits.append((index, hint))
                break
    if len(hits) < 2:
        return [segment]

    segment_start = float(segment.get("start", 0.0))
    segment_end = float(segment.get("end", segment_start))
    clauses: list[dict[str, Any]] = []
    for position, (word_index, hint) in enumerate(hits):
        end_index = hits[position + 1][0] if position + 1 < len(hits) else len(tokens)
        clause_tokens = tokens[word_index:end_index]
        if not clause_tokens:
            continue
        text = " ".join(token[0] for token in clause_tokens).strip()
        if not text:
            continue
        start = segment_start if position == 0 else clause_tokens[0][1]
        end = segment_end if end_index >= len(tokens) else tokens[end_index][1]
        if end <= start:
            end = min(segment_end, start + 0.5)
        clauses.append(
            {
                "start": max(0.0, start),
                "end": max(start, end),
                "text": text,
                "hint": hint,
            }
        )
    return clauses if len(clauses) >= 2 else [segment]


def _commands_from_result(
    result: dict[str, Any], *, merge: bool
) -> list[AudioCommand]:
    """Map worker segments to :class:`AudioCommand` objects."""
    commands: list[AudioCommand] = []
    segments: list[dict[str, Any]] = []
    for segment in result.get("segments", []):
        if not isinstance(segment, dict):
            continue
        segments.extend(_split_segment_by_words(segment))

    for segment in segments:
        raw_text = str(segment.get("text", "") or "").strip()
        if not raw_text:
            continue
        start = max(0.0, float(segment.get("start", 0.0) or 0.0))
        end = max(start, float(segment.get("end", start) or start))
        hint = segment.get("hint")
        if hint:
            action, confidence = _refine_split_action(raw_text, str(hint))
            matched: list[str] = [str(hint)]
        else:
            action, confidence, matched = map_command_to_action(raw_text)
        notes = ""
        if hint:
            notes = "split from long ASR segment"
        elif action is None:
            notes = f"unmapped: {raw_text}"
        elif confidence < LOW_CONFIDENCE:
            suffix = f": {', '.join(matched)}" if matched else ""
            notes = f"low-confidence ASR mapping{suffix}"
        commands.append(
            AudioCommand(
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                text=raw_text,
                action=action,
                confidence=confidence,
                source="asr",
                notes=notes,
            )
        )
    if merge:
        commands = merge_commands(commands)
    return commands


def transcribe_commands(
    video_path: str | Path,
    config: Any,
    *,
    diagnostics: list[str] | None = None,
    timeout: float | None = None,
    work_dir: str | Path | None = None,
    merge: bool = True,
) -> list[AudioCommand]:
    """Transcribe the examination audio and map commands to canonical actions.

    Parameters
    ----------
    video_path:
        Input examination video.
    config:
        :class:`fp.agent.config.AgentConfig` (or any object exposing
        ``asr_python``, ``asr_model`` and ``language``).
    diagnostics:
        Optional mutable list; human-readable reasons for every degradation are
        appended to it (this is how callers record "ASR unavailable" notes in
        the review manifest).
    timeout:
        ASR subprocess timeout in seconds; defaults to ``FP_ASR_TIMEOUT`` or
        300 s.
    work_dir:
        Optional scratch directory for the WAV and worker JSON.  A temporary
        directory is created and removed when omitted.
    merge:
        Merge repeated commands for the same action within
        :data:`MERGE_GAP_SEC` (default on).

    Returns
    -------
    list[AudioCommand]
        One command per (merged) ASR segment.  Every failure mode -- missing
        video, no audio track, no ASR available, worker timeout/crash, no
        speech -- returns an empty list and appends a note to *diagnostics*.
    """
    diagnostics = diagnostics if diagnostics is not None else []
    video = Path(video_path)
    if not video.is_file():
        _note(diagnostics, f"audio branch skipped: video not found: {video}")
        return []

    model = str(getattr(config, "asr_model", "") or "small.en")
    language = str(getattr(config, "language", "") or "en")
    worker_timeout = _resolve_timeout(timeout)

    owned_tmp: Path | None = None
    if work_dir is None:
        owned_tmp = Path(tempfile.mkdtemp(prefix="fp_agent_asr_"))
        scratch = owned_tmp
    else:
        scratch = Path(work_dir)
        scratch.mkdir(parents=True, exist_ok=True)
    try:
        wav_path = scratch / "audio_16k_mono.wav"
        try:
            extract_audio(video, wav_path)
        except AudioExtractionError as exc:
            _note(diagnostics, f"audio branch skipped: {exc}")
            return []
        except OSError as exc:
            _note(diagnostics, f"audio branch skipped: cannot write WAV: {exc}")
            return []

        result = _transcribe_wav(
            wav_path,
            config,
            model=model,
            language=language,
            timeout=worker_timeout,
            work_dir=scratch,
            diagnostics=diagnostics,
        )
        if result is None:
            return []
        commands = _commands_from_result(result, merge=merge)
        if not commands:
            logger.info("audio branch: no commands recovered (no speech?)")
        return commands
    finally:
        if owned_tmp is not None:
            shutil.rmtree(owned_tmp, ignore_errors=True)
