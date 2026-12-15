"""Standalone faster-whisper worker for the facial-palsy agent audio branch.

The main agent environment does not necessarily have ``faster-whisper``
installed, so auto-transcription is delegated to a separate Python interpreter
(:class:`fp.agent.config.AgentConfig.asr_python` / ``FP_ASR_PYTHON``).  This
module is that worker: it takes a 16 kHz mono WAV file, runs faster-whisper and
writes a small JSON document.

It is deliberately import-light: ``numpy`` and ``faster_whisper`` are imported
inside :func:`transcribe_audio`, so the module can be imported (and unit-tested)
from the main environment where faster-whisper is not installed.  It has no
project imports and no side effects at import time, which also lets it run from
any directory:

.. code-block:: bat

    C:\\Users\\lilia\\fp_asr_venv\\Scripts\\python.exe asr_worker.py ^
        --audio exam_16k_mono.wav --out segments.json --model tiny.en --language en

JSON contract::

    {
      "language": "en",
      "segments": [
        {"start": 1.25, "end": 3.10, "text": "give me a gentle smile"}
      ]
    }

The worker is offline by default: ``WhisperModel(local_files_only=True)`` and a
small local-cache resolver mean an already-downloaded model is reused without
touching the network.  Pass ``--allow-download`` once to populate the cache.

Exit codes / errors:

* ``0``   -- JSON written (possibly with ``"segments": []`` when no speech);
* ``1``   -- error printed to stderr; no JSON is written;
* ``2``   -- argparse usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "AsrWorkerError",
    "DEFAULT_MODEL",
    "inspect_wav",
    "load_wav",
    "resolve_model_path",
    "transcribe_audio",
    "write_result",
    "build_parser",
    "main",
]

#: faster-whisper model used when ``--model`` is not given.  ``tiny.en`` is
#: cached in the prepared environment; production may point ``AgentConfig`` at
#: ``small.en`` once the weights are available.
DEFAULT_MODEL = "small.en"

#: Cache roots probed for an already-downloaded faster-whisper model, in order.
#: The first one is the layout prepared for this project; the second is the
#: standard Hugging Face Hub cache used by faster-whisper >= 1.0.
_CACHE_ROOTS = (
    Path.home() / ".cache" / "faster_whisper",
    Path.home() / ".cache" / "huggingface" / "hub",
)

#: WAV audio shorter than this (seconds) is treated as "no speech".
_MIN_SPEECH_SEC = 0.10

#: RMS below this value (float samples in [-1, 1]) is treated as silence.
_SILENCE_RMS = 2e-3


class AsrWorkerError(RuntimeError):
    """Raised when the audio cannot be decoded or the model cannot be run."""


# --------------------------------------------------------------------------- #
# WAV helpers (stdlib + numpy)
# --------------------------------------------------------------------------- #
def inspect_wav(audio_path: str | Path) -> dict[str, Any]:
    """Return basic facts about a PCM WAV file using only the stdlib.

    Parameters
    ----------
    audio_path:
        Path to a PCM WAV file (the agent always feeds 16 kHz mono PCM16).

    Returns
    -------
    dict
        ``{"duration_sec", "sample_rate", "channels", "sample_width",
        "frames"}``.

    Raises
    ------
    AsrWorkerError
        If the file is missing, empty or not a readable PCM WAV.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise AsrWorkerError(f"audio file not found: {path}")
    if path.stat().st_size <= 44:
        raise AsrWorkerError(f"audio file is empty: {path}")
    try:
        with wave.open(str(path), "rb") as handle:
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            frames = handle.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise AsrWorkerError(f"cannot read WAV file {path}: {exc}") from exc
    if sample_rate <= 0:
        raise AsrWorkerError(f"invalid sample rate in {path}: {sample_rate}")
    return {
        "duration_sec": frames / float(sample_rate),
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sample_width,
        "frames": frames,
    }


def load_wav(audio_path: str | Path) -> "Any":
    """Load a PCM WAV file as a mono ``float32`` numpy array in ``[-1, 1]``.

    The agent feed is already 16 kHz mono, so no resampling is performed; an
    unexpected sample width raises :class:`AsrWorkerError` instead of silently
    returning garbage.
    """
    try:
        import numpy as np  # noqa: PLC0415 - lazy import keeps the module import-light
    except ImportError as exc:  # pragma: no cover - numpy is a project dependency
        raise AsrWorkerError("numpy is required to run the ASR worker") from exc

    info = inspect_wav(audio_path)
    width = info["sample_width"]
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise AsrWorkerError(f"unsupported WAV sample width: {width} bytes")

    try:
        with wave.open(str(audio_path), "rb") as handle:
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise AsrWorkerError(f"cannot read WAV file {audio_path}: {exc}") from exc

    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:  # 8-bit PCM is unsigned
        samples = (samples - 128.0) / 128.0
    else:
        samples = samples / float(2 ** (8 * width - 1))
    channels = int(info["channels"])
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Model resolution
# --------------------------------------------------------------------------- #
def _snapshot_dir(repo_dir: Path) -> str | None:
    """Return the newest snapshot directory of a Hugging Face cache repo dir."""
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = [entry for entry in snapshots.iterdir() if entry.is_dir()]
    # Prefer the revision recorded in refs/main, then fall back to any snapshot.
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        try:
            revision = ref.read_text(encoding="utf-8").strip()
        except OSError:
            revision = ""
        if revision:
            preferred = snapshots / revision
            if preferred.is_dir():
                candidates = [preferred] + [c for c in candidates if c != preferred]
    for candidate in candidates:
        if (candidate / "config.json").is_file() and (candidate / "model.bin").is_file():
            return str(candidate)
    return None


def resolve_model_path(model: str, *, allow_download: bool = False) -> str | None:
    """Resolve *model* to a local model directory, or ``None`` when not cached.

    Resolution order:

    1. an existing directory (``--model /path/to/ctranslate2/model``);
    2. a cached snapshot under ``FP_WHISPER_CACHE``;
    3. a cached snapshot under ``~/.cache/faster_whisper`` (project layout);
    4. a cached snapshot under the standard Hugging Face Hub cache.

    Returns ``None`` when nothing is cached and downloading is not allowed; the
    caller can then either ask faster-whisper to resolve/download the name or
    raise a clear "model not available" error.
    """
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        return str(candidate)
    if allow_download:
        # Let faster-whisper / huggingface_hub download the model as needed.
        return None

    repo_name = model if "/" in model else f"Systran/faster-whisper-{model}"
    repo_dir_name = "models--" + repo_name.replace("/", "--")
    roots: list[Path] = []
    env_root = os.environ.get("FP_WHISPER_CACHE", "").strip()
    if env_root:
        roots.append(Path(env_root).expanduser())
    roots.extend(_CACHE_ROOTS)

    for root in roots:
        repo_dir = root / repo_dir_name
        if repo_dir.is_dir():
            snapshot = _snapshot_dir(repo_dir)
            if snapshot:
                return snapshot
    return None


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #
def transcribe_audio(
    audio_path: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    language: str | None = "en",
    device: str = "cpu",
    compute_type: str = "default",
    beam_size: int = 5,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Transcribe a 16 kHz mono WAV file with faster-whisper.

    Returns the JSON contract described in the module docstring.  Short or
    silent audio returns an empty segment list instead of raising: "no speech"
    is an expected outcome of an examination video, not an error.
    """
    info = inspect_wav(audio_path)
    if info["duration_sec"] < _MIN_SPEECH_SEC:
        return {"language": language or "en", "segments": []}

    try:
        import numpy as np  # noqa: PLC0415
    except ImportError as exc:
        raise AsrWorkerError("numpy is required to run the ASR worker") from exc
    samples = load_wav(audio_path)
    if samples.size == 0:
        return {"language": language or "en", "segments": []}
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms < _SILENCE_RMS:
        return {"language": language or "en", "segments": []}

    try:
        from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError as exc:
        raise AsrWorkerError(
            "faster-whisper must be installed in the ASR interpreter"
        ) from exc

    model_path = resolve_model_path(model, allow_download=allow_download)
    if model_path is None and not allow_download:
        raise AsrWorkerError(
            f"model {model!r} is not cached locally; run the worker once with "
            "--allow-download (or set FP_WHISPER_CACHE) to populate the cache"
        )
    load_target = model_path or model
    try:
        whisper = WhisperModel(
            load_target,
            device=device,
            compute_type=compute_type,
            local_files_only=not allow_download,
        )
        segments_iter, info_obj = whisper.transcribe(
            samples,
            language=language or None,
            beam_size=max(1, int(beam_size)),
            vad_filter=False,
            word_timestamps=True,
        )
        segments: list[dict[str, Any]] = []
        duration = float(info["duration_sec"])
        for segment in segments_iter:
            text = str(getattr(segment, "text", "") or "").strip()
            if not text:
                continue
            start = max(0.0, float(getattr(segment, "start", 0.0) or 0.0))
            end = max(start, float(getattr(segment, "end", start) or start))
            # Whisper timestamps can overshoot the real audio length on noisy
            # tracks; clamp so downstream command windows stay inside the video.
            start = min(start, duration)
            end = min(end, duration)
            if end < start:
                end = start
            words: list[dict[str, Any]] = []
            for word in getattr(segment, "words", None) or []:
                token = str(getattr(word, "word", "") or "").strip()
                if not token:
                    continue
                w_start = max(0.0, float(getattr(word, "start", start) or start))
                w_end = max(w_start, float(getattr(word, "end", w_start) or w_start))
                words.append(
                    {
                        "start": round(min(w_start, duration), 3),
                        "end": round(min(w_end, duration), 3),
                        "word": token,
                    }
                )
            item: dict[str, Any] = {
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
            }
            if words:
                item["words"] = words
            segments.append(item)
    except AsrWorkerError:
        raise
    except Exception as exc:  # noqa: BLE001 - ctranslate2 raises varied errors
        raise AsrWorkerError(f"faster-whisper failed on {audio_path}: {exc}") from exc

    detected = getattr(info_obj, "language", None) or language or "en"
    return {"language": str(detected), "segments": segments}


def write_result(result: dict[str, Any], out_path: str | Path) -> Path:
    """Persist a worker result atomically and return the written path.

    Segments that cannot be interpreted (missing/empty text, non-numeric times)
    are dropped so the JSON on disk always satisfies the contract.
    """
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")

    clean_segments: list[dict[str, Any]] = []
    for segment in result.get("segments", []):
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
                words.append(
                    {
                        "start": round(min(w_start, duration := max(end, 0.0)), 3),
                        "end": round(min(w_end, duration), 3),
                        "word": token,
                    }
                )
            if words:
                item["words"] = words
        clean_segments.append(item)

    payload = {"language": str(result.get("language") or "en"), "segments": clean_segments}
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(target)
    return target


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the standalone worker."""
    parser = argparse.ArgumentParser(
        prog="asr_worker",
        description="Transcribe a 16 kHz mono WAV with faster-whisper and write JSON segments.",
    )
    parser.add_argument("--audio", required=True, help="input 16 kHz mono WAV file")
    parser.add_argument("--out", required=True, help="output JSON file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"faster-whisper model (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--language",
        default="en",
        help="language code; 'auto' lets faster-whisper detect it (default: en)",
    )
    parser.add_argument("--device", default="cpu", help="'cpu', 'cuda' or 'auto' (default: cpu)")
    parser.add_argument(
        "--compute-type",
        default="default",
        help="ctranslate2 compute type, e.g. int8 / float16 / default",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="beam size (default: 5)")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="allow the worker to download the model from the Hugging Face Hub",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the worker CLI; returns a process exit code (never raises)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    language = None if str(args.language).strip().lower() in {"auto", ""} else args.language
    try:
        result = transcribe_audio(
            args.audio,
            model=args.model,
            language=language,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            allow_download=bool(args.allow_download),
        )
        out = write_result(result, args.out)
    except AsrWorkerError as exc:
        print(f"asr_worker: error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"asr_worker: I/O error: {exc}", file=sys.stderr)
        return 1
    if not result["segments"]:
        print("asr_worker: no speech detected", file=sys.stderr)
    print(f"asr_worker: wrote {len(result['segments'])} segment(s) to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess
    raise SystemExit(main())
