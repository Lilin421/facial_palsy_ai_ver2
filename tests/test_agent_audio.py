"""Tests for T12 -- audio commands + ASR worker (``fp.agent.audio``).

Standard library only (``unittest``); no network and no real faster-whisper
model is needed.  Coverage:

* ffmpeg command construction for 16 kHz mono PCM16 extraction (subprocess
  stubbed) plus one real-ffmpeg extraction test on the mock video;
* :func:`fp.agent.audio.transcribe_commands` with a stubbed ASR worker
  (subprocess stub writing fake worker JSON), the in-process faster-whisper
  fallback, and every graceful-degradation path: missing video, no audio track,
  no ASR installed, worker timeout/crash/bad JSON, no speech;
* the deterministic command lexicon from ``agent/reference/asr_commands.md``:
  all 12 canonical actions, forced vs gentle eye closure, big vs gentle smile,
  puff-cheek mishearings ("scrub your legs", "pop on your chest"), upper-lip
  mishearing ("octave teeth"), and the conservative no-match / ambiguous cases;
* :mod:`fp.agent.asr_worker`: import without faster-whisper, WAV inspection,
  silent-audio short circuit, JSON contract, and the CLI.

Run from the repo root::

    python -m unittest discover -s tests -p "test_agent_audio.py" -v

The optional end-to-end test against the real faster-whisper venv is enabled
with ``FP_ASR_SMOKE=1`` (see :class:`RealAsrIntegrationTests`).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from unittest import mock

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.agent import asr_worker  # noqa: E402
from fp.agent.audio import (  # noqa: E402
    ACCEPT_CONFIDENCE,
    AUDIO_ACTIONS,
    CANONICAL_ACTIONS,
    LOW_CONFIDENCE,
    AudioExtractionError,
    extract_audio,
    map_command_to_action,
    merge_commands,
    normalize_command_text,
    transcribe_commands,
)
from fp.agent.config import AgentConfig  # noqa: E402
from fp.agent.models import AudioCommand  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MOCK_VIDEO = _REPO_ROOT / "data" / "video" / "mock_video.mp4"
_ASR_PYTHON = Path(r"C:\Users\lilia\fp_asr_venv\Scripts\python.exe")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_wav(
    path: Path,
    duration_sec: float = 0.5,
    *,
    sample_rate: int = 16000,
    amplitude: int = 8000,
) -> Path:
    """Write a mono 16-bit PCM WAV tone using only the stdlib ``wave`` module."""
    sample_count = max(1, int(duration_sec * sample_rate))
    samples = array(
        "h",
        (
            int(
                amplitude
                * ((index % 64) / 64.0 - 0.5)
                * 2
            )
            for index in range(sample_count)
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


def _make_config(**overrides: object) -> AgentConfig:
    """Build an AgentConfig with harmless test defaults."""
    values: dict[str, object] = {"asr_model": "tiny.en", "language": "en"}
    values.update(overrides)
    return AgentConfig(**values)


def _completed(
    command: list[str], returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def _fake_extract_audio(video_path: object, out_wav: object, **kwargs: object) -> Path:
    """Stub for ``extract_audio`` writing a small WAV instead of calling ffmpeg."""
    target = Path(out_wav)
    return _write_wav(target, 0.2)


class _FakeWorker:
    """``subprocess.run`` stub emulating the standalone ASR worker."""

    def __init__(
        self,
        payload: object,
        *,
        returncode: int = 0,
        stderr: str = "",
        write_json: bool = True,
        exc: BaseException | None = None,
    ) -> None:
        self.payload = payload
        self.returncode = returncode
        self.stderr = stderr
        self.write_json = write_json
        self.exc = exc
        self.commands: list[list[str]] = []
        self.kwargs: list[dict[str, object]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(command))
        self.kwargs.append(dict(kwargs))
        if self.exc is not None:
            raise self.exc
        if self.write_json:
            out_path = Path(command[command.index("--out") + 1])
            if isinstance(self.payload, str):
                out_path.write_text(self.payload, encoding="utf-8")
            else:
                out_path.write_text(json.dumps(self.payload), encoding="utf-8")
        return _completed(command, self.returncode, "", self.stderr)


def _worker_payload(*segments: tuple[float, float, str], language: str = "en") -> dict:
    return {
        "language": language,
        "segments": [
            {"start": start, "end": end, "text": text} for start, end, text in segments
        ],
    }


# --------------------------------------------------------------------------- #
# ffmpeg audio extraction
# --------------------------------------------------------------------------- #
class ExtractAudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.video = self.tmp / "exam.mp4"
        self.video.write_bytes(b"\x00" * 32)
        self.out_wav = self.tmp / "audio_16k_mono.wav"

    def test_extract_audio_builds_16k_mono_ffmpeg_command(self) -> None:
        captured: dict[str, object] = {}

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            captured["command"] = list(command)
            captured["kwargs"] = dict(kwargs)
            _write_wav(Path(command[-1]), 0.1)
            return _completed(command)

        with mock.patch("fp.agent.audio.subprocess.run", side_effect=fake_run):
            result = extract_audio(
                self.video, self.out_wav, ffmpeg="C:/tools/ffmpeg.exe", timeout=42
            )

        self.assertEqual(result, self.out_wav)
        self.assertTrue(self.out_wav.is_file())
        command = captured["command"]
        self.assertEqual(command[0], "C:/tools/ffmpeg.exe")
        self.assertIn("-vn", command)
        self.assertEqual(command[command.index("-ac") + 1], "1")
        self.assertEqual(command[command.index("-ar") + 1], "16000")
        self.assertEqual(command[command.index("-c:a") + 1], "pcm_s16le")
        self.assertEqual(captured["kwargs"]["timeout"], 42)

    def test_extract_audio_raises_without_ffmpeg(self) -> None:
        environ = {key: value for key, value in os.environ.items() if key != "FP_FFMPEG"}
        with mock.patch.dict(os.environ, environ, clear=True), mock.patch(
            "fp.agent.audio.shutil.which", return_value=None
        ):
            with self.assertRaises(AudioExtractionError) as caught:
                extract_audio(self.video, self.out_wav)
        self.assertIn("ffmpeg", str(caught.exception).lower())

    def test_extract_audio_missing_video(self) -> None:
        with self.assertRaises(AudioExtractionError) as caught:
            extract_audio(self.tmp / "missing.mp4", self.out_wav, ffmpeg="ffmpeg")
        self.assertIn("video not found", str(caught.exception))

    def test_extract_audio_reports_no_audio_track(self) -> None:
        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            return _completed(
                command,
                1,
                "",
                "Output file #0 does not contain any stream",
            )

        with mock.patch("fp.agent.audio.subprocess.run", side_effect=fake_run):
            with self.assertRaises(AudioExtractionError) as caught:
                extract_audio(self.video, self.out_wav, ffmpeg="ffmpeg")
        self.assertIn("no audio track", str(caught.exception))

    def test_extract_audio_timeout(self) -> None:
        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)

        with mock.patch("fp.agent.audio.subprocess.run", side_effect=fake_run):
            with self.assertRaises(AudioExtractionError) as caught:
                extract_audio(self.video, self.out_wav, ffmpeg="ffmpeg", timeout=1)
        self.assertIn("timed out", str(caught.exception))

    def test_extract_audio_empty_output(self) -> None:
        with mock.patch(
            "fp.agent.audio.subprocess.run",
            side_effect=lambda command, **kwargs: _completed(command),
        ):
            with self.assertRaises(AudioExtractionError) as caught:
                extract_audio(self.video, self.out_wav, ffmpeg="ffmpeg")
        self.assertIn("no usable audio", str(caught.exception))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available")
    @unittest.skipUnless(_MOCK_VIDEO.is_file(), "mock video not available")
    def test_extract_audio_real_ffmpeg_16k_mono(self) -> None:
        wav_path = extract_audio(_MOCK_VIDEO, self.tmp / "real_audio.wav")
        with wave.open(str(wav_path), "rb") as handle:
            self.assertEqual(handle.getframerate(), 16000)
            self.assertEqual(handle.getnchannels(), 1)
            self.assertEqual(handle.getsampwidth(), 2)
            self.assertGreater(handle.getnframes(), 16000)


# --------------------------------------------------------------------------- #
# transcribe_commands: worker orchestration, fallbacks, merging
# --------------------------------------------------------------------------- #
class TranscribeCommandsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.video = self.tmp / "exam.mp4"
        self.video.write_bytes(b"\x00" * 32)
        self._env_guard = mock.patch.dict(
            os.environ,
            {"FP_ASR_PYTHON": "", "FP_ASR_TIMEOUT": ""},
            clear=False,
        )
        self._env_guard.start()
        self.addCleanup(self._env_guard.stop)

    def _run(
        self,
        worker: _FakeWorker | None,
        config: AgentConfig,
        *,
        diagnostics: list[str] | None = None,
        timeout: float | None = 30.0,
    ) -> tuple[list[AudioCommand], list[str]]:
        diagnostics = diagnostics if diagnostics is not None else []
        patches = [mock.patch("fp.agent.audio.extract_audio", side_effect=_fake_extract_audio)]
        if worker is not None:
            patches.append(mock.patch("fp.agent.audio.subprocess.run", side_effect=worker))
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            commands = transcribe_commands(
                self.video,
                config,
                diagnostics=diagnostics,
                timeout=timeout,
                work_dir=self.tmp / "work",
            )
        return commands, diagnostics

    def test_subprocess_worker_json_is_mapped_to_commands(self) -> None:
        payload = _worker_payload(
            (1.0, 2.5, "give me a gentle smile please"),
            (4.0, 5.5, "now puff your cheeks"),
        )
        worker = _FakeWorker(payload)
        commands, diagnostics = self._run(
            worker, _make_config(asr_python=sys.executable)
        )

        self.assertEqual(diagnostics, [])
        self.assertEqual(len(commands), 2)
        self.assertEqual([command.action for command in commands], ["gentle_smile", "puff_cheeks"])
        self.assertEqual(commands[0].text, "give me a gentle smile please")
        self.assertEqual(commands[0].source, "asr")
        self.assertGreater(commands[0].confidence, ACCEPT_CONFIDENCE)
        self.assertEqual((commands[0].start_sec, commands[0].end_sec), (1.0, 2.5))

        self.assertEqual(len(worker.commands), 1)
        command = worker.commands[0]
        self.assertEqual(command[0], sys.executable)
        self.assertTrue(command[1].endswith("asr_worker.py"))
        self.assertEqual(command[command.index("--model") + 1], "tiny.en")
        self.assertEqual(command[command.index("--language") + 1], "en")
        self.assertTrue(Path(command[command.index("--audio") + 1]).name.endswith(".wav"))
        self.assertEqual(worker.kwargs[0]["timeout"], 30.0)

    def test_env_asr_python_override(self) -> None:
        worker = _FakeWorker(_worker_payload((0.5, 1.0, "big smile")))
        with mock.patch.dict(
            os.environ,
            {"FP_ASR_PYTHON": sys.executable, "FP_ASR_TIMEOUT": "12"},
            clear=False,
        ):
            diagnostics: list[str] = []
            with mock.patch(
                "fp.agent.audio.extract_audio", side_effect=_fake_extract_audio
            ), mock.patch("fp.agent.audio.subprocess.run", side_effect=worker):
                commands = transcribe_commands(
                    self.video,
                    _make_config(asr_python=""),
                    diagnostics=diagnostics,
                    work_dir=self.tmp / "work",
                )
        self.assertEqual([command.action for command in commands], ["big_smile"])
        self.assertEqual(worker.commands[0][0], sys.executable)
        self.assertEqual(diagnostics, [])
        # FP_ASR_TIMEOUT is the fallback timeout when none is passed explicitly.
        self.assertEqual(worker.kwargs[0]["timeout"], 12.0)

    def test_no_asr_available_returns_empty_with_note(self) -> None:
        worker = _FakeWorker(_worker_payload((0.0, 1.0, "big smile")))
        diagnostics: list[str] = []
        with mock.patch(
            "fp.agent.audio.extract_audio", side_effect=_fake_extract_audio
        ), mock.patch("fp.agent.audio.subprocess.run", worker), mock.patch(
            "fp.agent.audio._faster_whisper_module",
            side_effect=ImportError("No module named 'faster_whisper'"),
        ):
            commands = transcribe_commands(
                self.video,
                _make_config(asr_python=""),
                diagnostics=diagnostics,
                work_dir=self.tmp / "work",
            )
        self.assertEqual(commands, [])
        self.assertEqual(worker.commands, [])
        self.assertTrue(any("ASR unavailable" in note for note in diagnostics))

    def test_in_process_fallback_when_faster_whisper_importable(self) -> None:
        payload = _worker_payload((2.0, 3.0, "close your eyes tightly"))
        worker = _FakeWorker(_worker_payload())
        with mock.patch(
            "fp.agent.audio.extract_audio", side_effect=_fake_extract_audio
        ), mock.patch("fp.agent.audio.subprocess.run", worker), mock.patch(
            "fp.agent.audio._faster_whisper_module", return_value=object()
        ), mock.patch(
            "fp.agent.audio._run_in_process", return_value=payload
        ) as in_process:
            commands = transcribe_commands(
                self.video,
                _make_config(asr_python=""),
                diagnostics=[],
                work_dir=self.tmp / "work",
            )
        self.assertEqual([command.action for command in commands], ["forced_eye_closure"])
        self.assertEqual(worker.commands, [])
        in_process.assert_called_once()

    def test_worker_timeout_is_graceful(self) -> None:
        worker = _FakeWorker(
            {}, exc=subprocess.TimeoutExpired(cmd="asr_worker.py", timeout=5)
        )
        commands, diagnostics = self._run(
            worker, _make_config(asr_python=sys.executable), timeout=5
        )
        self.assertEqual(commands, [])
        self.assertTrue(any("timed out" in note for note in diagnostics))

    def test_worker_crash_is_graceful(self) -> None:
        worker = _FakeWorker({}, returncode=1, stderr="ctranslate2 exploded")
        commands, diagnostics = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands, [])
        self.assertTrue(any("failed (exit code 1)" in note for note in diagnostics))
        self.assertTrue(any("ctranslate2 exploded" in note for note in diagnostics))

    def test_worker_malformed_json_is_graceful(self) -> None:
        worker = _FakeWorker("this is not json")
        commands, diagnostics = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands, [])
        self.assertTrue(any("cannot read ASR worker JSON" in note for note in diagnostics))

    def test_worker_missing_json_is_graceful(self) -> None:
        worker = _FakeWorker({}, write_json=False)
        commands, diagnostics = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands, [])
        self.assertTrue(any("wrote no JSON" in note for note in diagnostics))

    def test_worker_invalid_segments_is_graceful(self) -> None:
        worker = _FakeWorker({"language": "en", "segments": "nope"})
        commands, diagnostics = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands, [])
        self.assertTrue(any("no 'segments' list" in note for note in diagnostics))

    def test_configured_python_missing_falls_back_to_import(self) -> None:
        with mock.patch(
            "fp.agent.audio.extract_audio", side_effect=_fake_extract_audio
        ), mock.patch(
            "fp.agent.audio._faster_whisper_module",
            side_effect=ImportError("No module named 'faster_whisper'"),
        ):
            diagnostics: list[str] = []
            commands = transcribe_commands(
                self.video,
                _make_config(asr_python=str(self.tmp / "missing-python.exe")),
                diagnostics=diagnostics,
                work_dir=self.tmp / "work",
            )
        self.assertEqual(commands, [])
        self.assertTrue(any("interpreter not found" in note for note in diagnostics))

    def test_bare_python_command_is_resolved_through_path(self) -> None:
        worker = _FakeWorker(_worker_payload((0.5, 1.0, "big smile")))
        with mock.patch(
            "fp.agent.audio.extract_audio", side_effect=_fake_extract_audio
        ), mock.patch("fp.agent.audio.subprocess.run", worker), mock.patch(
            "fp.agent.audio.shutil.which", return_value=sys.executable
        ) as which:
            commands = transcribe_commands(
                self.video,
                _make_config(asr_python="fp-fake-python"),
                diagnostics=[],
                work_dir=self.tmp / "work",
            )
        self.assertEqual([command.action for command in commands], ["big_smile"])
        which.assert_called_once_with("fp-fake-python")
        self.assertEqual(worker.commands[0][0], sys.executable)

    def test_missing_audio_track_returns_empty_with_note(self) -> None:
        with mock.patch(
            "fp.agent.audio.extract_audio",
            side_effect=AudioExtractionError("video has no audio track"),
        ):
            diagnostics: list[str] = []
            commands = transcribe_commands(
                self.video,
                _make_config(asr_python=sys.executable),
                diagnostics=diagnostics,
                work_dir=self.tmp / "work",
            )
        self.assertEqual(commands, [])
        self.assertTrue(any("no audio track" in note for note in diagnostics))

    def test_missing_video_returns_empty_with_note(self) -> None:
        diagnostics: list[str] = []
        commands = transcribe_commands(
            self.tmp / "nope.mp4", _make_config(), diagnostics=diagnostics
        )
        self.assertEqual(commands, [])
        self.assertTrue(any("video not found" in note for note in diagnostics))

    def test_no_speech_returns_empty_without_error(self) -> None:
        worker = _FakeWorker(_worker_payload())
        commands, diagnostics = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands, [])
        self.assertEqual(diagnostics, [])

    def test_unmapped_command_kept_for_audit(self) -> None:
        worker = _FakeWorker(_worker_payload((1.0, 2.0, "the weather is nice today")))
        commands, _ = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(len(commands), 1)
        self.assertIsNone(commands[0].action)
        self.assertEqual(commands[0].confidence, 0.0)
        self.assertTrue(commands[0].notes.startswith("unmapped:"))

    def test_low_confidence_mapping_is_noted(self) -> None:
        worker = _FakeWorker(_worker_payload((1.0, 1.5, "blink")))
        commands, _ = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(commands[0].action, "repeated_blinking")
        self.assertLess(commands[0].confidence, LOW_CONFIDENCE)
        self.assertTrue(commands[0].notes.startswith("low-confidence ASR mapping"))

    def test_segment_times_are_clamped_and_ordered(self) -> None:
        worker = _FakeWorker(
            _worker_payload(
                (5.0, 6.0, "big smile"),
                (-2.0, 1.0, "puff your cheeks"),
                (3.0, 2.0, "tense your neck"),
            )
        )
        commands, _ = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual(
            [command.action for command in commands],
            ["puff_cheeks", "platysma", "big_smile"],
        )
        self.assertEqual(commands[0].start_sec, 0.0)
        for command in commands:
            self.assertGreaterEqual(command.start_sec, 0.0)
            self.assertGreaterEqual(command.end_sec, command.start_sec)

    def test_merge_repeated_commands_within_gap(self) -> None:
        worker = _FakeWorker(
            _worker_payload(
                (1.0, 2.0, "big smile"),
                (2.5, 3.5, "big smile"),
                (10.0, 11.0, "puff your cheeks"),
            )
        )
        commands, _ = self._run(worker, _make_config(asr_python=sys.executable))
        self.assertEqual([command.action for command in commands], ["big_smile", "puff_cheeks"])
        self.assertEqual((commands[0].start_sec, commands[0].end_sec), (1.0, 3.5))


class MergeCommandsTests(unittest.TestCase):
    def test_same_action_within_gap_merges(self) -> None:
        commands = [
            AudioCommand(0.0, 1.0, "big smile", "big_smile", 0.8),
            AudioCommand(1.5, 2.5, "big smile", "big_smile", 0.9),
        ]
        merged = merge_commands(commands, gap_sec=2.0)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start_sec, merged[0].end_sec), (0.0, 2.5))
        self.assertEqual(merged[0].confidence, 0.9)

    def test_different_action_or_large_gap_not_merged(self) -> None:
        commands = [
            AudioCommand(0.0, 1.0, "big smile", "big_smile"),
            AudioCommand(1.5, 2.0, "puff your cheeks", "puff_cheeks"),
            AudioCommand(10.0, 11.0, "big smile", "big_smile"),
        ]
        merged = merge_commands(commands, gap_sec=2.0)
        self.assertEqual(len(merged), 3)

    def test_unmapped_commands_not_merged(self) -> None:
        commands = [
            AudioCommand(0.0, 1.0, "hmm", None, 0.0),
            AudioCommand(1.2, 2.0, "hmm again", None, 0.0),
        ]
        self.assertEqual(len(merge_commands(commands)), 2)


# --------------------------------------------------------------------------- #
# command lexicon / mapping
# --------------------------------------------------------------------------- #
class CommandMappingTests(unittest.TestCase):
    #: (transcript, expected action) -- keyword-level matches from the reference.
    MAPPING_CASES: tuple[tuple[str, str], ...] = (
        # raise eyebrows
        ("raise your eyebrows", "raise_eyebrows"),
        ("lift your eyebrows", "raise_eyebrows"),
        ("rays your eyebrows", "raise_eyebrows"),
        ("look surprised", "raise_eyebrows"),
        ("wrinkle your forehead", "raise_eyebrows"),
        # gentle vs forced eye closure
        ("gently close your eyes", "gentle_eye_closure"),
        ("close your eyes softly", "gentle_eye_closure"),
        ("close your eyes and relax", "gentle_eye_closure"),
        ("close your eyes tightly", "forced_eye_closure"),
        ("squeeze your eyes shut", "forced_eye_closure"),
        ("close them as hard as you can", "forced_eye_closure"),
        ("maximal eye closure", "forced_eye_closure"),
        # repeated blinking
        ("blink repeatedly", "repeated_blinking"),
        ("keep blinking", "repeated_blinking"),
        ("blink 3 times", "repeated_blinking"),
        ("blink again", "repeated_blinking"),
        ("open and close your eyes several times", "repeated_blinking"),
        # gentle vs big smile
        ("give me a gentle smile", "gentle_smile"),
        ("small smile", "gentle_smile"),
        ("smile jelly", "gentle_smile"),
        ("big smile", "big_smile"),
        ("show me your teeth", "big_smile"),
        ("bag smile", "big_smile"),
        ("show me your t's", "big_smile"),
        # puff cheeks (including the known failure cases)
        ("puff your cheeks", "puff_cheeks"),
        ("blow out your cheeks", "puff_cheeks"),
        ("fill your cheeks with air", "puff_cheeks"),
        ("scrub your legs", "puff_cheeks"),
        ("pop on your chest", "puff_cheeks"),
        # nose wrinkle
        ("wrinkle your nose", "nose_wrinkle"),
        ("screw up your nose", "nose_wrinkle"),
        ("scrub your nose", "nose_wrinkle"),
        # upper lip (including the known failure case)
        ("raise your upper lip", "raise_upper_lip"),
        ("show your upper teeth", "raise_upper_lip"),
        ("show your octave teeth", "raise_upper_lip"),
        ("snarl", "raise_upper_lip"),
        # lower lip
        ("pull your lower lip down", "depress_lower_lip"),
        ("show me your bottom teeth", "depress_lower_lip"),
        ("louver your bottom lip", "depress_lower_lip"),
        # platysma
        ("tense your neck", "platysma"),
        ("angry neck", "platysma"),
        ("angry next", "platysma"),
        ("plasma", "platysma"),
        ("show me your neck muscles", "platysma"),
        # lip pucker
        ("pucker your lips", "lip_pucker"),
        ("purse your lips", "lip_pucker"),
        ("blow a kiss", "lip_pucker"),
        ("blow a case", "lip_pucker"),
        ("kiss the camera", "lip_pucker"),
        # rest
        ("relax your face", "rest"),
        ("at rest", "rest"),
        ("hold still", "rest"),
        ("don't move", "rest"),
    )

    def test_mapping_table(self) -> None:
        for text, expected in self.MAPPING_CASES:
            with self.subTest(text=text):
                action, confidence, matched = map_command_to_action(text)
                self.assertEqual(action, expected, f"{text!r} -> {action!r}")
                self.assertGreaterEqual(confidence, 0.5, text)
                self.assertLessEqual(confidence, 1.0, text)
                self.assertIsInstance(matched, list)
                self.assertTrue(matched, f"no matched terms for {text!r}")

    def test_all_twelve_expression_actions_are_covered(self) -> None:
        phrases = {
            "raise_eyebrows": "raise your eyebrows",
            "gentle_eye_closure": "close your eyes gently",
            "forced_eye_closure": "squeeze your eyes shut",
            "repeated_blinking": "blink repeatedly",
            "gentle_smile": "smile gently",
            "big_smile": "big smile",
            "puff_cheeks": "puff your cheeks",
            "nose_wrinkle": "wrinkle your nose",
            "raise_upper_lip": "raise your upper lip",
            "depress_lower_lip": "depress your lower lip",
            "platysma": "tense your neck",
            "lip_pucker": "pucker your lips",
        }
        self.assertEqual(set(phrases), set(AUDIO_ACTIONS))
        for expected, text in phrases.items():
            with self.subTest(action=expected):
                self.assertEqual(map_command_to_action(text)[0], expected)

    def test_forced_beats_gentle_eye_closure(self) -> None:
        action, confidence, _ = map_command_to_action("close your eyes gently but tightly")
        self.assertEqual(action, "forced_eye_closure")
        self.assertGreaterEqual(confidence, ACCEPT_CONFIDENCE)

    def test_big_beats_gentle_smile(self) -> None:
        action, confidence, _ = map_command_to_action("a gentle but big smile")
        self.assertEqual(action, "big_smile")
        self.assertGreaterEqual(confidence, ACCEPT_CONFIDENCE)

    def test_known_mishearings_have_high_confidence(self) -> None:
        for text in ("scrub your legs", "pop on your chest", "show your octave teeth"):
            with self.subTest(text=text):
                action, confidence, _ = map_command_to_action(text)
                self.assertIsNotNone(action)
                self.assertGreaterEqual(confidence, 0.9)

    def test_bare_blink_is_low_confidence(self) -> None:
        action, confidence, matched = map_command_to_action("blink")
        self.assertEqual(action, "repeated_blinking")
        self.assertLess(confidence, LOW_CONFIDENCE)
        self.assertTrue(matched)

    def test_bare_eye_closure_is_gentle_but_low_confidence(self) -> None:
        action, confidence, _ = map_command_to_action("close your eyes")
        self.assertEqual(action, "gentle_eye_closure")
        self.assertLess(confidence, LOW_CONFIDENCE)

    def test_bare_smile_is_conservatively_unmapped(self) -> None:
        action, confidence, matched = map_command_to_action("smile")
        self.assertIsNone(action)
        self.assertEqual(confidence, 0.0)
        self.assertTrue(any("ambiguous" in term for term in matched))

    def test_non_commands_are_unmapped(self) -> None:
        for text in (
            "thank you",
            "good job",
            "perfect, well done",
            "wait a moment",
            "the weather is nice today",
            "",
            "   ",
            "12345",
        ):
            with self.subTest(text=text):
                action, confidence, _ = map_command_to_action(text)
                self.assertIsNone(action)
                self.assertEqual(confidence, 0.0)

    def test_confidence_is_bounded(self) -> None:
        for text in ("raise your eyebrows", "blink", "smile", "gibberish words here"):
            action, confidence, matched = map_command_to_action(text)
            self.assertIsInstance(confidence, float)
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 1.0)
            self.assertIsInstance(matched, list)

    def test_normalize_command_text(self) -> None:
        self.assertEqual(
            normalize_command_text("Gently close your eyes, please!"),
            "gently close your eyes",
        )
        self.assertEqual(normalize_command_text("blink three times"), "blink 3 times")
        self.assertEqual(
            normalize_command_text("raise-your_brows/now"), "raise your brows"
        )
        self.assertEqual(normalize_command_text("Thank you, okay"), "")
        self.assertEqual(normalize_command_text(""), "")

    def test_canonical_actions_constant(self) -> None:
        self.assertEqual(len(AUDIO_ACTIONS), 12)
        self.assertEqual(CANONICAL_ACTIONS, ("rest",) + AUDIO_ACTIONS)


# --------------------------------------------------------------------------- #
# standalone worker module
# --------------------------------------------------------------------------- #
class AsrWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_import_without_faster_whisper(self) -> None:
        # The worker module must import in the main environment, where
        # faster-whisper is normally not installed (lazy import inside functions).
        self.assertFalse(hasattr(asr_worker, "WhisperModel"))
        self.assertTrue(callable(asr_worker.transcribe_audio))
        self.assertTrue(callable(asr_worker.main))

    def test_inspect_wav(self) -> None:
        wav_path = _write_wav(self.tmp / "tone.wav", 0.5)
        info = asr_worker.inspect_wav(wav_path)
        self.assertAlmostEqual(info["duration_sec"], 0.5, places=2)
        self.assertEqual(info["sample_rate"], 16000)
        self.assertEqual(info["channels"], 1)
        self.assertEqual(info["sample_width"], 2)

    def test_inspect_wav_errors(self) -> None:
        with self.assertRaises(asr_worker.AsrWorkerError):
            asr_worker.inspect_wav(self.tmp / "missing.wav")
        empty = self.tmp / "empty.wav"
        empty.write_bytes(b"")
        with self.assertRaises(asr_worker.AsrWorkerError):
            asr_worker.inspect_wav(empty)
        bogus = self.tmp / "bogus.wav"
        bogus.write_text("not a wav at all", encoding="utf-8")
        with self.assertRaises(asr_worker.AsrWorkerError):
            asr_worker.inspect_wav(bogus)

    def test_load_wav_returns_mono_float32(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:  # pragma: no cover - numpy is a project dependency
            self.skipTest("numpy not available")
        wav_path = _write_wav(self.tmp / "tone.wav", 0.25)
        samples = asr_worker.load_wav(wav_path)
        self.assertEqual(samples.dtype.name, "float32")
        self.assertEqual(samples.ndim, 1)
        self.assertGreater(samples.size, 0)
        self.assertGreaterEqual(float(samples.min()), -1.0)
        self.assertLessEqual(float(samples.max()), 1.0)

    def test_short_audio_short_circuits_without_model(self) -> None:
        wav_path = _write_wav(self.tmp / "short.wav", 0.01)
        result = asr_worker.transcribe_audio(wav_path, model="tiny.en", language="en")
        self.assertEqual(result, {"language": "en", "segments": []})

    def test_silent_audio_short_circuits_without_model(self) -> None:
        wav_path = _write_wav(self.tmp / "silent.wav", 0.5, amplitude=0)
        result = asr_worker.transcribe_audio(wav_path, model="tiny.en", language="en")
        self.assertEqual(result, {"language": "en", "segments": []})

    def test_write_result_contract(self) -> None:
        out_path = asr_worker.write_result(
            {
                "language": "en",
                "segments": [
                    {"start": 1.0, "end": 2.0, "text": "  big smile  "},
                    {"start": "bad", "end": None, "text": ""},
                ],
            },
            self.tmp / "nested" / "segments.json",
        )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(payload, {"language": "en", "segments": [{"start": 1.0, "end": 2.0, "text": "big smile"}]})
        self.assertFalse(out_path.with_suffix(".json.tmp").exists())

    def test_cli_writes_json_with_patched_transcription(self) -> None:
        wav_path = _write_wav(self.tmp / "tone.wav", 0.5)
        out_path = self.tmp / "out" / "segments.json"
        payload = _worker_payload((1.0, 2.0, "give me a gentle smile"))
        with mock.patch(
            "fp.agent.asr_worker.transcribe_audio", return_value=payload
        ) as transcribe:
            code = asr_worker.main(
                [
                    "--audio",
                    str(wav_path),
                    "--out",
                    str(out_path),
                    "--model",
                    "tiny.en",
                    "--language",
                    "en",
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(out_path.is_file())
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), payload)
        kwargs = transcribe.call_args.kwargs
        self.assertEqual(kwargs["model"], "tiny.en")
        self.assertEqual(kwargs["language"], "en")
        self.assertFalse(kwargs["allow_download"])

    def test_cli_language_auto_maps_to_none(self) -> None:
        wav_path = _write_wav(self.tmp / "tone.wav", 0.5)
        out_path = self.tmp / "segments.json"
        with mock.patch(
            "fp.agent.asr_worker.transcribe_audio",
            return_value={"language": "de", "segments": []},
        ) as transcribe:
            code = asr_worker.main(
                ["--audio", str(wav_path), "--out", str(out_path), "--language", "auto"]
            )
        self.assertEqual(code, 0)
        self.assertIsNone(transcribe.call_args.kwargs["language"])

    def test_cli_error_returns_nonzero_without_json(self) -> None:
        wav_path = _write_wav(self.tmp / "tone.wav", 0.5)
        out_path = self.tmp / "segments.json"
        stderr = io.StringIO()
        with mock.patch(
            "fp.agent.asr_worker.transcribe_audio",
            side_effect=asr_worker.AsrWorkerError("model not cached"),
        ), contextlib.redirect_stderr(stderr):
            code = asr_worker.main(
                ["--audio", str(wav_path), "--out", str(out_path), "--model", "small.en"]
            )
        self.assertEqual(code, 1)
        self.assertFalse(out_path.exists())
        self.assertIn("model not cached", stderr.getvalue())

    def test_failed_worker_result_reports_error(self) -> None:
        # transcribe_audio with a missing file must raise, not silently succeed.
        with self.assertRaises(asr_worker.AsrWorkerError):
            asr_worker.transcribe_audio(self.tmp / "missing.wav")


# --------------------------------------------------------------------------- #
# optional real-model smoke test (manual evidence, not part of the unit run)
# --------------------------------------------------------------------------- #
@unittest.skipUnless(
    os.environ.get("FP_ASR_SMOKE") == "1",
    "set FP_ASR_SMOKE=1 to run the real faster-whisper end-to-end check",
)
class RealAsrIntegrationTests(unittest.TestCase):
    """End-to-end: ffmpeg extraction + tiny.en worker on the mock examination."""

    def test_mock_video_audio_commands(self) -> None:
        if not _MOCK_VIDEO.is_file():
            self.skipTest("mock video not available")
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not available")
        python_exe = os.environ.get("FP_ASR_PYTHON", str(_ASR_PYTHON))
        if not Path(python_exe).is_file():
            self.skipTest(f"ASR interpreter not available: {python_exe}")
        if asr_worker.resolve_model_path("tiny.en") is None:
            self.skipTest("faster-whisper tiny.en model is not cached")
        config = _make_config(asr_python=python_exe, asr_model="tiny.en")
        diagnostics: list[str] = []
        commands = transcribe_commands(
            _MOCK_VIDEO, config, diagnostics=diagnostics, timeout=600
        )
        self.assertEqual(diagnostics, [])
        self.assertTrue(commands, "expected at least one spoken command")
        self.assertTrue(
            any(command.action in AUDIO_ACTIONS for command in commands),
            f"no command mapped to an action: {commands}",
        )
        for command in commands:
            self.assertGreaterEqual(command.start_sec, 0.0)
            self.assertGreaterEqual(command.end_sec, command.start_sec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
