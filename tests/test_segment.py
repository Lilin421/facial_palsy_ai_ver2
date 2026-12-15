"""Tests for T3 — 13-class temporal localisation (``fp.segment``).

Standard library only (``unittest``); no MediaPipe / no network.  The segmenter
is driven with synthetic time series:

* cue frames — ``(time_sec, {"smile": 0.8, ...})`` pairs, i.e. what a landmark
  / expression-cue module would emit;
* motion-only dict frames — ``{"motion_energy": 0.3}``;
* raw image-like frames — small nested lists of luminance values;
* a synthetic WAV file — stdlib ``wave``, only exercises the optional audio
  prior.

Run from the repo root::

    python -m unittest discover -s tests -p "test_segment.py" -v
"""

from __future__ import annotations

import math
import shutil
import sys
import unittest
import uuid
import wave
from array import array
from pathlib import Path

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.core.labels import EXPRESSION_LABELS, LABELS, LABEL_SET  # noqa: E402
from fp.core.models import Segment, VideoMeta  # noqa: E402
from fp.segment import (  # noqa: E402
    SOURCES,
    CUE_NAMES,
    FrameFeatures,
    SegmentationConfig,
    classify_attempt,
    count_peaks,
    detect_segments,
    extract_frame_features,
    finalize_segments,
    load_audio_activity,
    merge_auto_with_manual,
    normalize_segments,
    segment_video,
)

_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"

FPS = 30.0


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def make_meta(**overrides: object) -> VideoMeta:
    values: dict[str, object] = {
        "video_id": "vid-t3",
        "path": "data/videos/vid-t3.mp4",
        "duration_sec": 30.0,
        "fps": FPS,
        "width": 1280,
        "height": 720,
        "has_audio": False,
    }
    values.update(overrides)
    return VideoMeta(**values)  # type: ignore[arg-type]


def cue_frames(
    schedule: list[tuple[float, float, dict[str, object]]],
    duration: float,
    *,
    fps: float = FPS,
) -> list[tuple[float, dict[str, float]]]:
    """Build synthetic cue frames from ``(start, end, cues)`` entries.

    A cue value may be a constant or a callable ``value(t) -> float`` (used for
    the repeated-blink train).
    """
    step = 1.0 / fps
    count = int(math.floor(duration / step + 1e-9)) + 1
    frames: list[tuple[float, dict[str, float]]] = []
    for index in range(count):
        time_sec = index * step
        frame: dict[str, float] = {"face_present": True}
        for start, end, values in schedule:
            if start - 1e-9 <= time_sec <= end + 1e-9:
                for name, value in values.items():
                    if callable(value):
                        frame[name] = float(value(time_sec))
                    else:
                        frame[name] = float(value)  # type: ignore[arg-type]
        frames.append((time_sec, frame))
    return frames


def motion_frames(
    active_ranges: list[tuple[float, float]],
    duration: float,
    *,
    fps: float = 10.0,
    level: float = 0.3,
) -> list[tuple[float, dict[str, float]]]:
    """Motion-only frames (no expression cues): labels must use the order prior."""
    step = 1.0 / fps
    count = int(math.floor(duration / step + 1e-9)) + 1
    frames: list[tuple[float, dict[str, float]]] = []
    for index in range(count):
        time_sec = index * step
        active = any(
            start - 1e-9 <= time_sec <= end + 1e-9 for start, end in active_ranges
        )
        frames.append(
            (
                time_sec,
                {"face_present": True, "motion_energy": level if active else 0.0},
            )
        )
    return frames


def blank_frame(value: int = 128, size: int = 8) -> list[list[int]]:
    return [[value for _ in range(size)] for _ in range(size)]


def pattern_frame(phase: int, size: int = 8) -> list[list[int]]:
    return [
        [(x * 31 + y * 17 + phase * 7) % 200 + 20 for x in range(size)]
        for y in range(size)
    ]


def write_wav(path: Path, segments: list[tuple[float, float]], rate: int = 8000) -> Path:
    """Write a mono 16-bit WAV: ``[(duration_sec, amplitude_0_to_1), ...]``."""
    samples = array("h")
    sample_index = 0
    for duration_sec, amplitude in segments:
        for _ in range(int(duration_sec * rate)):
            if amplitude <= 0.0:
                value = 0.0
            else:
                value = amplitude * math.sin(2.0 * math.pi * 220.0 * sample_index / rate)
            samples.append(int(max(-1.0, min(1.0, value)) * 32767))
            sample_index += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wave_file:
        wave_file.setnchannels(1)
        wave_file.setsampwidth(2)
        wave_file.setframerate(rate)
        wave_file.writeframes(samples.tobytes())
    return path


class SegmentTestCase(unittest.TestCase):
    """Shared assertions for the FR-04/FR-05 output contract."""

    def assert_timeline_contract(
        self,
        segments: list[Segment],
        meta: VideoMeta | None = None,
        *,
        require_sorted: bool = True,
    ) -> None:
        duration = float(meta.duration_sec) if meta is not None else None
        ids: set[str] = set()
        previous_end = -math.inf
        for segment in segments:
            self.assertIn(segment.label, LABEL_SET)
            self.assertIn(segment.source, SOURCES)
            self.assertGreaterEqual(segment.confidence, 0.0)
            self.assertLessEqual(segment.confidence, 1.0)
            self.assertGreaterEqual(segment.quality, 0.0)
            self.assertLessEqual(segment.quality, 1.0)
            self.assertTrue(math.isfinite(segment.start_sec))
            self.assertTrue(math.isfinite(segment.end_sec))
            self.assertGreaterEqual(segment.start_sec, 0.0)
            self.assertGreater(segment.end_sec, segment.start_sec)
            self.assertGreaterEqual(segment.attempt_index, 0)
            self.assertNotIn(segment.segment_id, ids)
            ids.add(segment.segment_id)
            if duration is not None and duration > 0:
                self.assertLessEqual(segment.end_sec, duration + 1e-6)
            if require_sorted:
                self.assertGreaterEqual(
                    segment.start_sec,
                    previous_end - 1e-9,
                    f"segments overlap at {segment.segment_id}",
                )
            previous_end = max(previous_end, segment.end_sec)

        # attempt_index must be 0..n-1 per expression label, chronological.
        counters: dict[str, int] = {}
        for segment in segments:
            if segment.label == "rest":
                self.assertEqual(segment.attempt_index, 0)
                continue
            expected = counters.get(segment.label, 0)
            self.assertEqual(segment.attempt_index, expected)
            counters[segment.label] = expected + 1

    @staticmethod
    def expression_labels(segments: list[Segment]) -> list[str]:
        return [segment.label for segment in segments if segment.label != "rest"]

    @staticmethod
    def rest_segments(segments: list[Segment]) -> list[Segment]:
        return [segment for segment in segments if segment.label == "rest"]


# --------------------------------------------------------------------------- #
# features / classification units
# --------------------------------------------------------------------------- #
class FeatureTests(unittest.TestCase):
    def test_cue_frames_are_sorted_and_motion_is_derived(self) -> None:
        features = extract_frame_features(
            [
                (0.20, {"smile": 0.9}),
                (0.00, {"smile": 0.0}),
                (0.10, {"smile": 1.0}),
            ]
        )
        self.assertEqual([feature.time_sec for feature in features], [0.0, 0.1, 0.2])
        self.assertTrue(all(isinstance(feature, FrameFeatures) for feature in features))
        # An omitted motion_energy is derived from the cue delta (0.0 -> 1.0).
        self.assertGreater(features[1].motion_energy, 0.0)
        self.assertEqual(features[0].motion_energy, 0.0)

    def test_duplicate_timestamps_collapse_and_face_flag_is_kept(self) -> None:
        features = extract_frame_features(
            [
                (0.0, {"smile": 0.1}),
                (0.0, {"smile": 0.8}),
                (0.1, {"smile": 0.8, "face_present": False}),
            ]
        )
        self.assertEqual(len(features), 2)
        self.assertAlmostEqual(features[0].cues["smile"], 0.8)
        self.assertFalse(features[1].face_present)

    def test_image_frames_produce_luminance_features(self) -> None:
        features = extract_frame_features(
            [
                (0.0, blank_frame()),
                (0.1, pattern_frame(1)),
                (0.2, pattern_frame(2)),
            ]
        )
        self.assertEqual(len(features), 3)
        self.assertFalse(features[0].face_present)  # flat frame has no structure
        self.assertTrue(features[1].face_present)
        self.assertGreater(features[1].motion_energy, 0.0)
        self.assertGreater(features[1].deviation_energy, 0.0)
        self.assertIsNotNone(features[1].brightness)

    def test_invalid_frame_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_frame_features([(0.0, {"smile": 0.1}), (0.1,)])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            extract_frame_features([(float("nan"), {"smile": 0.1})])

    def test_count_peaks_and_classify_attempt(self) -> None:
        values = [0.0, 0.9, 0.1, 0.9, 0.1, 0.9, 0.0]
        times = [index * 0.2 for index in range(len(values))]
        self.assertEqual(count_peaks(values, 0.5, times=times, min_gap_sec=0.1), 3)

        self.assertEqual(classify_attempt({}, 0), (None, 0.0))
        label, score = classify_attempt({"smile": 0.8, "teeth": 0.6}, 0)
        self.assertEqual(label, "big_smile")
        self.assertGreater(score, 0.0)
        label, _ = classify_attempt({"eye_closure": 0.9, "cheek_raise": 0.5}, 0)
        self.assertEqual(label, "forced_eye_closure")
        label, _ = classify_attempt({"eye_closure": 0.5}, 0)
        self.assertEqual(label, "gentle_eye_closure")
        label, score = classify_attempt({}, 3)
        self.assertEqual(label, "repeated_blinking")
        self.assertGreaterEqual(score, 0.5)

    def test_cue_names_include_the_documented_actions(self) -> None:
        for cue in (
            "smile",
            "teeth",
            "eye_closure",
            "blink",
            "brow_raise",
            "cheek_puff",
            "nose_wrinkle",
            "upper_lip_raise",
            "lower_lip_depress",
            "neck_tension",
            "lip_pucker",
        ):
            self.assertIn(cue, CUE_NAMES)


# --------------------------------------------------------------------------- #
# automatic detection
# --------------------------------------------------------------------------- #
class DetectionTests(SegmentTestCase):
    def test_empty_and_degenerate_inputs_return_empty_list(self) -> None:
        meta = make_meta(duration_sec=10.0)
        self.assertEqual(segment_video(meta), [])
        self.assertEqual(segment_video(meta, frames=[]), [])
        self.assertEqual(segment_video(meta, frames=[(0.0, {"smile": 0.9})]), [])
        self.assertEqual(
            segment_video(meta, frames=[(0.0, {"smile": 0.9}), (0.0, {"smile": 0.1})]),
            [],
        )
        # frames outside the declared duration are ignored
        self.assertEqual(
            segment_video(meta, frames=[(20.0, {"smile": 0.9}), (21.0, {"smile": 0.9})]),
            [],
        )

    def test_meta_type_is_validated(self) -> None:
        with self.assertRaises(TypeError):
            segment_video("not-a-meta")  # type: ignore[arg-type]

    def test_detects_rest_and_repeated_attempts(self) -> None:
        meta = make_meta(duration_sec=18.0)
        frames = cue_frames(
            [
                (2.0, 4.0, {"brow_raise": 0.9}),
                (5.5, 8.0, {"smile": 0.6}),
                (9.5, 12.0, {"smile": 0.85, "teeth": 0.7}),
                (13.5, 16.0, {"smile": 0.85, "teeth": 0.7}),
            ],
            duration=18.0,
        )
        segments = segment_video(meta, frames)
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(
            self.expression_labels(segments),
            ["raise_eyebrows", "gentle_smile", "big_smile", "big_smile"],
        )
        big_smiles = [seg for seg in segments if seg.label == "big_smile"]
        self.assertEqual([seg.attempt_index for seg in big_smiles], [0, 1])
        self.assertGreaterEqual(len(self.rest_segments(segments)), 3)
        # chronological order, and the video starts/ends with rest
        self.assertEqual(segments[0].label, "rest")
        self.assertEqual(segments[-1].label, "rest")
        self.assertAlmostEqual(segments[0].start_sec, 0.0)

    def test_all_thirteen_labels_are_reachable(self) -> None:
        cues_by_label: dict[str, dict[str, object]] = {
            "raise_eyebrows": {"brow_raise": 0.9},
            "gentle_eye_closure": {"eye_closure": 0.5},
            "forced_eye_closure": {"eye_closure": 0.9, "cheek_raise": 0.5},
            "repeated_blinking": {
                "blink": lambda time_sec: 0.9 if (time_sec % 0.4) < 0.2 else 0.05
            },
            "gentle_smile": {"smile": 0.55},
            "big_smile": {"smile": 0.85, "teeth": 0.7},
            "puff_cheeks": {"cheek_puff": 0.9},
            "nose_wrinkle": {"nose_wrinkle": 0.9},
            "raise_upper_lip": {"upper_lip_raise": 0.9},
            "depress_lower_lip": {"lower_lip_depress": 0.9},
            "platysma": {"neck_tension": 0.9},
            "lip_pucker": {"lip_pucker": 0.9},
        }
        schedule = []
        for index, label in enumerate(EXPRESSION_LABELS):
            start = 1.0 + index * 2.6
            schedule.append((start, start + 1.6, cues_by_label[label]))
        duration = 1.0 + len(EXPRESSION_LABELS) * 2.6 + 0.5
        meta = make_meta(duration_sec=duration)
        frames = cue_frames(schedule, duration=duration)
        segments = segment_video(meta, frames)
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(self.expression_labels(segments), EXPRESSION_LABELS)
        self.assertEqual(set(seg.label for seg in segments), set(LABELS))
        self.assertGreaterEqual(len(self.rest_segments(segments)), 3)

    def test_motion_only_falls_back_to_expected_exam_order(self) -> None:
        fps = 10.0
        duration = 1.0 + len(EXPRESSION_LABELS) * 3.5 + 0.5
        active = [
            (1.5 + index * 3.5, 3.5 + index * 3.5)
            for index in range(len(EXPRESSION_LABELS))
        ]
        frames = motion_frames(active, duration=duration, fps=fps)
        meta = make_meta(duration_sec=duration, fps=fps)
        segments = segment_video(meta, frames)
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(self.expression_labels(segments), EXPRESSION_LABELS)
        for segment in segments:
            if segment.label != "rest":
                # order-prior labels are deliberately low confidence (FR-12)
                self.assertLessEqual(segment.confidence, 0.4)
                self.assertEqual(segment.source, "visual")
        self.assertEqual([seg.attempt_index for seg in segments if seg.label != "rest"],
                         [0] * len(EXPRESSION_LABELS))

    def test_expected_labels_constrain_the_fallback(self) -> None:
        meta = make_meta(duration_sec=9.0)
        frames = motion_frames([(3.0, 5.0)], duration=9.0)
        segments = segment_video(meta, frames, expected_labels=["gentle_smile"])
        self.assert_timeline_contract(segments, meta)
        expression = [seg for seg in segments if seg.label != "rest"]
        self.assertEqual([seg.label for seg in expression], ["gentle_smile"])

    def test_small_movement_is_an_attempt_not_an_absence(self) -> None:
        """Severe palsy: tiny amplitude must still count as one attempt (4.3)."""
        meta = make_meta(duration_sec=8.0)
        frames = cue_frames([(2.5, 4.0, {"eye_closure": 0.06})], duration=8.0)
        segments = segment_video(meta, frames)
        self.assert_timeline_contract(segments, meta)
        attempts = [seg for seg in segments if seg.label != "rest"]
        self.assertEqual(len(attempts), 1)

        guided = segment_video(
            meta, frames, expected_labels=["gentle_eye_closure"]
        )
        self.assert_timeline_contract(guided, meta)
        guided_attempts = [seg for seg in guided if seg.label != "rest"]
        self.assertEqual(len(guided_attempts), 1)
        self.assertEqual(guided_attempts[0].label, "gentle_eye_closure")

    def test_min_attempt_duration_filters_short_bursts(self) -> None:
        meta = make_meta(duration_sec=6.0, fps=10.0)
        frames = motion_frames([(2.0, 2.2)], duration=6.0)
        default_segments = segment_video(meta, frames)
        self.assertEqual(self.expression_labels(default_segments), [])
        self.assertTrue(all(seg.label == "rest" for seg in default_segments))

        config = SegmentationConfig(min_attempt_sec=0.1)
        short_segments = segment_video(meta, frames, config=config)
        self.assert_timeline_contract(short_segments, meta)
        self.assertEqual(len(self.expression_labels(short_segments)), 1)

    def test_raw_image_frames_are_supported(self) -> None:
        fps = 10.0
        frames = []
        for index in range(61):
            time_sec = index / fps
            if 2.0 <= time_sec <= 4.0:
                frame = pattern_frame(index)
            else:
                frame = blank_frame()
            frames.append((time_sec, frame))
        meta = make_meta(duration_sec=6.0, fps=fps)
        segments = segment_video(meta, frames)
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(len(self.expression_labels(segments)), 1)
        self.assertGreaterEqual(len(self.rest_segments(segments)), 2)

    def test_unsorted_and_duplicate_frames_are_normalised(self) -> None:
        meta = make_meta(duration_sec=10.0)
        frames = cue_frames([(2.0, 4.0, {"smile": 0.8})], duration=10.0)
        shuffled = list(reversed(frames)) + [frames[0], frames[0]]
        segments = segment_video(meta, shuffled)
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(self.expression_labels(segments), ["gentle_smile"])

    def test_zero_duration_meta_uses_frame_times(self) -> None:
        meta = make_meta(duration_sec=0.0)
        frames = cue_frames([(2.0, 4.0, {"smile": 0.8})], duration=6.0)
        segments = segment_video(meta, frames)
        self.assertGreater(len(segments), 0)
        self.assertLessEqual(segments[-1].end_sec, 6.0 + 2.0 / FPS)
        self.assertEqual(self.expression_labels(segments), ["gentle_smile"])

    def test_detection_is_deterministic(self) -> None:
        meta = make_meta(duration_sec=12.0)
        frames = cue_frames([(2.0, 4.0, {"smile": 0.8})], duration=12.0)
        first = segment_video(meta, frames)
        second = segment_video(meta, frames)
        self.assertEqual(
            [segment.to_dict() for segment in first],
            [segment.to_dict() for segment in second],
        )

    def test_detect_segments_is_exported_and_works_directly(self) -> None:
        meta = make_meta(duration_sec=8.0)
        frames = cue_frames([(2.0, 4.0, {"brow_raise": 0.9})], duration=8.0)
        segments = detect_segments(meta, frames)
        self.assert_timeline_contract(segments, meta)
        self.assertIn("raise_eyebrows", [seg.label for seg in segments])


# --------------------------------------------------------------------------- #
# manual segments
# --------------------------------------------------------------------------- #
class ManualSegmentTests(SegmentTestCase):
    def test_normalize_fixes_order_reversed_ranges_and_overlaps(self) -> None:
        segments = normalize_segments(
            [
                {"label": "rest", "start_sec": 10.0, "end_sec": 8.0},  # reversed
                {"label": "big_smile", "start_sec": 2.0, "end_sec": 5.0},
                {"label": "big_smile", "start_sec": 4.0, "end_sec": 7.0},  # merge
                {"label": "gentle_smile", "start_sec": 6.0, "end_sec": 9.0},  # trim
                {"label": "rest", "start_sec": -1.0, "end_sec": 1.0},  # clamp
            ],
            duration_sec=12.0,
        )
        self.assert_timeline_contract(segments, make_meta(duration_sec=12.0))
        self.assertEqual(
            [(seg.label, round(seg.start_sec, 3), round(seg.end_sec, 3)) for seg in segments],
            [
                ("rest", 0.0, 1.0),
                ("big_smile", 2.0, 7.0),
                ("gentle_smile", 7.0, 9.0),
                ("rest", 9.0, 10.0),
            ],
        )
        self.assertTrue(all(seg.source == "manual" for seg in segments))

    def test_normalize_accepts_tuple_form_and_recomputes_attempts(self) -> None:
        segments = normalize_segments(
            [
                ("rest", 0.0, 2.0),
                ("big_smile", 2.0, 4.0, 0.5, "visual"),
                ("big_smile", 5.0, 6.0, 0.7),
            ],
            duration_sec=10.0,
        )
        big_smiles = [seg for seg in segments if seg.label == "big_smile"]
        self.assertEqual([seg.attempt_index for seg in big_smiles], [0, 1])
        self.assertEqual(big_smiles[0].source, "visual")
        self.assertEqual(big_smiles[1].source, "manual")
        self.assertAlmostEqual(big_smiles[1].confidence, 0.7)

    def test_invalid_manual_labels_and_ranges_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_segments([{"label": "smile", "start_sec": 0.0, "end_sec": 1.0}])
        with self.assertRaises(ValueError):
            normalize_segments([("smile", 0.0, 1.0)])
        with self.assertRaises(ValueError):
            normalize_segments([("rest", float("nan"), 1.0)])
        with self.assertRaises(TypeError):
            normalize_segments([object()])
        with self.assertRaises(TypeError):
            normalize_segments([("rest", 1.0)])

    def test_manual_only_segmentation_without_frames(self) -> None:
        meta = make_meta(duration_sec=10.0)
        segments = segment_video(
            meta,
            frames=None,
            manual_segments=[
                {"label": "rest", "start_sec": 0.0, "end_sec": 2.0},
                {"label": "big_smile", "start_sec": 2.0, "end_sec": 5.0},
                {"label": "rest", "start_sec": 5.0, "end_sec": 10.0},
            ],
        )
        self.assert_timeline_contract(segments, meta)
        self.assertEqual(
            [seg.label for seg in segments], ["rest", "big_smile", "rest"]
        )
        self.assertTrue(all(seg.source == "manual" for seg in segments))

    def test_manual_segments_override_automatic_detection(self) -> None:
        meta = make_meta(duration_sec=6.0)
        frames = cue_frames(
            [(2.0, 4.0, {"smile": 0.85, "teeth": 0.7})], duration=6.0
        )
        segments = segment_video(
            meta,
            frames,
            manual_segments=[{"label": "rest", "start_sec": 0.0, "end_sec": 6.0}],
        )
        self.assert_timeline_contract(segments, meta)
        self.assertEqual([seg.label for seg in segments], ["rest"])
        self.assertGreater(segments[0].end_sec - segments[0].start_sec, 5.9)

    def test_auto_detection_fills_uncovered_manual_time(self) -> None:
        meta = make_meta(duration_sec=6.0)
        frames = cue_frames(
            [(2.0, 4.0, {"smile": 0.85, "teeth": 0.7})], duration=6.0
        )
        segments = segment_video(
            meta,
            frames,
            manual_segments=[{"label": "rest", "start_sec": 0.0, "end_sec": 1.0}],
        )
        self.assert_timeline_contract(segments, meta)
        labels = [seg.label for seg in segments]
        self.assertIn("big_smile", labels)
        manual = segments[0]
        self.assertEqual(manual.label, "rest")
        self.assertEqual(manual.source, "manual")
        auto_big_smile = [seg for seg in segments if seg.label == "big_smile"][0]
        self.assertEqual(auto_big_smile.source, "fusion")

    def test_merge_auto_with_manual_helper(self) -> None:
        manual = normalize_segments([("rest", 0.0, 1.0)], duration_sec=6.0)
        auto = [
            Segment(
                segment_id="",
                label="big_smile",
                start_sec=2.0,
                end_sec=4.0,
                confidence=0.8,
                source="visual",
            )
        ]
        merged = merge_auto_with_manual(manual, auto, duration_sec=6.0)
        self.assert_timeline_contract(merged, make_meta(duration_sec=6.0))
        self.assertEqual([seg.label for seg in merged], ["rest", "big_smile"])


# --------------------------------------------------------------------------- #
# audio prior
# --------------------------------------------------------------------------- #
class AudioPriorTests(SegmentTestCase):
    def setUp(self) -> None:
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = _TMP_ROOT / uuid.uuid4().hex
        self.workdir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def test_load_audio_activity_reads_wav(self) -> None:
        path = write_wav(self.workdir / "audio.wav", [(2.0, 0.0), (2.0, 0.8)])
        activity = load_audio_activity(path)
        self.assertIsNotNone(activity)
        assert activity is not None
        self.assertAlmostEqual(activity.duration_sec, 4.0, places=2)
        self.assertAlmostEqual(activity.level_in(0.0, 1.0), 0.0)
        self.assertGreater(activity.level_in(2.5, 3.5), 0.5)
        self.assertEqual(activity.level_in(10.0, 11.0), None)

    def test_missing_or_non_wav_audio_is_ignored(self) -> None:
        self.assertIsNone(load_audio_activity(None))
        self.assertIsNone(load_audio_activity(self.workdir / "missing.wav"))

    def test_audio_marks_fusion_source_and_never_breaks_segmentation(self) -> None:
        meta = make_meta(duration_sec=4.0)
        frames = cue_frames(
            [(2.0, 3.5, {"smile": 0.85, "teeth": 0.7})], duration=4.0
        )
        wav = write_wav(self.workdir / "exam.wav", [(2.0, 0.0), (2.0, 0.8)])
        segments = segment_video(meta, frames, audio_path=str(wav))
        self.assert_timeline_contract(segments, meta)
        self.assertIn("fusion", {seg.source for seg in segments})
        self.assertIn("big_smile", [seg.label for seg in segments])

        # A missing audio file must degrade to visual-only, not raise.
        fallback = segment_video(
            meta, frames, audio_path=str(self.workdir / "missing.wav")
        )
        self.assert_timeline_contract(fallback, meta)
        self.assertTrue(all(seg.source == "visual" for seg in fallback))

    def test_rest_confidence_drops_with_speech_like_audio(self) -> None:
        meta = make_meta(duration_sec=6.0)
        frames = cue_frames(
            [(3.0, 4.5, {"brow_raise": 0.9})], duration=6.0
        )
        quiet = segment_video(meta, frames)
        quiet_rest = self.rest_segments(quiet)[0]
        loud = segment_video(
            meta,
            frames,
            audio_path=str(write_wav(self.workdir / "loud.wav", [(6.0, 0.9)])),
        )
        loud_rest = self.rest_segments(loud)[0]
        self.assertLessEqual(loud_rest.confidence, quiet_rest.confidence)
        self.assert_timeline_contract(loud, meta)


# --------------------------------------------------------------------------- #
# postprocess invariants
# --------------------------------------------------------------------------- #
class FinalizeTests(SegmentTestCase):
    def test_finalize_sorts_trims_and_recomputes_attempts(self) -> None:
        segments = finalize_segments(
            [
                Segment("", "big_smile", 5.0, 7.0, 0.8, "visual"),
                Segment("", "rest", 0.0, 3.0, 0.9, "visual"),
                Segment("", "big_smile", 6.0, 9.0, 0.7, "visual"),  # overlaps
                Segment("", "rest", 9.0, 12.0, 0.9, "visual"),
            ],
            duration_sec=10.0,
        )
        self.assert_timeline_contract(segments, make_meta(duration_sec=10.0))
        self.assertEqual(
            [(seg.label, seg.attempt_index) for seg in segments],
            [("rest", 0), ("big_smile", 0), ("big_smile", 1), ("rest", 0)],
        )
        self.assertEqual(segments[1].start_sec, 5.0)
        self.assertAlmostEqual(segments[2].start_sec, 7.0)

    def test_finalize_rejects_unknown_labels(self) -> None:
        with self.assertRaises(ValueError):
            finalize_segments([Segment("", "smile", 0.0, 1.0, 0.9, "visual")])

    def test_finalize_clamps_confidence_and_source(self) -> None:
        segments = finalize_segments(
            [Segment("", "big_smile", 0.0, 1.0, 1.7, "bogus", quality=-2.0)]
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].confidence, 1.0)
        self.assertEqual(segments[0].quality, 0.0)
        self.assertEqual(segments[0].source, "visual")


if __name__ == "__main__":
    unittest.main(verbosity=2)
