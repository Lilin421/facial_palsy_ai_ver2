"""Tests for T4 — face geometry measurements and evidence bundles.

Standard library ``unittest`` only (pytest is not installed in this
environment). Run from the repo root:

    python -m unittest discover -s tests -p "test_measure.py" -v

Coverage
--------
* pure geometry on synthetic 478-point meshes and simplified named point sets
  (no real face detection involved);
* evidence generation on a synthetic video with an injected fake landmarker
  (keyframe / overlay files must actually exist and decode);
* graceful degradation: no face, detector exceptions, invalid landmarks, no
  landmarker configured, missing/unreadable video, degenerate segments.

Scratch files are written below ``tests/_tmp_artifacts`` (workspace-local)
because the restricted Windows sandbox does not allow writes to system TEMP.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

# Make ``src/`` importable without requiring an editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fp.core.models import Measurement, Segment  # noqa: E402
from fp.measure import (  # noqa: E402
    FACE_MESH_INDICES,
    FaceLandmarks,
    FunctionLandmarker,
    LandmarkResult,
    MediaPipeFaceLandmarker,
    NullLandmarker,
    build_face_landmarks,
    draw_overlay,
    eyebrow_height,
    face_measurements,
    inner_canthal_distance,
    interpupillary_distance,
    measure_segments,
    measurement_map,
    mouth_corner_offset,
    nasolabial_fold_depth,
    normalization_scale,
    palpebral_fissure,
    resolve_landmarker,
)
from fp.measure.overlay import measurement_summary_lines  # noqa: E402

_TMP_ROOT = Path(__file__).resolve().parent / "_tmp_artifacts"
_VIDEO_SIZE = (320, 240)
_VIDEO_FPS = 25.0
_VIDEO_FRAMES = 75


# --------------------------------------------------------------------------- #
# synthetic landmarks / video helpers
# --------------------------------------------------------------------------- #
def _put(mesh: np.ndarray, name: str, x: float, y: float) -> None:
    mesh[FACE_MESH_INDICES[name]] = (x, y)


def make_mesh(*, smile: float = 0.0, scale: float = 1.0, with_iris: bool = True) -> np.ndarray:
    """Return a synthetic 478-point FaceMesh laid out like a neutral face.

    Neutral geometry (pixels): eyes at y=100 (IPD=100, inner canthal=40),
    brows at y=70, mouth corners at (130, 170) / (190, 170).  ``smile`` moves
    the corners outward and up; ``scale`` multiplies every coordinate.
    """
    mesh = np.zeros((478, 2), dtype=float)
    _put(mesh, "eye_left_outer", 80, 100)
    _put(mesh, "eye_left_inner", 140, 100)
    _put(mesh, "eye_left_upper", 110, 94)
    _put(mesh, "eye_left_lower", 110, 106)
    _put(mesh, "eye_right_inner", 180, 100)
    _put(mesh, "eye_right_outer", 240, 100)
    _put(mesh, "eye_right_upper", 210, 94)
    _put(mesh, "eye_right_lower", 210, 106)
    if with_iris:
        _put(mesh, "iris_left_center", 110, 100)
        _put(mesh, "iris_right_center", 210, 100)
    _put(mesh, "brow_left", 110, 70)
    _put(mesh, "brow_right", 210, 70)
    _put(mesh, "mouth_left_corner", 130 - 10 * smile, 170 - 6 * smile)
    _put(mesh, "mouth_right_corner", 190 + 10 * smile, 170 - 6 * smile)
    _put(mesh, "mouth_upper", 160, 165)
    _put(mesh, "mouth_lower", 160, 178)
    _put(mesh, "nose_tip", 160, 140)
    _put(mesh, "nose_left_ala", 145, 145)
    _put(mesh, "nose_right_ala", 175, 145)
    _put(mesh, "cheek_left", 135, 155)
    _put(mesh, "cheek_right", 185, 155)
    _put(mesh, "chin", 160, 210)
    return mesh * scale


def make_named_points(*, smile: float = 0.0) -> dict[str, tuple[float, float]]:
    """Simplified named point set (same names, no full 478-point array)."""
    mesh = make_mesh(smile=smile)
    return {
        name: (float(mesh[index][0]), float(mesh[index][1]))
        for name, index in FACE_MESH_INDICES.items()
        if index < 478
    }


def write_synthetic_video(path: Path) -> None:
    """Write a small moving-content mp4 used as the T4 test input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        _VIDEO_FPS,
        _VIDEO_SIZE,
    )
    if not writer.isOpened():  # pragma: no cover - environment guard
        raise RuntimeError("cv2.VideoWriter could not be opened for the test video")
    width, height = _VIDEO_SIZE
    try:
        for index in range(_VIDEO_FRAMES):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            centre = 30 + index * 3
            cv2.circle(frame, (centre, 120), 25, (200, 200, 200), -1)
            cv2.rectangle(frame, (80, 80), (240, 200), (90, 90, 90), 1)
            writer.write(frame)
    finally:
        writer.release()


def decode_image(path: str | Path) -> np.ndarray:
    """Unicode-safe image decode (``cv2.imread`` fails on non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise AssertionError(f"could not decode image: {path}")
    return image


def synthetic_bgr_frame() -> np.ndarray:
    frame = np.full((_VIDEO_SIZE[1], _VIDEO_SIZE[0], 3), 60, dtype=np.uint8)
    cv2.rectangle(frame, (80, 80), (240, 200), (120, 120, 120), 1)
    return frame


def _segments() -> list[Segment]:
    return [
        Segment(
            segment_id="seg-rest-0",
            label="rest",
            start_sec=0.2,
            end_sec=0.8,
            confidence=0.95,
            source="visual",
        ),
        Segment(
            segment_id="seg-big_smile-1",
            label="big_smile",
            start_sec=1.0,
            end_sec=2.2,
            confidence=0.9,
            source="fusion",
            attempt_index=1,
            quality=0.85,
        ),
    ]


class WorkspaceScratchTest(unittest.TestCase):
    """Base test case providing a writable workspace-local scratch dir."""

    workdir: Path

    def setUp(self) -> None:
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workdir = _TMP_ROOT / f"t4-{uuid.uuid4().hex}"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# geometry: landmark containers
# --------------------------------------------------------------------------- #
class LandmarkContainerTests(unittest.TestCase):
    def test_build_from_478_mesh(self) -> None:
        mesh = make_mesh()
        face = build_face_landmarks(mesh)
        self.assertIsInstance(face, FaceLandmarks)
        self.assertEqual(face.source, "mesh")
        self.assertIsNotNone(face.raw)
        self.assertTrue(face.has("eye_left_outer", "mouth_right_corner", "nose_tip"))
        np.testing.assert_allclose(face.get("brow_left"), [110.0, 70.0])

    def test_build_from_468_mesh_without_iris(self) -> None:
        mesh = make_mesh(with_iris=False)[:468]
        face = build_face_landmarks(mesh)
        self.assertIsNotNone(face)
        self.assertFalse(face.has("iris_left_center"))
        # Falls back to the mean of the four eye-lid corners.
        self.assertAlmostEqual(interpupillary_distance(face), 100.0)

    def test_build_from_simplified_named_mapping(self) -> None:
        face = build_face_landmarks(make_named_points())
        self.assertIsNotNone(face)
        self.assertEqual(face.source, "named")
        self.assertIsNone(face.raw)
        self.assertAlmostEqual(interpupillary_distance(face), 100.0)

    def test_build_returns_none_for_none_input(self) -> None:
        self.assertIsNone(build_face_landmarks(None))

    def test_build_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_face_landmarks({})  # empty mapping
        with self.assertRaises(ValueError):
            build_face_landmarks(np.zeros((10, 2)))  # too few mesh points
        with self.assertRaises(ValueError):
            build_face_landmarks(np.zeros(478))  # wrong shape

    def test_get_and_has_handle_missing_points(self) -> None:
        face = build_face_landmarks(make_named_points())
        self.assertIsNone(face.get("does_not_exist"))
        self.assertFalse(face.has("does_not_exist"))


# --------------------------------------------------------------------------- #
# geometry: normalisation
# --------------------------------------------------------------------------- #
class NormalizationTests(unittest.TestCase):
    def test_distances_and_scale(self) -> None:
        mesh = make_mesh()
        self.assertAlmostEqual(interpupillary_distance(mesh), 100.0)
        self.assertAlmostEqual(inner_canthal_distance(mesh), 40.0)
        self.assertEqual(normalization_scale(mesh), (100.0, "interpupillary"))

    def test_explicit_methods(self) -> None:
        mesh = make_mesh()
        self.assertEqual(
            normalization_scale(mesh, method="inner_canthal"), (40.0, "inner_canthal")
        )
        self.assertEqual(
            normalization_scale(mesh, method="interpupillary"), (100.0, "interpupillary")
        )
        with self.assertRaises(ValueError):
            normalization_scale(mesh, method="nose")

    def test_auto_falls_back_to_inner_canthals(self) -> None:
        # Only the inner canthi are available -> IPD cannot be computed and the
        # inner-canthal distance is used as normalisation scale.
        points = {
            "eye_left_inner": (140.0, 100.0),
            "eye_right_inner": (180.0, 100.0),
            "brow_left": (110.0, 70.0),
            "brow_right": (210.0, 70.0),
            "mouth_left_corner": (130.0, 170.0),
            "mouth_right_corner": (190.0, 170.0),
            "nose_tip": (160.0, 140.0),
            "nose_left_ala": (145.0, 145.0),
            "nose_right_ala": (175.0, 145.0),
            "cheek_left": (135.0, 155.0),
            "cheek_right": (185.0, 155.0),
        }
        face = build_face_landmarks(points)
        self.assertIsNotNone(face)
        self.assertIsNone(interpupillary_distance(face))
        self.assertAlmostEqual(inner_canthal_distance(face), 40.0)
        self.assertEqual(
            normalization_scale(face), (40.0, "inner_canthal")
        )

    def test_degenerate_scale_is_none(self) -> None:
        flat = np.zeros((478, 2), dtype=float)
        flat[:] = 5.0
        scale, basis = normalization_scale(flat)
        self.assertIsNone(scale)
        self.assertEqual(basis, "none")

    def test_scale_invariance(self) -> None:
        base = measurement_map(face_measurements(make_mesh()))
        doubled = measurement_map(face_measurements(make_mesh(scale=2.0)))
        for name in (
            "eyebrow_height_left",
            "eyebrow_height_delta",
            "palpebral_width_right",
            "palpebral_height_left",
            "mouth_corner_excursion_left",
            "mouth_corner_lift_right",
            "nasolabial_fold_left",
        ):
            self.assertAlmostEqual(base[name], doubled[name], places=9)


# --------------------------------------------------------------------------- #
# geometry: individual features
# --------------------------------------------------------------------------- #
class FeatureGeometryTests(unittest.TestCase):
    def test_symmetric_face_has_zero_deltas(self) -> None:
        mesh = make_mesh()
        self.assertAlmostEqual(eyebrow_height(mesh, "left", 100.0), 0.3)
        self.assertAlmostEqual(eyebrow_height(mesh, "right", 100.0), 0.3)
        table = measurement_map(face_measurements(mesh))
        for name in (
            "eyebrow_height_delta",
            "palpebral_width_delta",
            "palpebral_height_delta",
            "mouth_corner_excursion_delta",
            "mouth_corner_lift_delta",
            "nasolabial_fold_delta",
        ):
            self.assertAlmostEqual(table[name], 0.0, places=9)

    def test_asymmetric_raised_brow(self) -> None:
        mesh = make_mesh()
        _put(mesh, "brow_left", 110, 60)  # raise the left brow by 10 px
        table = measurement_map(face_measurements(mesh))
        self.assertAlmostEqual(table["eyebrow_height_left"], 0.4)
        self.assertAlmostEqual(table["eyebrow_height_right"], 0.3)
        self.assertAlmostEqual(table["eyebrow_height_delta"], 0.1)
        self.assertGreater(table["eyebrow_height_delta"], 0.0)

    def test_palpebral_fissure_width_and_height(self) -> None:
        mesh = make_mesh()
        width, height = palpebral_fissure(mesh, "left", 100.0)
        self.assertAlmostEqual(width, 0.6)
        self.assertAlmostEqual(height, 0.12)
        # Closed lid -> fissure height collapses to ~0.
        _put(mesh, "eye_left_upper", 110, 100)
        _put(mesh, "eye_left_lower", 110, 100)
        _, closed_height = palpebral_fissure(mesh, "left", 100.0)
        self.assertAlmostEqual(closed_height, 0.0)
        table = measurement_map(face_measurements(mesh))
        self.assertLess(table["palpebral_height_delta"], 0.0)  # left closed

    def test_mouth_corner_excursion_and_lift(self) -> None:
        mesh = make_mesh()
        horizontal, lift = mouth_corner_offset(mesh, "left", 100.0)
        self.assertAlmostEqual(horizontal, 0.3)
        self.assertAlmostEqual(lift, -0.7)
        smile_table = measurement_map(face_measurements(make_mesh(smile=1.0)))
        rest_table = measurement_map(face_measurements(make_mesh()))
        self.assertGreater(
            smile_table["mouth_corner_excursion_left"],
            rest_table["mouth_corner_excursion_left"],
        )
        self.assertGreater(
            smile_table["mouth_corner_lift_left"],
            rest_table["mouth_corner_lift_left"],
        )

    def test_nasolabial_fold_proxy(self) -> None:
        mesh = make_mesh()
        depth = nasolabial_fold_depth(mesh, "left", 100.0)
        self.assertIsNotNone(depth)
        self.assertGreater(depth, 0.0)
        # Move the cheek landmark farther off the ala -> corner line.
        _put(mesh, "cheek_left", 125, 155)
        deeper = nasolabial_fold_depth(mesh, "left", 100.0)
        self.assertGreater(deeper, depth)

    def test_missing_landmarks_produce_none_with_zero_quality(self) -> None:
        points = make_named_points()
        del points["brow_left"]
        table = face_measurements(points)
        by_name = {measurement.name: measurement for measurement in table}
        self.assertIsNone(by_name["eyebrow_height_left"].value)
        self.assertEqual(by_name["eyebrow_height_left"].quality, 0.0)
        self.assertIsNone(by_name["eyebrow_height_delta"].value)
        # Unrelated features are still measured.
        self.assertIsNotNone(by_name["palpebral_width_left"].value)

    def test_missing_mouth_corner(self) -> None:
        points = make_named_points()
        del points["mouth_right_corner"]
        table = measurement_map(face_measurements(points))
        self.assertIsNone(table["mouth_corner_excursion_right"])
        self.assertIsNone(table["mouth_corner_excursion_delta"])
        self.assertIsNotNone(table["mouth_corner_excursion_left"])

    def test_invalid_side_raises(self) -> None:
        mesh = make_mesh()
        with self.assertRaises(ValueError):
            eyebrow_height(mesh, "middle", 100.0)
        with self.assertRaises(ValueError):
            palpebral_fissure(mesh, "middle", 100.0)
        with self.assertRaises(ValueError):
            mouth_corner_offset(mesh, "middle", 100.0)

    def test_non_finite_points_are_dropped(self) -> None:
        points = make_named_points()
        points["brow_left"] = (float("nan"), 70.0)
        face = build_face_landmarks(points)
        self.assertIsNotNone(face)
        self.assertIsNone(face.get("brow_left"))
        self.assertIsNone(measurement_map(face_measurements(points))["eyebrow_height_left"])

    def test_no_landmarks_raises(self) -> None:
        with self.assertRaises(ValueError):
            face_measurements(None)
        with self.assertRaises(ValueError):
            interpupillary_distance(None)


# --------------------------------------------------------------------------- #
# geometry: measurement table contract
# --------------------------------------------------------------------------- #
class MeasurementTableTests(unittest.TestCase):
    EXPECTED_FEATURES = (
        "eyebrow_height",
        "palpebral_width",
        "palpebral_height",
        "mouth_corner_excursion",
        "mouth_corner_lift",
        "nasolabial_fold",
    )

    def test_table_names_units_and_sides(self) -> None:
        table = face_measurements(make_mesh())
        names = {measurement.name for measurement in table}
        for feature in self.EXPECTED_FEATURES:
            for suffix in ("_left", "_right", "_delta"):
                self.assertIn(f"{feature}{suffix}", names)
        for name in ("interpupillary_distance_px", "inner_canthal_distance_px"):
            self.assertIn(name, names)
        by_name = {measurement.name: measurement for measurement in table}
        self.assertEqual(by_name["eyebrow_height_left"].unit, "ratio")
        self.assertEqual(by_name["eyebrow_height_left"].side, "left")
        self.assertEqual(by_name["eyebrow_height_delta"].side, "bilateral")
        self.assertEqual(by_name["interpupillary_distance_px"].unit, "px")
        self.assertEqual(len(table), len(names))  # no duplicate names

    def test_quality_is_propagated(self) -> None:
        table = face_measurements(make_mesh(), quality=0.5)
        by_name = {measurement.name: measurement for measurement in table}
        self.assertAlmostEqual(by_name["eyebrow_height_left"].quality, 0.5)
        self.assertAlmostEqual(by_name["palpebral_width_right"].quality, 0.5)
        self.assertAlmostEqual(
            by_name["interpupillary_distance_px"].quality, 0.5
        )

    def test_degenerate_scale_makes_normalised_values_none(self) -> None:
        flat = np.zeros((478, 2))
        flat[:] = 7.0
        table = face_measurements(flat)
        by_name = {measurement.name: measurement for measurement in table}
        self.assertIsNone(by_name["normalization_scale"].value)
        self.assertIsNone(by_name["eyebrow_height_left"].value)
        self.assertEqual(by_name["normalization_scale"].quality, 0.0)
        self.assertEqual(by_name["eyebrow_height_left"].quality, 0.0)

    def test_measurement_map_helper(self) -> None:
        mapping = measurement_map(face_measurements(make_mesh()))
        self.assertIsInstance(mapping, dict)
        self.assertAlmostEqual(mapping["eyebrow_height_left"], 0.3)
        self.assertIn("nasolabial_fold_delta", mapping)

    def test_evidence_measurements_are_json_serialisable(self) -> None:
        from fp.core.jsonio import to_jsonable

        table = face_measurements(make_mesh(), quality=0.9)
        payload = to_jsonable(table)
        json.dumps(payload)  # must not raise
        self.assertEqual(payload[0]["name"], "interpupillary_distance_px")


# --------------------------------------------------------------------------- #
# landmark backends
# --------------------------------------------------------------------------- #
class LandmarkBackendTests(unittest.TestCase):
    def test_function_landmarker_array(self) -> None:
        landmarker = FunctionLandmarker(lambda frame: make_mesh())
        result = landmarker.detect(synthetic_bgr_frame())
        self.assertEqual(result.points.shape, (478, 2))
        self.assertAlmostEqual(result.quality, 1.0)

    def test_function_landmarker_none_and_mapping(self) -> None:
        self.assertFalse(FunctionLandmarker(lambda frame: None).detect(synthetic_bgr_frame()).has_face)
        mapping = FunctionLandmarker(
            lambda frame: make_named_points(), backend="custom"
        ).detect(synthetic_bgr_frame())
        self.assertTrue(mapping.has_face)
        self.assertEqual(mapping.backend, "custom")

    def test_function_landmarker_result_passthrough(self) -> None:
        landmarker = FunctionLandmarker(
            lambda frame: LandmarkResult(make_mesh(), 0.7, "fake", "ok")
        )
        result = landmarker.detect(synthetic_bgr_frame())
        self.assertEqual(result.backend, "fake")
        self.assertAlmostEqual(result.quality, 0.7)

    def test_function_landmarker_rejects_bad_shape(self) -> None:
        with self.assertRaises(ValueError):
            FunctionLandmarker(lambda frame: np.zeros((10,))).detect(
                synthetic_bgr_frame()
            )

    def test_null_landmarker(self) -> None:
        result = NullLandmarker().detect(synthetic_bgr_frame())
        self.assertIsNone(result.points)
        self.assertFalse(result.has_face)
        self.assertEqual(result.quality, 0.0)

    def test_mediapipe_without_model_degrades_without_importing(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"FP_FACE_LANDMARKER_MODEL": "", "FP_MEASURE_LANDMARKER_BACKEND": ""},
        ):
            landmarker = MediaPipeFaceLandmarker(model_path=None)
            result = landmarker.detect(synthetic_bgr_frame())
            landmarker.close()
        self.assertIsNone(result.points)
        self.assertIn("FP_FACE_LANDMARKER_MODEL", result.note)

    def test_resolve_landmarker_defaults_to_null(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"FP_FACE_LANDMARKER_MODEL": "", "FP_MEASURE_LANDMARKER_BACKEND": ""},
        ):
            landmarker = resolve_landmarker()
        self.assertIsInstance(landmarker, NullLandmarker)

    def test_resolve_landmarker_is_lazy_for_model_path(self) -> None:
        landmarker = resolve_landmarker(model_path="does/not/exist.task")
        self.assertIsInstance(landmarker, MediaPipeFaceLandmarker)
        landmarker.close()  # safe when never loaded

    def test_resolve_landmarker_passes_through_instance(self) -> None:
        custom = NullLandmarker(note="custom")
        self.assertIs(resolve_landmarker(custom), custom)


# --------------------------------------------------------------------------- #
# overlay rendering
# --------------------------------------------------------------------------- #
class OverlayTests(unittest.TestCase):
    def test_draw_overlay_with_face(self) -> None:
        frame = synthetic_bgr_frame()
        measurements = face_measurements(make_mesh())
        overlay = draw_overlay(
            frame, make_mesh(), measurements, title="seg-1", subtitle="peak"
        )
        self.assertEqual(overlay.shape, frame.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        # The overlay must actually differ from the raw frame.
        self.assertGreater(int(np.abs(overlay.astype(int) - frame.astype(int)).sum()), 0)

    def test_draw_overlay_without_face(self) -> None:
        frame = synthetic_bgr_frame()
        overlay = draw_overlay(frame, None, [], title="seg-1")
        self.assertEqual(overlay.shape, frame.shape)
        self.assertGreater(int(np.abs(overlay.astype(int) - frame.astype(int)).sum()), 0)

    def test_draw_overlay_tolerates_garbage_landmarks(self) -> None:
        frame = synthetic_bgr_frame()
        overlay = draw_overlay(frame, [[1, 2], [3]], [])
        self.assertEqual(overlay.shape, frame.shape)

    def test_measurement_summary_lines(self) -> None:
        table = [
            Measurement(name="eyebrow_height_delta", value=0.1),
            Measurement(name="palpebral_height_delta", value=None),
            Measurement(name="unrelated", value=1.0),
        ]
        lines = measurement_summary_lines(table)
        self.assertEqual(lines[0], "eyebrow_height_delta=+0.100")
        self.assertEqual(lines[1], "palpebral_height_delta=n/a")
        self.assertEqual(len(lines), 2)


# --------------------------------------------------------------------------- #
# evidence generation on a synthetic video
# --------------------------------------------------------------------------- #
class SyntheticVideoCase(unittest.TestCase):
    """Shared synthetic mp4 for the evidence tests."""

    @classmethod
    def setUpClass(cls) -> None:
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        cls.class_dir = _TMP_ROOT / f"t4video-{uuid.uuid4().hex}"
        cls.video_path = cls.class_dir / "synthetic_face.mp4"
        write_synthetic_video(cls.video_path)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.class_dir, ignore_errors=True)

    def out_dir(self, name: str = "out") -> Path:
        return self.class_dir / f"{name}-{uuid.uuid4().hex}"


class EvidenceGenerationTests(SyntheticVideoCase):
    def measure(self, **kwargs) -> list:
        kwargs.setdefault(
            "landmarker", FunctionLandmarker(lambda frame: make_mesh(smile=0.5))
        )
        return measure_segments(self.video_path, _segments(), self.out_dir(), **kwargs)

    def test_every_segment_has_evidence_and_all_phases(self) -> None:
        evidences = self.measure()
        self.assertEqual(len(evidences), 6)  # 2 segments x onset/peak/offset
        by_segment: dict[str, list] = {}
        for evidence in evidences:
            by_segment.setdefault(evidence.segment_id, []).append(evidence)
        self.assertEqual(set(by_segment), {"seg-rest-0", "seg-big_smile-1"})
        for segment_evidences in by_segment.values():
            phases = {evidence.evidence_id.rsplit("-", 1)[-1] for evidence in segment_evidences}
            self.assertEqual(phases, {"onset", "peak", "offset"})

    def test_keyframe_and_overlay_files_exist_and_decode(self) -> None:
        for evidence in self.measure():
            self.assertTrue(evidence.keyframe_path, evidence.evidence_id)
            keyframe = Path(evidence.keyframe_path)
            self.assertTrue(keyframe.is_file(), keyframe)
            self.assertGreater(keyframe.stat().st_size, 0)
            self.assertEqual(decode_image(keyframe).shape, (240, 320, 3))
            self.assertIsNotNone(evidence.overlay_path)
            overlay = Path(evidence.overlay_path)
            self.assertTrue(overlay.is_file(), overlay)
            self.assertEqual(decode_image(overlay).shape, (240, 320, 3))

    def test_filenames_and_ids_are_traceable(self) -> None:
        evidences = self.measure()
        self.assertEqual(
            len({evidence.evidence_id for evidence in evidences}), len(evidences)
        )
        for evidence in evidences:
            keyframe_name = Path(evidence.keyframe_path).name
            self.assertIn(evidence.segment_id, keyframe_name)
            self.assertIn(evidence.segment_id, evidence.evidence_id)
            self.assertTrue(
                keyframe_name.endswith(("_keyframe.jpg",)), keyframe_name
            )
            self.assertIn("evidence", Path(evidence.keyframe_path).parts)

    def test_measurements_are_computed(self) -> None:
        evidences = self.measure()
        for evidence in evidences:
            self.assertGreater(len(evidence.measurements), 0, evidence.evidence_id)
            names = {measurement.name for measurement in evidence.measurements}
            self.assertIn("eyebrow_height_delta", names)
            self.assertIn("palpebral_height_delta", names)
            self.assertIn("mouth_corner_excursion_delta", names)
            self.assertIn("nasolabial_fold_delta", names)
            self.assertIn("quality=", evidence.note)
            self.assertIn("landmarker=function", evidence.note)
            self.assertNotIn("no_face", evidence.note)
            for measurement in evidence.measurements:
                if measurement.value is not None:
                    self.assertTrue(np.isfinite(measurement.value))
                    self.assertGreater(measurement.quality, 0.0)

    def test_evidence_times_stay_inside_segments(self) -> None:
        evidences = self.measure()
        bounds = {segment.segment_id: segment for segment in _segments()}
        for evidence in evidences:
            segment = bounds[evidence.segment_id]
            self.assertGreaterEqual(evidence.time_sec, segment.start_sec - 0.05)
            self.assertLessEqual(evidence.time_sec, segment.end_sec + 0.05)

    def test_evidence_is_json_serialisable(self) -> None:
        evidence = self.measure()[0]
        payload = evidence.to_dict()
        json.dumps(payload)
        self.assertEqual(payload["segment_id"], evidence.segment_id)
        self.assertIsInstance(payload["measurements"], list)

    def test_sample_fps_option(self) -> None:
        sparse = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: make_mesh()),
            sample_fps=2.0,
        )
        self.assertGreaterEqual(len(sparse), len(_segments()))
        os.unlink(sparse[0].keyframe_path)  # keep the scratch dir small

    def test_draw_overlays_false_skips_overlay(self) -> None:
        evidences = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: make_mesh()),
            draw_overlays=False,
        )
        for evidence in evidences:
            self.assertTrue(Path(evidence.keyframe_path).is_file())
            self.assertIsNone(evidence.overlay_path)

    def test_degenerate_segments_still_yield_evidence(self) -> None:
        segments = [
            Segment(
                segment_id="seg-zero",
                label="rest",
                start_sec=1.0,
                end_sec=1.0,
                confidence=1.0,
                source="manual",
            ),
            Segment(
                segment_id="seg-reversed",
                label="gentle_smile",
                start_sec=2.0,
                end_sec=1.0,
                confidence=1.0,
                source="manual",
            ),
            Segment(
                segment_id="seg-beyond",
                label="lip_pucker",
                start_sec=10.0,
                end_sec=20.0,
                confidence=1.0,
                source="manual",
            ),
        ]
        evidences = measure_segments(
            self.video_path,
            segments,
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: make_mesh()),
        )
        covered = {evidence.segment_id for evidence in evidences}
        self.assertEqual(covered, {"seg-zero", "seg-reversed", "seg-beyond"})
        for evidence in evidences:
            self.assertTrue(Path(evidence.keyframe_path).is_file())

    def test_empty_segments_returns_empty_list(self) -> None:
        self.assertEqual(measure_segments(self.video_path, [], self.out_dir()), [])

    def test_unicode_video_and_output_path(self) -> None:
        unicode_video = self.class_dir / "面瘫_测试视频.mp4"
        unicode_video.write_bytes(self.video_path.read_bytes())
        out = self.class_dir / "输出_证据"
        evidences = measure_segments(
            unicode_video,
            _segments(),
            out,
            landmarker=FunctionLandmarker(lambda frame: make_mesh()),
        )
        self.assertGreaterEqual(len(evidences), 1)
        for evidence in evidences:
            self.assertTrue(Path(evidence.keyframe_path).is_file())
            decode_image(evidence.keyframe_path)


# --------------------------------------------------------------------------- #
# graceful degradation + error handling
# --------------------------------------------------------------------------- #
class DegradationTests(SyntheticVideoCase):
    def test_no_face_degrades_to_empty_measurements(self) -> None:
        evidences = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: None),
        )
        by_segment = {evidence.segment_id for evidence in evidences}
        self.assertEqual(by_segment, {"seg-rest-0", "seg-big_smile-1"})
        for evidence in evidences:
            self.assertEqual(evidence.measurements, [])
            self.assertIn("no_face", evidence.note)
            self.assertIn("quality=0.00", evidence.note)
            self.assertTrue(Path(evidence.keyframe_path).is_file())
            self.assertTrue(Path(evidence.overlay_path).is_file())
            decode_image(evidence.keyframe_path)
            decode_image(evidence.overlay_path)

    def test_detector_exception_degrades(self) -> None:
        def boom(frame: np.ndarray) -> np.ndarray:
            raise RuntimeError("simulated detector crash")

        evidences = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(boom),
        )
        self.assertGreaterEqual(len(evidences), len(_segments()))
        for evidence in evidences:
            self.assertEqual(evidence.measurements, [])
            self.assertIn("detect_failed", evidence.note)
            self.assertIn("quality=0.00", evidence.note)
            self.assertTrue(Path(evidence.keyframe_path).is_file())

    def test_invalid_landmark_shape_degrades_to_geometry_failure(self) -> None:
        evidences = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: np.zeros((5, 2))),
        )
        self.assertEqual(len(evidences), 6)
        for evidence in evidences:
            self.assertEqual(evidence.measurements, [])
            self.assertIn("geometry_failed", evidence.note)
            self.assertTrue(Path(evidence.keyframe_path).is_file())
            decode_image(evidence.keyframe_path)

    def test_degenerate_landmarks_report_zero_quality(self) -> None:
        flat = np.zeros((478, 2)) + 10.0
        evidences = measure_segments(
            self.video_path,
            _segments(),
            self.out_dir(),
            landmarker=FunctionLandmarker(lambda frame: flat),
        )
        for evidence in evidences:
            self.assertGreater(len(evidence.measurements), 0)
            self.assertIn("quality=0.00", evidence.note)
            self.assertIn("no_usable_measurements", evidence.note)
            self.assertTrue(Path(evidence.keyframe_path).is_file())

    def test_default_landmarker_without_model_still_produces_evidence(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"FP_FACE_LANDMARKER_MODEL": "", "FP_MEASURE_LANDMARKER_BACKEND": ""},
        ):
            evidences = measure_segments(
                self.video_path, _segments(), self.out_dir()
            )
        self.assertEqual(len(evidences), 6)
        for evidence in evidences:
            self.assertEqual(evidence.measurements, [])
            self.assertIn("landmarker=null", evidence.note)
            self.assertTrue(Path(evidence.keyframe_path).is_file())

    def test_missing_video_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            measure_segments(
                self.class_dir / "missing.mp4", _segments(), self.out_dir()
            )

    def test_unreadable_video_raises_value_error(self) -> None:
        broken = self.class_dir / "broken.mp4"
        broken.write_bytes(b"this is not a video file")
        # NOTE: OpenCV's bundled ffmpeg may print "moov atom not found" to
        # stderr for this deliberate case; it does not affect the assertion.
        with self.assertRaises(ValueError):
            measure_segments(broken, _segments(), self.out_dir())

    def test_evidence_directories_created_under_out_dir(self) -> None:
        out = self.out_dir()
        evidences = measure_segments(
            self.video_path,
            _segments(),
            out,
            landmarker=FunctionLandmarker(lambda frame: make_mesh()),
        )
        for evidence in evidences:
            path = Path(evidence.keyframe_path)
            self.assertTrue(path.is_relative_to(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
