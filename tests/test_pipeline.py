"""T7 smoke tests: one synthetic video through the whole mock pipeline."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fp.cli import main  # noqa: E402
from fp.pipeline import run_case  # noqa: E402


def _write_synthetic_video(path: Path, seconds: float = 8.0, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the synthetic test video")
    total = int(seconds * fps)
    try:
        for index in range(total):
            frame = np.full((height, width, 3), 230, dtype=np.uint8)
            # A moving dark block gives the segmenter real frame-to-frame motion.
            x = 20 + (index * 6) % (width - 80)
            cv2.rectangle(frame, (x, 70), (x + 50, 150), (40, 40, 40), -1)
            cv2.putText(
                frame,
                f"t={index / fps:0.1f}s",
                (10, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()


class PipelineSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = ROOT / "tests" / "_tmp_pipeline"
        if cls.root.exists():
            shutil.rmtree(cls.root, ignore_errors=True)
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.video = cls.root / "synthetic_case.avi"
        _write_synthetic_video(cls.video)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_run_case_mock_normal(self) -> None:
        out = self.root / "out_normal"
        case = run_case(self.video, out_dir=out, scenario="normal")

        self.assertEqual(case.meta.video_id, "synthetic_case")
        self.assertEqual(len(case.scores), 3)
        by_scale = {score.scale: score for score in case.scores}
        self.assertEqual(by_scale["HB"].total, 1.0)
        self.assertEqual(by_scale["Sunnybrook"].total, 100.0)
        self.assertEqual(by_scale["Sydney"].total, 15.0)
        self.assertEqual(by_scale["Sydney"].synkinesis_total, 0.0)

        self.assertEqual(len(case.evidence), len(case.segments))
        for evidence in case.evidence:
            self.assertIsNotNone(evidence.keyframe_path)
            self.assertTrue(Path(evidence.keyframe_path).is_file())

        case_json = out / "synthetic_case" / "case.json"
        self.assertTrue(case_json.is_file())
        payload = json.loads(case_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["meta"]["video_id"], "synthetic_case")
        self.assertEqual(len(payload["scores"]), 3)
        self.assertEqual(payload["model_version"], "mock-qwen4-35b-a3b")

        run_meta = out / "synthetic_case" / "run_meta.json"
        self.assertTrue(run_meta.is_file())
        meta = json.loads(run_meta.read_text(encoding="utf-8"))
        self.assertEqual(meta["scale_count"], 3)
        self.assertEqual(meta["segment_count"], len(case.segments))

    def test_run_case_with_gt(self) -> None:
        out = self.root / "out_gt"
        gt = self.root / "gt.json"
        gt.write_text(
            json.dumps({"HB": 1, "Sunnybrook": 100, "Sydney": 15}),
            encoding="utf-8",
        )
        case = run_case(self.video, out_dir=out, gt_path=gt, scenario="normal")
        # compare_gt reports every item present on either side (GT totals only
        # vs all AI items), so 4 HB + 14 Sunnybrook + 7 Sydney rows.
        self.assertEqual(len(case.gt_comparisons), 25)
        by_item = {comparison.item_id: comparison for comparison in case.gt_comparisons}
        for item_id in ("hb.grade", "sb.composite", "syd.movement_total"):
            self.assertIn(item_id, by_item)
            self.assertTrue(by_item[item_id].agree, by_item[item_id])

    def test_cli_mock(self) -> None:
        out = self.root / "out_cli"
        buffer = StringIO()
        with redirect_stdout(buffer):
            exit_code = main(
                [
                    "run",
                    "--video",
                    str(self.video),
                    "--out",
                    str(out),
                    "--scenario",
                    "normal",
                ]
            )
        self.assertEqual(exit_code, 0)
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary["video_id"], "synthetic_case")
        self.assertEqual(summary["scores"]["HB"]["total"], 1.0)
        self.assertTrue((out / "synthetic_case" / "case.json").is_file())


if __name__ == "__main__":
    unittest.main()
