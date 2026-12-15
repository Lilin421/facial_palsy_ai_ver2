# Skill: MediaPipe 478-point Landmarks

**Use when:** extracting face geometry for segmentation, features or evidence
overlays. **Exact stack:** MediaPipe Tasks
`mediapipe.tasks.python.vision.FaceLandmarker` with the local
`face_landmarker.task` model. **Output:** 478 landmarks per frame.

Verification status: tested on this workspace with `mediapipe 0.10.35`,
Python 3.13 on Windows, model `face_landmarker.task` (3.7 MB) -> 478 points,
including iris points 468-477. Do not use the removed legacy
`mp.solutions.face_mesh` API.

---

## 1. Hard requirements

1. Code path is `mediapipe.tasks.python.vision`, **not** `mp.solutions`.
2. Model file: `face_landmarker.task` (MediaPipe Face Landmarker bundle). Never
   download it at runtime; it is committed/local in this repo.
3. `running_mode`:
   - `RunningMode.IMAGE` for independent frames (random access, per-candidate
     extraction, tests). No timestamp management.
   - `RunningMode.VIDEO` for a continuous stream: use `detect_for_video(image,
     timestamp_ms)` with **strictly increasing integer milliseconds**. Tracking
     is smoother; timestamps must be monotonic per landmarker instance.
4. `num_faces=1` for examination videos; a second face is a QC warning.
5. **ASCII path rule:** the native library cannot open a model path containing
   non-ASCII characters (the repo path here contains Chinese characters). Copy
   the model to an ASCII cache (`~/.cache/fp_agent/face_landmarker.task`) and
   pass the cache path.
6. **ASCII cwd rule:** import MediaPipe / create the landmarker from an ASCII
   working directory too, because the native runtime may resolve assets
   relative to cwd. `os.chdir()` to the ASCII cache, then back.
7. Suppress TensorFlow/GLOG noise before importing mediapipe.

## 2. Model path + cwd workaround (copy verbatim)

```python
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

def prepare_ascii_model(model_path: str | Path) -> Path:
    """Copy the landmarker to an ASCII cache path and return it."""
    cache_dir = Path.home() / ".cache" / "fp_agent"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "face_landmarker.task"
    source = Path(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"face_landmarker.task not found: {source}")
    if not target.is_file() or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)
    return target


@contextmanager
def ascii_cwd(path: str | Path):
    """Temporarily chdir to an ASCII directory for native-library loading."""
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


def silence_mediapipe_logs() -> None:
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
```

Use them in this order: `silence_mediapipe_logs()` -> `prepare_ascii_model()` ->
`with ascii_cwd(cache_dir): import/load`.

## 3. Load the landmarker (IMAGE mode)

```python
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(ascii_model_path)),
    running_mode=RunningMode.IMAGE,       # or RunningMode.VIDEO
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)
landmarker = FaceLandmarker.create_from_options(options)
```

Close it when done: `landmarker.close()` (idempotent; call in `finally`).

## 4. Detect one frame (IMAGE mode)

```python
def detect_frame(landmarker, frame_bgr: np.ndarray) -> np.ndarray | None:
    """Return (478, 3) normalised [x, y, z] or None when no face."""
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])  # BGR -> RGB, contiguous
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)
    if not result.face_landmarks:
        return None
    points = result.face_landmarks[0]          # 478 NormalizedLandmark
    if len(points) < 468:
        return None                            # partial/corrupt detection
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)
```

`x`/`y` are normalised to `[0, 1]` (image space). Multiply by
`frame_width`/`frame_height` for pixels. `z` is relative depth (not needed by
this project; keep it for debugging).

## 5. Detect a continuous stream (VIDEO mode)

```python
def detect_video_frame(landmarker, frame_bgr, timestamp_ms: int):
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(timestamp_ms))
    if not result.face_landmarks:
        return None
    points = result.face_landmarks[0]
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)

# frame loop (native or sampled fps; timestamps MUST increase)
timestamp_ms = 0
for frame_index, frame_bgr in enumerate(frames):
    timestamp_ms = int(round(frame_index * 1000.0 / sample_fps))
    points = detect_video_frame(landmarker, frame_bgr, timestamp_ms)
```

If you restart a clip or reuse one landmarker for non-monotonic times, create a
new `FaceLandmarker` (VIDEO mode keeps internal tracking state).

## 6. Feature indices (478-point canonical mesh)

Side convention: in an **unmirrored** frontal video, the landmark groups below
marked `subject-right` appear on the image-left. This project always reports the
**patient's anatomical side**; the review overlay and `affected_side` metadata
resolve the side per clip. If the video is horizontally mirrored, swap L/R.

| Feature | Landmarks (1-based within group: left-to-right) | Formula |
|---|---|---|
| iris centres (scale) | subject-right 468, subject-left 473 | `IOD = dist(468, 473)` |
| eye corners (fallback scale) | subject-right 33, subject-left 263 | `IOD = dist(33, 263)` |
| subject-right eye (6-pt) | 33, 160, 158, 133, 153, 144 | eye aspect ratio |
| subject-left eye (6-pt) | 263, 387, 385, 362, 380, 373 | eye aspect ratio |
| subject-right brow (upper) | 70, 63, 105, 66, 107 | mean y |
| subject-left brow (upper) | 336, 296, 334, 293, 300 | mean y |
| mouth corners | 61 (subject-right), 291 (subject-left) | mouth width |
| upper/lower inner lip | 13 (upper), 14 (lower) | lip gap |
| outer lip contour | 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409 | mouth area |
| upper-lip / subnasale | 13 (upper inner lip), 2 (subnasale) | upper lip height |
| lower-lip / chin crease | 14 (lower inner lip), 17 (mentolabial) | lower lip height |
| cheek points | 127 (subject-right), 356 (subject-left) | cheek width |
| face width | 234 (subject-right), 454 (subject-left) | face width |
| mid-face midline | 168 (nose bridge) | cheek width reference |
| nose: tip/subnasale/alar | 1, 2, 129, 358 | nose movement proxies |
| chin | 152 | lower-face reference |

Full formulas and runnable helpers are in
[`reference/mediapipe_api.md`](../../reference/mediapipe_api.md). Required
normalised features: brow height L/R, EAR L/R, mouth width, lip gap, mouth
area, lip-corner lift L/R, upper/lower lip height, cheek width, face width,
motion energy.

**Normalise by IOD** (inter-ocular distance) so values are comparable across
people and camera distances. Features that are ratios (EAR) need no scaling.
`y` grows downward in image coordinates: define lift as `baseline_y - y` so
positive means upward.

## 7. Quality and fallback rules

- `result.face_landmarks` empty -> no face: store `points=None`, `quality=0.0`,
  note "no face detected". Do not interpolate missing frames.
- `<468` points -> treat as no face (`quality=0`), note the count.
- `468 <= len < 478` -> usable mesh without iris: fall back to eye-corner IOD
  and note "iris landmarks unavailable".
- NaN / non-finite coordinates -> drop the frame, note it.
- Face box tiny (<15% of frame width) or large (>85%) -> low quality, note.
- A frame with `quality=0` must never silently become an all-zero feature row;
  skip it and let the window/detection logic handle the gap.

## 8. Performance

- Import MediaPipe once per process; create one landmarker per run (VIDEO) or
  reuse one (IMAGE).
- Sample at `config.fps` (default 10) for features/candidates; native fps only
  for blink events (`repeated_blinking`) and fast synkinesis windows.
- CPU-only XNNPACK is expected here; no GPU required.
- Close the landmarker and release `cv2.VideoCapture` in `finally`.

## 9. Verification checklist

- [ ] `len(result.face_landmarks[0]) == 478` on a clear frame of the test video.
- [ ] Model loaded from an ASCII path (`~/.cache/fp_agent/...`).
- [ ] No non-ASCII path appears in any MediaPipe call.
- [ ] Logs are quiet (no TensorFlow spam in stderr).
- [ ] VIDEO-mode timestamps strictly increase.
- [ ] No-face and <478 fallbacks return `None`, not fabricated points.
- [ ] Landmark side convention has been checked once against the review overlay.
