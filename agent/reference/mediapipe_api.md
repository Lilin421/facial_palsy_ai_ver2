# Reference: MediaPipe API and Feature Formulas

Runnable snippets for the landmark stage. Verified against `mediapipe 0.10.35`
on this workspace: `FaceLandmarker` + `face_landmarker.task` returns **478**
normalised landmarks (including iris points 468-477). The legacy
`mp.solutions.face_mesh` API is not used.

All snippets are English-commented and dependency-light (`cv2`, `numpy`,
`mediapipe`). Copy the parts you need into `src/fp/agent/mediapipe.py` /
`features.py`.

## 1. Imports and ASCII path fix

```python
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


def silence_mediapipe_logs() -> None:
    """Quiet TensorFlow/GLOG so CLI output stays readable."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


def prepare_ascii_model(model_path: str | Path) -> Path:
    """Copy face_landmarker.task to an ASCII-only cache path.

    MediaPipe's native library cannot open model files whose path contains
    non-ASCII characters (this repo path contains Chinese characters).
    """
    cache_dir = Path.home() / ".cache" / "fp_agent"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "face_landmarker.task"
    source = Path(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"landmarker model not found: {source}")
    if (not target.is_file()) or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)
    return target


@contextmanager
def ascii_cwd(path: str | Path):
    """Temporarily chdir to an ASCII directory while loading native libraries."""
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)
```

## 2. Create the landmarker

```python
def create_landmarker(ascii_model_path: str | Path, video_mode: bool = False):
    """Create a FaceLandmarker in IMAGE or VIDEO mode."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ascii_model_path)),
        running_mode=RunningMode.VIDEO if video_mode else RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return FaceLandmarker.create_from_options(options)
```

## 3. Detect one frame / a sampled stream

```python
def detect_image(landmarker, frame_bgr: np.ndarray) -> np.ndarray | None:
    """IMAGE mode -> (478, 3) normalised [x, y, z] or None."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)
    if not result.face_landmarks:
        return None
    points = result.face_landmarks[0]
    if len(points) < 468:
        return None
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)


def detect_video(landmarker, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
    """VIDEO mode -> (478, 3); timestamps must strictly increase."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(timestamp_ms))
    if not result.face_landmarks:
        return None
    points = result.face_landmarks[0]
    if len(points) < 468:
        return None
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)


def points_to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalised landmarks -> pixel-space (N, 2)."""
    pixels = points[:, :2].copy()
    pixels[:, 0] *= float(width)
    pixels[:, 1] *= float(height)
    return pixels


def sample_video(video_path: str | Path, landmarker, fps: float = 10.0):
    """Yield (time_sec, points|None) at the requested rate using VIDEO mode."""
    capture = cv2.VideoCapture(str(video_path))
    native_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(native_fps / max(fps, 0.1))))
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                time_sec = index / native_fps
                timestamp_ms = int(round(time_sec * 1000.0))
                yield time_sec, detect_video(landmarker, frame, timestamp_ms)
            index += 1
    finally:
        capture.release()
```

## 4. Landmark index groups

MediaPipe's canonical mesh is defined in image space. In an **unmirrored**
camera frame, image-left shows the subject's anatomical right side. The project
reports the patient's anatomical side, so centralise the mapping:

```python
# Image-left groups (unmirrored frame -> subject's anatomical RIGHT side)
IMAGE_LEFT_EYE = [33, 160, 158, 133, 153, 144]      # 6-point eye contour
IMAGE_LEFT_BROW = [70, 63, 105, 66, 107]            # upper brow arc
IMAGE_LEFT_IRIS = [468, 469, 470, 471, 472]         # 468 = centre
IMAGE_LEFT_CHEEK = 127
IMAGE_LEFT_FACE_EDGE = 234
IMAGE_MOUTH_CORNER_LEFT = 61                        # image-left corner

# Image-right groups (unmirrored frame -> subject's anatomical LEFT side)
IMAGE_RIGHT_EYE = [263, 387, 385, 362, 380, 373]
IMAGE_RIGHT_BROW = [336, 296, 334, 293, 300]
IMAGE_RIGHT_IRIS = [473, 474, 475, 476, 477]        # 473 = centre
IMAGE_RIGHT_CHEEK = 356
IMAGE_RIGHT_FACE_EDGE = 454
IMAGE_MOUTH_CORNER_RIGHT = 291                      # image-right corner

# Central / bilateral landmarks
NOSE_BRIDGE = 168
NOSE_TIP = 1
SUBNASALE = 2
NOSTRIL_LEFT = 129          # image-left nostril
NOSTRIL_RIGHT = 358         # image-right nostril
UPPER_INNER_LIP = 13
LOWER_INNER_LIP = 14
LOWER_LIP_BOTTOM = 17
CHIN = 152
FOREHEAD_TOP = 10
OUTER_LIP_RING = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409]
```

Resolve anatomical sides once per clip (from `affected_side` metadata plus a
visual check); if the video is horizontally mirrored, swap the L/R groups and
record it in `uncertainties`. Landmark indices themselves never change.

## 5. Geometry helpers

```python
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))


def interocular_distance(points: np.ndarray) -> float:
    """Scale reference: iris centres if available, else outer eye corners."""
    if points.shape[0] >= 478:
        iod = _dist(points[468], points[473])
        if iod > 1e-6:
            return iod
    return _dist(points[33], points[263])


def eye_aspect_ratio(points: np.ndarray, eye: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|) on the 6-point contour."""
    p = points[eye]
    vertical_1 = _dist(p[1], p[5])
    vertical_2 = _dist(p[2], p[4])
    horizontal = _dist(p[0], p[3])
    return float((vertical_1 + vertical_2) / (2.0 * horizontal)) if horizontal else 0.0


def brow_height(points: np.ndarray, brow: list[int], eye: list[int]) -> float:
    """Vertical brow-to-eye distance / IOD (positive = brow above eye)."""
    iod = interocular_distance(points)
    brow_y = float(np.mean(points[brow, 1]))
    eye_y = float(np.mean(points[eye, 1]))
    return (eye_y - brow_y) / iod


def mouth_width(points: np.ndarray) -> float:
    return _dist(points[61], points[291]) / interocular_distance(points)


def lip_gap(points: np.ndarray) -> float:
    return abs(float(points[13, 1]) - float(points[14, 1])) / interocular_distance(points)


def mouth_area(points: np.ndarray) -> float:
    """Approximate outer-lip polygon area, normalised by IOD^2."""
    ring = points[OUTER_LIP_RING, :2]
    x, y = ring[:, 0], ring[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area / (interocular_distance(points) ** 2)


def upper_lip_height(points: np.ndarray) -> float:
    """Subnasale -> upper inner lip; smaller means the lip is raised."""
    return abs(float(points[2, 1]) - float(points[13, 1])) / interocular_distance(points)


def lower_lip_height(points: np.ndarray) -> float:
    """Lower inner lip -> chin; larger means the lower lip is depressed."""
    return abs(float(points[14, 1]) - float(points[152, 1])) / interocular_distance(points)


def corner_lift(points: np.ndarray, corner: int, baseline_y: float) -> float:
    """Upward corner displacement vs baseline / IOD (positive = lifted)."""
    return (baseline_y - float(points[corner, 1])) / interocular_distance(points)


def cheek_width(points: np.ndarray, cheek: int) -> float:
    """Half-face cheek width from the nose-bridge midline / IOD."""
    return abs(float(points[cheek, 0]) - float(points[NOSE_BRIDGE, 0])) / interocular_distance(points)


def face_width(points: np.ndarray) -> float:
    return _dist(points[234], points[454]) / interocular_distance(points)


def motion_energy(previous: np.ndarray, current: np.ndarray) -> float:
    """Mean 2-D landmark displacement between two frames / IOD."""
    iod = interocular_distance(current)
    delta = current[:, :2] - previous[:, :2]
    return float(np.mean(np.linalg.norm(delta, axis=1)) / iod)
```

## 6. Feature frame assembly

Baseline values come from low-motion rest frames (median over >=3 stable
frames). Corner lift needs the patient's rest corner y.

```python
def build_feature_frame(points: np.ndarray, baseline: dict[str, float]) -> dict[str, float]:
    """Return the normalised feature dict consumed by the candidate stage."""
    return {
        "brow_height_left": brow_height(points, IMAGE_LEFT_BROW, IMAGE_LEFT_EYE),
        "brow_height_right": brow_height(points, IMAGE_RIGHT_BROW, IMAGE_RIGHT_EYE),
        "ear_left": eye_aspect_ratio(points, IMAGE_LEFT_EYE),
        "ear_right": eye_aspect_ratio(points, IMAGE_RIGHT_EYE),
        "mouth_width": mouth_width(points),
        "lip_gap": lip_gap(points),
        "mouth_area": mouth_area(points),
        "lip_corner_lift_left": corner_lift(points, 61, baseline["corner_y_left"]),
        "lip_corner_lift_right": corner_lift(points, 291, baseline["corner_y_right"]),
        "upper_lip_height": upper_lip_height(points),
        "lower_lip_height": lower_lip_height(points),
        "cheek_width_left": cheek_width(points, IMAGE_LEFT_CHEEK),
        "cheek_width_right": cheek_width(points, IMAGE_RIGHT_CHEEK),
        "face_width": face_width(points),
        "nose_alar_width": _dist(points[129], points[358]) / interocular_distance(points),
        "face_height": _dist(points[10], points[152]) / interocular_distance(points),
    }


def make_baseline(frames: list[np.ndarray]) -> dict[str, float]:
    """Median rest baseline for the features that need it."""
    corners_left = [float(points[61, 1]) for points in frames]
    corners_right = [float(points[291, 1]) for points in frames]
    return {
        "corner_y_left": float(np.median(corners_left)),
        "corner_y_right": float(np.median(corners_right)),
        "brow_height_left": float(np.median([brow_height(p, IMAGE_LEFT_BROW, IMAGE_LEFT_EYE) for p in frames])),
        "brow_height_right": float(np.median([brow_height(p, IMAGE_RIGHT_BROW, IMAGE_RIGHT_EYE) for p in frames])),
        "ear_left": float(np.median([eye_aspect_ratio(p, IMAGE_LEFT_EYE) for p in frames])),
        "ear_right": float(np.median([eye_aspect_ratio(p, IMAGE_RIGHT_EYE) for p in frames])),
        "mouth_width": float(np.median([mouth_width(p) for p in frames])),
    }
```

Direction conventions (used by action templates):

| Feature | Action signal |
|---|---|
| `brow_height_*` | increases on `raise_eyebrows` |
| `ear_*` | decreases on eye closure / blink |
| `mouth_width` | increases on smiles |
| `lip_gap` | increases on big smile / lower-lip depression |
| `mouth_area` | increases on big smile / puff |
| `lip_corner_lift_*` | increases on smiles |
| `upper_lip_height` | decreases on `raise_upper_lip` / nose wrinkle |
| `lower_lip_height` | increases on `depress_lower_lip` |
| `cheek_width_*` | increases on `puff_cheeks` / big smile |
| `nose_alar_width` | changes on `nose_wrinkle` (weak proxy) |

## 7. Blink events at native frame rate

```python
def detect_blinks(ear_series: list[float], fps: float,
                  threshold_ratio: float = 0.55,
                  min_drop: float = 0.04) -> list[dict]:
    """Return blink events from an EAR time series (native-fps landmarks).

    A blink is a local minimum below threshold_ratio * baseline that recovers
    within 0.6 s. This is a coarse detector; refine thresholds per patient.
    """
    if not ear_series:
        return []
    baseline = float(np.median(ear_series))
    threshold = max(min_drop, baseline * threshold_ratio)
    events: list[dict] = []
    in_blink = False
    start = 0.0
    minimum = baseline
    for index, value in enumerate(ear_series):
        time_sec = index / fps
        if value < threshold and not in_blink:
            in_blink, start, minimum = True, time_sec, value
        elif in_blink:
            minimum = min(minimum, value)
            if value >= threshold:
                duration = time_sec - start
                if duration <= 0.6:
                    events.append({
                        "start_sec": round(start, 3),
                        "end_sec": round(time_sec, 3),
                        "min_ear": round(minimum, 4),
                        "completeness": round(min(1.0, max(0.0, (baseline - minimum) / baseline)), 3),
                    })
                in_blink = False
    return events
```

`repeated_blinking` requires >=3 events in 5 s; if native-fps landmarks are not
available, mark the analysis `low_confidence` instead of guessing.

## 8. Failure handling

| Case | Return |
|---|---|
| no face | `points=None`, `quality=0.0`, note "no face detected" |
| `<468` points | `None`, note point count |
| `468-477` points (no iris) | still usable; `interocular_distance` falls back to eye corners |
| NaN / non-finite | drop frame, note it |
| face box <15% or >85% of frame width | low quality, note it |
| model path non-ASCII | copy to ASCII cache first (section 1) |

Do not substitute zeros for missing landmarks: skip the frame and let detection
handle the gap.

## 9. Performance notes

- Import MediaPipe once; create one landmarker per run.
- 10 fps sampling is enough for candidates; use native fps for blink events.
- XNNPACK CPU is fine; no GPU needed.
- Release `cv2.VideoCapture` and `landmarker.close()` in `finally`.
- `mediapipe` import is slow (~seconds): keep it lazy in `fp.agent.mediapipe`
  so `--mock` and tests that do not need it stay fast.
