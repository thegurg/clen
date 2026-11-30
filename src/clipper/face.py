from __future__ import annotations

import os
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, log
from .models import Clip, SourceMeta
from .util import media_info

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


@dataclass
class CropPlan:
    mode: str
    width: int
    height: int
    x_expr: str
    y_expr: str


def _ensure_model(cfg: Config) -> Path | None:
    path = cfg.root / "assets" / "models" / MODEL_NAME
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        log("  downloading face detector (~230 KB)...")
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "clipper/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
        if path.stat().st_size > 100_000:
            return path
    except Exception as exc:  # noqa: BLE001 - network is optional here
        log(f"  face model unavailable ({exc})")
    return None


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _iter_frames(source: Path, start: float, duration: float, fps: float, sw: int, sh: int):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(source),
        "-an",
        "-vf",
        f"fps={fps},scale={sw}:{sh}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = sw * sh * 3
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()


def _track(
    source: Path,
    start: float,
    duration: float,
    cfg: Config,
    sw: int,
    sh: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (face cx, cy, face height per sampled frame in sample px, coverage)."""
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    import cv2

    model_path = _ensure_model(cfg)
    if model_path is None:
        return np.zeros(0), np.zeros(0), np.zeros(0), 0.0

    fps = float(cfg.get("render.face_fps", 5))
    min_score = float(cfg.get("render.face_min_score", 0.6))

    detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (sw, sh),
        min_score,
        0.3,
        50,
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )
    detector.setInputSize((sw, sh))

    xs: list[float] = []
    ys: list[float] = []
    hs: list[float] = []
    prev: float | None = None

    for frame in _iter_frames(source, start, duration, fps, sw, sh):
        try:
            _, faces = detector.detect(frame)
        except cv2.error:
            faces = None
        best: tuple[float, float, float] | None = None
        best_cost = -1.0
        if faces is not None and len(faces) > 0:
            for face in faces:
                x, y, w, h = (float(v) for v in face[:4])
                score = float(face[-1])
                if score < min_score or w <= 0 or h <= 0:
                    continue
                cx, cy = x + w / 2.0, y + h / 2.0
                cost = w * h * score
                if prev is not None:
                    # Prefer the face we were already following.
                    cost /= 1.0 + 3.0 * abs(cx - prev) / sw
                if cost > best_cost:
                    best_cost = cost
                    best = (cx, cy, h)
        if best is None:
            xs.append(float("nan"))
            ys.append(float("nan"))
            hs.append(float("nan"))
        else:
            xs.append(best[0])
            ys.append(best[1])
            hs.append(best[2])
            prev = best[0]

    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)
    h_arr = np.asarray(hs, dtype=np.float32)
    coverage = float(np.mean(~np.isnan(x_arr))) if x_arr.size else 0.0
    return x_arr, y_arr, h_arr, coverage


def _fill_gaps(values: np.ndarray) -> np.ndarray:
    idx = np.arange(len(values))
    good = ~np.isnan(values)
    if not good.any():
        return np.zeros_like(values)
    if good.sum() == 1:
        return np.full_like(values, values[good][0])
    return np.interp(idx, idx[good], values[good])


def _median(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window) | 1)
    if window <= 1 or len(values) < 3:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    out = np.empty_like(values)
    for i in range(len(values)):
        out[i] = np.median(padded[i : i + window])
    return out


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window) | 1)
    if window <= 1 or len(values) < 3:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    out = np.convolve(padded, kernel, mode="valid")
    return out[: len(values)]


def _simplify(times: np.ndarray, values: np.ndarray, eps: float = 1.5) -> np.ndarray:
    """Ramer–Douglas–Peucker: drop keyframes that are within eps of a straight line."""
    n = len(values)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ta, tb = times[a], times[b]
        va, vb = values[a], values[b]
        if tb - ta <= 1e-6:
            continue
        seg_t = times[a + 1 : b]
        interp = va + (vb - va) * (seg_t - ta) / (tb - ta)
        dev = np.abs(values[a + 1 : b] - interp)
        k = int(np.argmax(dev))
        if dev[k] > eps:
            mid = a + 1 + k
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return keep


def _balanced(parts: list[str]) -> str:
    """Combine terms as a balanced tree: ffmpeg's expression parser is recursive."""
    while len(parts) > 1:
        nxt: list[str] = []
        for i in range(0, len(parts) - 1, 2):
            nxt.append(f"({parts[i]}+{parts[i + 1]})")
        if len(parts) % 2:
            nxt.append(parts[-1])
        parts = nxt
    return parts[0]


def _expr(times: np.ndarray, values: np.ndarray, limit: float) -> str:
    """Piecewise-linear crop offset as an ffmpeg expression.

    ffmpeg's expression parser is recursive and chokes on long left-deep sums,
    so the line is expanded as ramps and summed as a balanced tree.
    """
    n = len(values)
    if n == 0:
        return "0"
    if n == 1 or np.allclose(values, values[0], atol=0.5):
        return f"{float(values[0]):.1f}"

    slopes = np.diff(values) / np.diff(times)
    parts = [f"{float(values[0]):.2f}"]
    # c_0 = s_0, c_j = s_j - s_{j-1}, c_{n-1} = -s_{n-2}
    for j in range(n):
        if j == 0:
            coef = slopes[0]
        elif j == n - 1:
            coef = -slopes[-1]
        else:
            coef = slopes[j] - slopes[j - 1]
        if abs(coef) < 1e-6:
            continue
        parts.append(f"({float(coef):.4f})*max(0,t-{float(times[j]):.3f})")

    expr = _balanced(parts)
    return f"if(isnan(t),0,clip({expr},0,{limit:.1f}))"


def _center_plan(crop_w: int, crop_h: int, src_w: int, src_h: int, mode: str) -> CropPlan:
    x = max(0.0, (src_w - crop_w) / 2.0)
    y = max(0.0, (src_h - crop_h) / 2.0)
    return CropPlan(mode, crop_w, crop_h, f"{x:.1f}", f"{y:.1f}")


def plan_crop(
    meta: SourceMeta,
    clip: Clip,
    cfg: Config,
    target_width: int | None = None,
    target_height: int | None = None,
) -> CropPlan:
    mode = str(cfg.get("render.reframe", "face")).lower()
    src_w, src_h = int(meta.width or 0), int(meta.height or 0)
    if src_w <= 0 or src_h <= 0:
        info = media_info(Path(meta.path))
        src_w, src_h = info.width, info.height
    if src_w <= 0 or src_h <= 0:
        return CropPlan("blur", 0, 0, "0", "0")

    target_w = int(target_width or cfg.get("render.width", 1080))
    target_h = int(target_height or cfg.get("render.height", 1920))
    target_ar = target_w / target_h
    if src_w / src_h > target_ar:
        crop_h = src_h
        crop_w = _even(src_h * target_ar)
    else:
        crop_w = src_w
        crop_h = _even(src_w / target_ar)
    crop_w = min(crop_w, src_w)
    crop_h = min(crop_h, src_h)

    if mode in {"blur", "off"}:
        return CropPlan("blur", src_w, src_h, "0", "0")
    if mode == "center" or (crop_w >= src_w - 2 and crop_h >= src_h - 2):
        return _center_plan(crop_w, crop_h, src_w, src_h, "center")

    sw = _even(min(480, src_w))
    sh = _even(src_h * sw / src_w)
    xs, ys, hs, coverage = _track(Path(meta.path), clip.start, clip.duration, cfg, sw, sh)

    min_coverage = float(cfg.get("render.face_min_coverage", 0.35))
    if coverage < min_coverage or xs.size == 0:
        log(f"  face: only {coverage * 100:.0f}% frames with a face → blurred background")
        return CropPlan("blur", src_w, src_h, "0", "0")

    fps = float(cfg.get("render.face_fps", 5))
    smooth_sec = float(cfg.get("render.face_smooth", 0.8))
    window = int(round(smooth_sec * fps))

    sx, sy = src_w / sw, src_h / sh

    # Auto-zoom: one constant factor per clip (no breathing), only ever zoom in.
    zoom = 1.0
    if bool(cfg.get("render.zoom", True)) and hs.size:
        valid = hs[~np.isnan(hs)]
        if valid.size:
            face_h = float(np.median(valid)) * sy
            target_h = float(cfg.get("render.zoom_target", 0.33)) * crop_h
            if face_h > 1 and target_h > 1:
                zoom = min(
                    float(cfg.get("render.zoom_max", 1.35)),
                    max(1.0, target_h / face_h),
                )
                if zoom > 1.02:
                    crop_w = max(2, min(_even(crop_w / zoom), src_w))
                    crop_h = max(2, min(_even(crop_h / zoom), src_h))
                else:
                    zoom = 1.0

    cx = _fill_gaps(xs) * sx
    cy = _fill_gaps(ys) * sy
    cx = _median(cx, int(round(0.6 * fps)))
    cy = _median(cy, int(round(0.6 * fps)))
    cx = _smooth(cx, window)
    cy = _smooth(cy, window)

    max_x = max(0.0, src_w - crop_w)
    max_y = max(0.0, src_h - crop_h)
    offsets_x = np.clip(cx - crop_w / 2.0, 0.0, max_x)
    offsets_y = np.clip(cy - crop_h / 2.0, 0.0, max_y)
    offsets_x = _smooth(_median(offsets_x, 3), 3)
    offsets_y = _smooth(_median(offsets_y, 3), 3)

    times = np.arange(len(offsets_x), dtype=np.float64) / max(fps, 0.1)
    keep_x = _simplify(times, offsets_x)
    x_expr = _expr(times[keep_x], offsets_x[keep_x], max_x)

    if crop_h >= src_h - 2:
        y_expr = "0.0"
        keyframes = int(keep_x.sum())
    else:
        keep_y = _simplify(times, offsets_y)
        y_expr = _expr(times[keep_y], offsets_y[keep_y], max_y)
        keyframes = int(keep_x.sum()) + int(keep_y.sum())

    log(
        f"  face: {coverage * 100:.0f}% frames, {keyframes} keyframes, "
        f"crop {crop_w}x{crop_h}, zoom {zoom:.2f}x"
    )
    return CropPlan("face", crop_w, crop_h, x_expr, y_expr)
