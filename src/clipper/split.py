from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from .config import Config, log
from .util import media_info

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


@dataclass(frozen=True)
class SplitSource:
    path: Path
    start: float


def _resolve(cfg: Config, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else cfg.root / path


def _videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTS
        and p.stat().st_size > 10_000
    )


def pick(cfg: Config, index: int, clip_duration: float = 0.0) -> SplitSource | None:
    """Choose the second video for a clip, or None for the single layout."""
    if str(cfg.get("render.layout", "single")).lower() != "split":
        return None

    file_raw = str(cfg.get("render.split_file", "") or "").strip()
    if file_raw:
        path = _resolve(cfg, file_raw)
        if not path.is_file():
            log(f"  split: file not found: {path} → single layout")
            return None
        candidates = [path]
    else:
        folder_raw = str(cfg.get("render.split_dir", "assets/split") or "assets/split")
        folder = _resolve(cfg, folder_raw)
        candidates = _videos(folder)
        if not candidates:
            log(f"  split: no videos in {folder} → single layout")
            return None

    rng = random.Random(index * 7919)
    path = rng.choice(candidates)
    try:
        info = media_info(path)
    except Exception as exc:  # noqa: BLE001 - a broken file should not kill the run
        log(f"  split: cannot read {path.name} ({exc}) → single layout")
        return None
    if info.width <= 0 or info.height <= 0:
        log(f"  split: {path.name} has no video stream → single layout")
        return None

    duration = info.duration

    start = 0.0
    if duration > 1.0:
        # Prefer a stretch that covers the whole clip, so the loop point is not
        # visible. Fall back to looping when the source is shorter than the clip.
        room = duration - max(1.0, clip_duration)
        if room > 0.25:
            start = rng.uniform(0.0, room)
        else:
            start = 0.0
    log(f"  split: {path.name} @ {start:.1f}s")
    return SplitSource(path, start)
