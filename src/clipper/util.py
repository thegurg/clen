from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

from .models import SourceMeta


class ClipperError(RuntimeError):
    pass


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise ClipperError(
            f"'{name}' not found in PATH. Install it first (ffmpeg / yt-dlp / ffprobe)."
        )
    return path


def run(cmd: Sequence[str], *, capture: bool = True, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        list(cmd),
        text=True,
        capture_output=capture,
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ClipperError(f"command failed ({result.returncode}): {' '.join(cmd)}\n{detail[-2000:]}")
    return result


def probe_media(path: Path) -> dict:
    require_tool("ffprobe")
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    return json.loads(result.stdout)


def media_info(path: Path) -> SourceMeta:
    info = probe_media(path)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = 0.0
    for candidate in (info.get("format", {}).get("duration"), (video or {}).get("duration")):
        try:
            duration = float(candidate)
            break
        except (TypeError, ValueError):
            continue
    return SourceMeta(
        id="",
        title=path.stem,
        duration=duration,
        path=str(path),
        width=int(video.get("width", 0)) if video else 0,
        height=int(video.get("height", 0)) if video else 0,
        has_audio=audio is not None,
    )


def slugify(text: str, limit: int = 60) -> str:
    import re

    text = text.strip()
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[^\w\s.-]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"[\s_-]+", "-", text).strip("-.")
    return (text[:limit].strip("-.") or "video").lower()


def human_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f}{unit}" if unit == "B" else f"{num:.1f}{unit}"
        num /= 1024
    return f"{num:.1f}GB"
