from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config, log
from .models import Clip, SourceMeta, fmt_time


def _esc(path: Path) -> str:
    s = str(path)
    for ch in ("\\", ":", ",", "'", "[", "]", ";", " "):
        s = s.replace(ch, "\\" + ch)
    return s


def build_command(
    source: Path,
    clip: Clip,
    ass_path: Path,
    out_path: Path,
    cfg: Config,
    has_audio: bool = True,
) -> list[str]:
    width = int(cfg.get("render.width", 1080))
    height = int(cfg.get("render.height", 1920))
    fps = int(cfg.get("render.fps", 30))
    crf = int(cfg.get("render.crf", 20))
    preset = str(cfg.get("render.preset", "veryfast"))
    sigma = float(cfg.get("render.blur_sigma", 6))
    brightness = float(cfg.get("render.background_brightness", -0.08))
    fonts = cfg.fonts_dir()

    bw, bh = max(2, width // 4), max(2, height // 4)
    duration = max(0.1, clip.duration)
    fade_out = max(0.0, duration - 0.05)

    video_filter = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase,"
        f"crop={bw}:{bh},gblur=sigma={sigma},"
        f"eq=brightness={brightness}:saturation=1.05,"
        f"scale={width}:{height}[bgv];"
        f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[fgv];"
        f"[bgv][fgv]overlay=(W-w)/2:(H-h)/2[v0];"
        f"[v0]subtitles=filename={_esc(ass_path)}:fontsdir={_esc(fonts)}[v]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{clip.start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(source),
        "-filter_complex",
        video_filter,
        "-map",
        "[v]",
    ]

    if has_audio:
        audio_filter = (
            f"loudnorm=I=-14:TP=-1.5:LRA=11,"
            f"afade=t=in:st=0:d=0.03,"
            f"afade=t=out:st={fade_out:.3f}:d=0.05,"
            f"aresample=48000"
        )
        cmd += ["-map", "0:a:0", "-af", audio_filter, "-c:a", "aac", "-b:a", "192k", "-ac", "2"]

    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-r",
        str(fps),
        "-movflags",
        "+faststart",
        "-max_muxing_queue_size",
        "1024",
        str(out_path),
    ]
    return cmd


def render_clip(
    meta: SourceMeta,
    clip: Clip,
    ass_path: Path,
    out_path: Path,
    cfg: Config,
    index: int,
    total: int,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(
        Path(meta.path),
        clip,
        ass_path,
        out_path,
        cfg,
        has_audio=meta.has_audio,
    )
    log(
        f"  [{index}/{total}] {fmt_time(clip.start)} → {fmt_time(clip.end)} "
        f"({clip.duration:.1f}s)  {out_path.name}"
    )
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        detail = (result.stderr or "").strip()
        raise RuntimeError(f"ffmpeg failed for {out_path.name}:\n{detail[-3000:]}")
    if not out_path.is_file() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"ffmpeg produced an empty file: {out_path}")
    return out_path
