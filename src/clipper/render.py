from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config, log
from .face import CropPlan
from .layout import Layout
from .models import Clip, SourceMeta, fmt_time
from .split import SplitSource


def _esc(path: Path) -> str:
    s = str(path)
    for ch in ("\\", ":", ",", "'", "[", "]", ";", " "):
        s = s.replace(ch, "\\" + ch)
    return s


def _blur_chain(cfg: Config, width: int, height: int, label: str = "v0") -> str:
    sigma = float(cfg.get("render.blur_sigma", 6))
    brightness = float(cfg.get("render.background_brightness", -0.12))
    bw, bh = max(2, width // 4), max(2, height // 4)
    return (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase,"
        f"crop={bw}:{bh},gblur=sigma={sigma},"
        f"eq=brightness={brightness}:saturation=1.05,"
        f"scale={width}:{height}[bgv];"
        f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[fgv];"
        f"[bgv][fgv]overlay=(W-w)/2:(H-h)/2[{label}]"
    )


def _crop_chain(cfg: Config, plan: CropPlan, width: int, height: int, label: str = "v0") -> str:
    sharpen = float(cfg.get("render.face_sharpen", 0.35))
    chain = (
        f"[0:v]crop=w={plan.width}:h={plan.height}"
        f":x='{plan.x_expr}':y='{plan.y_expr}',"
        f"scale={width}:{height}:flags=lanczos,setsar=1"
    )
    if sharpen > 0:
        chain += f",unsharp=5:5:{sharpen:.2f}:5:5:0"
    return f"{chain}[{label}]"


def _second_chain(cfg: Config, width: int, height: int, label: str = "s0") -> str:
    fps = int(cfg.get("render.fps", 30))
    brightness = float(cfg.get("render.split_brightness", 0.0))
    fit = str(cfg.get("render.split_fit", "cover")).lower()

    if fit == "contain":
        bw, bh = max(2, width // 4), max(2, height // 4)
        return (
            f"[1:v]split=2[sbg][sfg];"
            f"[sbg]scale={bw}:{bh}:force_original_aspect_ratio=increase,"
            f"crop={bw}:{bh},gblur=sigma=6,eq=brightness=-0.12,"
            f"scale={width}:{height}[sbgv];"
            f"[sfg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"setsar=1,fps={fps}[sfgv];"
            f"[sbgv][sfgv]overlay=(W-w)/2:(H-h)/2[{label}]"
        )

    chain = (
        f"[1:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps}"
    )
    if abs(brightness) > 1e-3:
        chain += f",eq=brightness={brightness:.3f}"
    return f"{chain}[{label}]"


def _subs(cfg: Config, ass_path: Path, in_label: str) -> str:
    return (
        f"[{in_label}]subtitles=filename={_esc(ass_path)}:"
        f"fontsdir={_esc(cfg.fonts_dir())}[v]"
    )


def _main_chain(cfg: Config, plan: CropPlan | None, width: int, height: int) -> str:
    if plan is not None and plan.mode in {"face", "center"} and plan.width > 0:
        return _crop_chain(cfg, plan, width, height)
    return _blur_chain(cfg, width, height)


def build_command(
    source: Path,
    clip: Clip,
    ass_path: Path,
    out_path: Path,
    cfg: Config,
    has_audio: bool = True,
    plan: CropPlan | None = None,
    split: SplitSource | None = None,
    layout: Layout | None = None,
) -> list[str]:
    width = layout.width if layout else int(cfg.get("render.width", 1080))
    height = layout.height if layout else int(cfg.get("render.height", 1920))
    fps = int(cfg.get("render.fps", 30))
    crf = int(cfg.get("render.crf", 20))
    preset = str(cfg.get("render.preset", "veryfast"))

    split_active = split is not None and layout is not None and layout.split
    if split_active:
        assert layout is not None
        main = _main_chain(cfg, plan, width, layout.main_height)
        second = _second_chain(cfg, width, layout.second_height)
        if layout.position == "top":
            stack = "[s0][v0]vstack=inputs=2[v1]"
        else:
            stack = "[v0][s0]vstack=inputs=2[v1]"
        video_filter = f"{main};{second};{stack};{_subs(cfg, ass_path, 'v1')}"
    else:
        main = _main_chain(cfg, plan, width, height)
        video_filter = f"{main};{_subs(cfg, ass_path, 'v0')}"

    duration = max(0.1, clip.duration)
    fade_out = max(0.0, duration - 0.05)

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
    ]

    if split_active:
        assert split is not None
        cmd += [
            "-stream_loop",
            "-1",
            "-ss",
            f"{split.start:.3f}",
            "-i",
            str(split.path),
        ]

    cmd += ["-filter_complex", video_filter, "-map", "[v]"]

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
        "-t",
        f"{duration:.3f}",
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
    plan: CropPlan | None = None,
    split: SplitSource | None = None,
    layout: Layout | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(
        Path(meta.path),
        clip,
        ass_path,
        out_path,
        cfg,
        has_audio=meta.has_audio,
        plan=plan,
        split=split,
        layout=layout,
    )
    mode = plan.mode if plan else "blur"
    if split is not None and layout is not None and layout.split:
        mode += f"+split({layout.position})"
    log(
        f"  [{index}/{total}] {fmt_time(clip.start)} → {fmt_time(clip.end)} "
        f"({clip.duration:.1f}s)  {out_path.name}  [{mode}]"
    )
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        detail = (result.stderr or "").strip()
        raise RuntimeError(f"ffmpeg failed for {out_path.name}:\n{detail[-3000:]}")
    if not out_path.is_file() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"ffmpeg produced an empty file: {out_path}")
    return out_path
