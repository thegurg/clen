from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Config, log
from .face import CropPlan
from .layout import Layout
from .models import Clip, SourceMeta, fmt_time
from .split import SplitSource
from .stickers import Sticker, resolve_slot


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


def _sticker_chain(
    cfg: Config,
    sticker: Sticker,
    in_label: str,
    out_label: str,
    duration: float,
    input_idx: int,
    layout: Layout,
) -> str:
    width = layout.width
    fps = int(cfg.get("render.fps", 30))
    side = int(cfg.get("render.sticker_margin", 48))
    bottom = int(cfg.get("render.sticker_margin_bottom", 260))
    px = max(32, int(round(width * sticker.scale)))

    start = max(0.0, sticker.start)
    end = duration if sticker.end <= start else min(duration, sticker.end)
    start = min(start, max(0.0, end - 0.1))
    fade = max(0.0, min(sticker.fade, max(0.0, (end - start) / 2)))

    chain = [f"[{input_idx}:v]fps={fps},format=rgba,scale={px}:-1"]
    if sticker.opacity < 1.0:
        chain.append(f"colorchannelmixer=aa={sticker.opacity:.3f}")
    if fade > 0:
        chain.append(f"fade=t=in:st={start:.3f}:d={fade:.3f}:alpha=1")
        chain.append(f"fade=t=out:st={end - fade:.3f}:d={fade:.3f}:alpha=1")
    chain.append("setsar=1[stk]")

    slot = resolve_slot(sticker, layout)
    if slot == "top-right":
        x, y = f"W-w-{side}", f"{side}"
    elif slot == "bottom-left":
        x, y = f"{side}", f"H-h-{bottom}"
    elif slot == "bottom-right":
        x, y = f"W-w-{side}", f"H-h-{bottom}"
    else:
        x, y = f"{side}", f"{side}"

    pre = ",".join(chain)
    overlay = (
        f"[{in_label}][stk]overlay=x={x}:y={y}:"
        f"enable='between(t,{start:.3f},{end:.3f})'[{out_label}]"
    )
    return f"{pre};{overlay}"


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
    sticker: Sticker | None = None,
) -> list[str]:
    width = layout.width if layout else int(cfg.get("render.width", 1080))
    height = layout.height if layout else int(cfg.get("render.height", 1920))
    fps = int(cfg.get("render.fps", 30))
    crf = int(cfg.get("render.crf", 20))
    preset = str(cfg.get("render.preset", "veryfast"))

    duration = max(0.1, clip.duration)
    fade_out = max(0.0, duration - 0.05)
    single_layout = Layout(width, height, height, 0, "bottom", False)

    split_active = split is not None and layout is not None and layout.split
    parts: list[str] = []
    if split_active:
        assert layout is not None
        parts += [
            _main_chain(cfg, plan, width, layout.main_height),
            _second_chain(cfg, width, layout.second_height),
        ]
        if layout.position == "top":
            parts.append("[s0][v0]vstack=inputs=2[v1]")
        else:
            parts.append("[v0][s0]vstack=inputs=2[v1]")
        base = "v1"
    else:
        parts.append(_main_chain(cfg, plan, width, height))
        base = "v0"

    if sticker is not None:
        input_idx = 2 if split_active else 1
        parts.append(
            _sticker_chain(
                cfg,
                sticker,
                base,
                "vs",
                duration,
                input_idx,
                layout or single_layout,
            )
        )
        base = "vs"

    parts.append(_subs(cfg, ass_path, base))
    video_filter = ";".join(parts)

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

    if sticker is not None:
        cmd += ["-loop", "1", "-framerate", str(fps), "-i", str(sticker.path)]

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
    sticker: Sticker | None = None,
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
        sticker=sticker,
    )
    mode = plan.mode if plan else "blur"
    if split is not None and layout is not None and layout.split:
        mode += f"+split({layout.position})"
    if sticker is not None:
        mode += f"+sticker({sticker.id})"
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
