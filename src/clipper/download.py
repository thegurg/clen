from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import Config, log
from .models import SourceMeta
from .util import ClipperError, media_info, require_tool, run


def _ytdlp_json(url: str, cookies: str) -> dict:
    cmd = ["yt-dlp", "-J", "--no-warnings", "--no-playlist"]
    if cookies:
        cmd += ["--cookies-from-browser", cookies]
    cmd.append(url)
    result = run(cmd)
    data = json.loads(result.stdout)
    if "entries" in data and data["entries"]:
        data = data["entries"][0]
    return data


def probe(url: str, cfg: Config) -> dict:
    require_tool("yt-dlp")
    cookies = str(cfg.get("download.cookies_from_browser") or "")
    return _ytdlp_json(url, cookies)


def _format_selector(cfg: Config) -> str:
    max_height = int(cfg.get("download.max_height") or 0)
    template = str(cfg.get("download.format"))
    if max_height > 0:
        return template.replace("%H", str(max_height))
    # No height cap: drop the constraint and keep the same fallback chain.
    parts = []
    for part in template.split("/"):
        part = part.replace("[height<=%H]", "")
        parts.append(part)
    return "/".join(parts)


def download(url: str, dest_dir: Path, cfg: Config, info: dict | None = None) -> Path:
    require_tool("yt-dlp")
    dest_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(
        [p for p in dest_dir.glob("source.*") if p.suffix.lower() not in {".part", ".ytdl"}],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if existing:
        log(f"  source already cached: {existing[0].name}")
        return existing[0]

    cmd = [
        "yt-dlp",
        "-f",
        _format_selector(cfg),
        "-o",
        str(dest_dir / "source.%(ext)s"),
        "--merge-output-format",
        "mp4",
        "--no-playlist",
        "--no-warnings",
        "--no-progress",
        "--retries",
        "5",
        "--fragment-retries",
        "5",
    ]
    cookies = str(cfg.get("download.cookies_from_browser") or "")
    if cookies:
        cmd += ["--cookies-from-browser", cookies]
    cmd.append(url)

    log("  downloading...")
    result = run(cmd, capture=True)
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines()[-3:]:
            log(f"  {line}")

    files = [p for p in dest_dir.glob("source.*") if p.suffix.lower() not in {".part", ".ytdl"}]
    if not files:
        raise ClipperError(f"download finished but no file found in {dest_dir}")
    files.sort(key=lambda p: (p.suffix.lower() != ".mp4", -p.stat().st_size))
    return files[0]


def local_source(path: Path) -> SourceMeta:
    if not path.is_file():
        raise ClipperError(f"file not found: {path}")
    meta = media_info(path)
    digest = hashlib.sha1(f"{path.resolve()}:{path.stat().st_size}:{int(path.stat().st_mtime)}".encode()).hexdigest()
    meta.id = digest[:12]
    meta.local = True
    meta.path = str(path.resolve())
    return meta


def fetch(url: str | None, file: str | None, cache_root: Path, cfg: Config) -> SourceMeta:
    if file:
        log("▸ source: local file")
        return local_source(Path(file).expanduser())

    if not url:
        raise ClipperError("pass a URL or --file")

    log("▸ probing link")
    info = probe(url, cfg)
    video_id = str(info.get("id") or "video")
    dest = cache_root / video_id

    title = str(info.get("title") or video_id)
    duration = float(info.get("duration") or 0.0)
    log(f"  {title}  ({duration / 60:.1f} min)")

    log("▸ downloading")
    source = download(url, dest, cfg, info)

    meta = media_info(source)
    meta.id = video_id
    meta.title = title
    meta.url = url
    meta.uploader = str(info.get("uploader") or "")
    meta.local = False
    meta.path = str(source)

    # Keep the probe duration when the container reports something odd.
    if duration > 0 and (meta.duration <= 0 or abs(meta.duration - duration) > 5):
        meta.duration = duration

    log(f"  saved {source.name} ({source.stat().st_size / 1e6:.0f} MB, {meta.width}x{meta.height})")
    return meta
