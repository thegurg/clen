from __future__ import annotations

import random
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import Config, log
from .layout import Layout

SLOTS = {"top-left", "top-right", "bottom-left", "bottom-right"}
IMAGE_SUFFIXES = {".png"}


@dataclass(frozen=True)
class Sticker:
    id: str
    path: Path
    slot: str
    scale: float
    opacity: float
    start: float
    end: float
    fade: float
    weight: float = 1.0
    link: str = ""
    disclosure: str = ""


def _number(item: dict, key: str, fallback: float) -> float:
    try:
        return float(item.get(key, fallback))
    except (TypeError, ValueError):
        return fallback


def _make(path: Path, item: dict, cfg: Config) -> Sticker | None:
    if not path.is_file():
        log(f"  stickers: file not found: {path.name}")
        return None
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        log(f"  stickers: unsupported format: {path.name} (use PNG)")
        return None

    slot = str(item.get("slot", cfg.get("render.sticker_slot", "top-left"))).lower()
    if slot not in SLOTS:
        slot = "top-left"

    return Sticker(
        id=str(item.get("id") or path.stem),
        path=path,
        slot=slot,
        scale=max(0.04, min(0.60, _number(item, "scale", float(cfg.get("render.sticker_scale", 0.18))))),
        opacity=max(0.0, min(1.0, _number(item, "opacity", float(cfg.get("render.sticker_opacity", 1.0))))),
        start=max(0.0, _number(item, "start", float(cfg.get("render.sticker_start", 0.0)))),
        end=max(0.0, _number(item, "end", float(cfg.get("render.sticker_end", 0.0)))),
        fade=max(0.0, _number(item, "fade", float(cfg.get("render.sticker_fade", 0.25)))),
        weight=max(0.01, _number(item, "weight", 1.0)),
        link=str(item.get("link") or ""),
        disclosure=str(item.get("disclosure") or cfg.get("render.sticker_disclosure", "Ad")),
    )


def catalog(cfg: Config) -> list[Sticker]:
    folder = cfg.path("render.stickers_dir", "assets/stickers")
    entries: list[dict] = []

    manifest = folder / "stickers.toml"
    if manifest.is_file():
        try:
            with manifest.open("rb") as fh:
                data = tomllib.load(fh)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            log(f"  stickers: cannot read {manifest.name} ({exc}) → skipping")
            return []
        entries = [item for item in data.get("sticker", []) if isinstance(item, dict)]

    specific = str(cfg.get("render.sticker_file", "") or "").strip()
    if specific:
        path = Path(specific).expanduser()
        if not path.is_absolute():
            path = cfg.root / path
        item: dict = {}
        for entry in entries:
            name = str(entry.get("file") or "").strip()
            if name and (folder / name).resolve() == path.resolve():
                item = entry
                break
        sticker = _make(path, item, cfg)
        return [sticker] if sticker else []

    if entries:
        out: list[Sticker] = []
        for item in entries:
            if item.get("enabled", True) is False:
                continue
            name = str(item.get("file") or "").strip()
            if not name:
                continue
            sticker = _make(folder / name, item, cfg)
            if sticker:
                out.append(sticker)
        return out

    # No manifest: every PNG in the folder is a sticker with default settings.
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    return [s for s in (_make(p, {}, cfg) for p in files) if s]


def resolve_slot(sticker: Sticker, layout: Layout) -> str:
    """Bottom slots collide with subtitles / phone UI in split mode."""
    if layout.split and sticker.slot.startswith("bottom"):
        return "top-left"
    return sticker.slot


def pick(
    cfg: Config,
    index: int,
    layout: Layout,
    exclude: str | None = None,
) -> Sticker | None:
    if not bool(cfg.get("render.stickers", False)):
        return None

    options = catalog(cfg)
    if not options:
        log(f"  stickers: none found in {cfg.path('render.stickers_dir')} → skipping")
        return None

    # Keep adjacent clips from showing the same sticker when there is a choice.
    usable = [s for s in options if s.id != exclude] or options
    rng = random.Random(index * 7919)
    total = sum(s.weight for s in usable)
    roll = rng.uniform(0.0, total)
    for sticker in usable:
        roll -= sticker.weight
        if roll <= 0:
            return sticker
    return usable[-1]
