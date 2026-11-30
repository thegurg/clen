from __future__ import annotations

from dataclasses import dataclass

from .config import Config


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    main_height: int
    second_height: int
    position: str
    split: bool

    def subtitle_margin(self, base: int) -> int:
        """Keep captions on the main part, just above the split line."""
        if not self.split:
            return base
        scaled = int(round(base * self.main_height / self.height))
        if self.position == "top":
            return scaled
        return self.second_height + scaled


def compute(cfg: Config, split: bool) -> Layout:
    width = int(cfg.get("render.width", 1080))
    height = int(cfg.get("render.height", 1920))
    if not split:
        return Layout(width, height, height, 0, "bottom", False)

    ratio = float(cfg.get("render.split_ratio", 0.30))
    ratio = min(0.70, max(0.15, ratio))
    second = min(_even(height * ratio), height - 2)
    main = height - second

    position = str(cfg.get("render.split_position", "bottom")).lower()
    if position not in {"top", "bottom"}:
        position = "bottom"
    return Layout(width, height, main, second, position, True)
