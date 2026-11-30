from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict[str, Any] = {
    "general": {
        "output_dir": "~/Videos/clipper",
        "cache_dir": "cache",
        "keep_source": False,
        "flat_output": False,
    },
    "download": {
        "format": "bv*[height<=%H][ext=mp4]+ba[ext=m4a]/b[height<=%H][ext=mp4]/bv*[height<=%H]+ba/b[height<=%H]/bv*+ba/b",
        "max_height": 1080,
        "cookies_from_browser": "",
    },
    "transcribe": {
        "model": "small.en",
        "language": "en",
        "compute_type": "int8",
        "beam_size": 5,
        "vad": True,
    },
    "select": {
        "provider": "heuristic",
        "profile": "talk",
        "clips": 3,
        "min_sec": 30.0,
        "max_sec": 60.0,
        "step_sec": 4.0,
    },
    "llm": {
        "groq": {
            "base_url": "https://api.groq.com/openai/v1",
            "model": "openai/gpt-oss-120b",
            "api_key_env": "GROQ_API_KEY",
            "reasoning_effort": "low",
        },
        "ollama": {
            "base_url": "http://localhost:11434/v1",
            "model": "qwen3:8b",
            "api_key_env": "OLLAMA_API_KEY",
        },
    },
    "render": {
        "reframe": "face",
        "face_fps": 5,
        "face_smooth": 0.8,
        "face_min_score": 0.6,
        "face_min_coverage": 0.35,
        "face_sharpen": 0.35,
        "zoom": True,
        "zoom_target": 0.33,
        "zoom_max": 1.35,
        "layout": "single",
        "split_ratio": 0.30,
        "split_position": "bottom",
        "split_dir": "assets/split",
        "split_file": "",
        "split_fit": "cover",
        "split_brightness": 0.0,
        # Sponsor sticker overlay (PNG). Off by default.
        "stickers": False,
        "stickers_dir": "assets/stickers",
        "sticker_file": "",
        "sticker_slot": "top-left",
        "sticker_scale": 0.18,
        "sticker_opacity": 1.0,
        "sticker_start": 0.0,
        "sticker_end": 0.0,
        "sticker_fade": 0.25,
        "sticker_margin": 48,
        "sticker_margin_bottom": 260,
        "sticker_disclosure": "Ad",
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "crf": 20,
        "preset": "veryfast",
        "blur_sigma": 6,
        "background_brightness": -0.12,
        "font": "Anton",
        "font_size": 84,
        "uppercase": True,
        "font_color": "&H00FFFFFF",
        "highlight_color": "&H0000D4FF",
        "outline_color": "&H00000000",
        "outline": 6,
        "shadow": 2,
        "margin_v": 300,
        "max_words_per_cue": 3,
        "max_chars_per_cue": 24,
    },
}


def log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE, # comments, optional quotes."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


class Config:
    def __init__(self, data: dict[str, Any], root: Path):
        self.data = data
        self.root = root

    def __getitem__(self, dotted: str) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            cur = cur[part]
        return cur

    def get(self, dotted: str, default: Any = None) -> Any:
        try:
            return self[dotted]
        except (KeyError, TypeError):
            return default

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self.data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    def path(self, dotted: str, default: str | None = None) -> Path:
        raw = self.get(dotted, default)
        if raw is None:
            raise KeyError(f"missing path config: {dotted}")
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else self.root / p

    def api_key(self, provider: str) -> str | None:
        env_name = self.get(f"llm.{provider}.api_key_env", f"{provider.upper()}_API_KEY")
        return os.environ.get(str(env_name)) or None

    def fonts_dir(self) -> Path:
        return self.root / "assets" / "fonts"


def load_config(path: str | Path | None = None) -> Config:
    root = ROOT
    load_dotenv(root / ".env")

    cfg_path = Path(path).expanduser() if path else root / "config.toml"
    data = DEFAULTS
    if cfg_path.is_file():
        with cfg_path.open("rb") as fh:
            data = _deep_merge(DEFAULTS, tomllib.load(fh))
    return Config(data, root)
