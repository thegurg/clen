from __future__ import annotations

import argparse
import os
import sys

from .config import load_config, log
from .pipeline import STAGES, run
from .util import ClipperError

__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clip",
        description="Give a link, get vertical shorts. Fully local.",
    )
    parser.add_argument("url", nargs="?", help="video URL (YouTube, and anything yt-dlp supports)")
    parser.add_argument("--file", "-f", help="use a local video file instead of a URL")

    parser.add_argument("--clips", type=int, help="how many clips to cut (default: config)")
    parser.add_argument("--min", type=float, help="minimum clip length in seconds")
    parser.add_argument("--max", type=float, help="maximum clip length in seconds")
    parser.add_argument(
        "--provider",
        choices=["heuristic", "groq", "ollama"],
        help="how to pick moments (default: heuristic)",
    )
    parser.add_argument(
        "--profile",
        choices=["talk", "gameplay"],
        help="moment profile: talking-head/hooks or gameplay/action peaks",
    )
    parser.add_argument("--model", help="whisper model, e.g. small.en / medium.en")
    parser.add_argument("--language", help="source language code, or 'auto'")
    parser.add_argument("--max-height", type=int, help="cap download height, e.g. 720")

    parser.add_argument("--dry-run", action="store_true", help="select moments only, no render")
    parser.add_argument(
        "--from",
        dest="start_stage",
        choices=STAGES,
        default="download",
        help="resume from a stage using cached files",
    )
    parser.add_argument("--keep-source", action="store_true", help="keep the downloaded source")
    parser.add_argument("--output", help="output directory (default: ~/Videos/clipper)")
    parser.add_argument(
        "--flat",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="put clips straight into the output dir instead of a per-video subfolder",
    )
    parser.add_argument("--config", help="path to config.toml")

    parser.add_argument("--font", help="subtitle font family (see assets/fonts)")
    parser.add_argument(
        "--reframe",
        choices=["face", "blur", "center"],
        help="vertical framing: follow the face, blurred background, or center crop",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="show the whole frame on a blurred background (no face crop, no zoom)",
    )
    parser.add_argument(
        "--zoom",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="auto-zoom when the face is small (use --no-zoom to keep the full-height crop)",
    )
    parser.add_argument(
        "--split",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stack a second (muted) video under the main one, ADHD-style",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        help="height share of the second video, 0.15–0.70 (default 0.30)",
    )
    parser.add_argument("--split-file", help="use one specific video as the second one")
    parser.add_argument("--split-dir", help="folder with loop videos (default: assets/split)")
    parser.add_argument(
        "--split-position",
        choices=["bottom", "top"],
        help="where the second video goes (default: bottom)",
    )
    parser.add_argument(
        "--split-fit",
        choices=["cover", "contain"],
        help="fill the strip by cropping (cover) or letterbox it (contain)",
    )
    parser.add_argument(
        "--split-brightness",
        type=float,
        help="darken the second video, e.g. -0.1 (default: 0)",
    )
    parser.add_argument(
        "--stickers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="overlay a sponsor sticker from assets/stickers (default: off)",
    )
    parser.add_argument("--sticker", help="one specific PNG sticker; implies --stickers")
    parser.add_argument("--stickers-dir", help="folder with sticker PNGs (default: assets/stickers)")
    parser.add_argument(
        "--sticker-slot",
        choices=["top-left", "top-right", "bottom-left", "bottom-right"],
        help="where the sticker sits (default: top-left)",
    )
    parser.add_argument("--preset", help="x264 preset (veryfast is a good default)")
    parser.add_argument("--crf", type=int, help="x264 quality (lower = better, default 20)")
    parser.add_argument("--api-key", help="API key for the selected LLM provider")
    parser.add_argument("--version", action="version", version=f"clipper {__version__}")
    return parser


def apply_overrides(cfg, args: argparse.Namespace) -> None:
    layout = None
    if args.split is True:
        layout = "split"
    elif args.split is False:
        layout = "single"

    pairs = [
        ("select.clips", args.clips),
        ("select.min_sec", args.min),
        ("select.max_sec", args.max),
        ("select.provider", args.provider),
        ("select.profile", args.profile),
        ("transcribe.model", args.model),
        ("transcribe.language", args.language),
        ("download.max_height", args.max_height),
        ("general.keep_source", True if args.keep_source else None),
        ("general.output_dir", args.output),
        ("general.flat_output", args.flat),
        ("render.font", args.font),
        ("render.reframe", args.reframe),
        ("render.zoom", args.zoom),
        ("render.layout", layout),
        ("render.split_ratio", args.split_ratio),
        ("render.split_file", args.split_file),
        ("render.split_dir", args.split_dir),
        ("render.split_position", args.split_position),
        ("render.split_fit", args.split_fit),
        ("render.split_brightness", args.split_brightness),
        ("render.stickers", args.stickers),
        ("render.sticker_file", args.sticker),
        ("render.stickers_dir", args.stickers_dir),
        ("render.sticker_slot", args.sticker_slot),
        ("render.preset", args.preset),
        ("render.crf", args.crf),
    ]
    for key, value in pairs:
        if value is not None:
            cfg.set(key, value)

    if args.sticker:
        # A specific file is only useful if the overlay is enabled.
        cfg.set("render.stickers", True)

    if args.full:
        # Whole frame, letterboxed on a blurred background: no crop, no zoom.
        cfg.set("render.reframe", "blur")
        cfg.set("render.zoom", False)

    if args.api_key:
        provider = str(cfg.get("select.provider", "groq"))
        env_name = cfg.get(f"llm.{provider}.api_key_env", f"{provider.upper()}_API_KEY")
        os.environ[str(env_name)] = args.api_key


def _clean_arg(value: str | None) -> str | None:
    """Tolerate pasted URLs wrapped in quotes: ./clip "'https://...'"."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value or None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    url = _clean_arg(args.url)
    file = _clean_arg(args.file)
    if not url and not file:
        parser.print_help()
        log("")
        log("example: ./clip \"https://www.youtube.com/watch?v=...\"")
        return 2

    cfg = load_config(args.config)
    apply_overrides(cfg, args)

    log("clipper · link → shorts")
    try:
        return run(
            cfg,
            url=url,
            file=file,
            dry_run=args.dry_run,
            start_stage=args.start_stage,
        )
    except KeyboardInterrupt:
        log("\ninterrupted")
        return 130
    except (ClipperError, RuntimeError) as exc:
        log(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
