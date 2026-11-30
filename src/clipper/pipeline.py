from __future__ import annotations

import json
import time
from pathlib import Path

from . import face, layout as layout_mod, llm, split as split_mod, stickers as stickers_mod, subtitles, transcribe
from .config import Config, log
from .download import fetch, local_source, probe
from .models import Clip, SourceMeta, Transcript, fmt_time
from .render import render_clip
from .stickers import Sticker
from .util import ClipperError, media_info, slugify

STAGES = ["download", "transcribe", "select", "render"]


def _save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cached_meta(url: str | None, file: str | None, cfg: Config) -> SourceMeta:
    if file:
        meta = local_source(Path(file).expanduser())
    elif url:
        info = probe(url, cfg)
        video_id = str(info.get("id") or "video")
        meta = SourceMeta(
            id=video_id,
            title=str(info.get("title") or video_id),
            duration=float(info.get("duration") or 0.0),
            path="",
            url=url,
            uploader=str(info.get("uploader") or ""),
        )
    else:
        raise ClipperError("pass a URL or --file")
    return meta


def _print_clips(clips: list[Clip], meta: SourceMeta) -> None:
    log("")
    log(f"  {len(clips)} clip(s) selected from “{meta.title}”")
    log("")
    for idx, clip in enumerate(clips, 1):
        log(f"  {idx}. {fmt_time(clip.start)} → {fmt_time(clip.end)}  ({clip.duration:.1f}s)  score {clip.score:.2f}")
        log(f"     {clip.title}")
        if clip.reason:
            log(f"     {clip.reason}")
        log("")


def _write_notes(
    out_dir: Path,
    clips: list[Clip],
    meta: SourceMeta,
    prefix: str = "",
    sponsors: dict[int, Sticker] | None = None,
) -> None:
    sponsors = sponsors or {}
    lines = [f"SOURCE: {meta.title}", f"URL: {meta.url or meta.path}", ""]
    for idx, clip in enumerate(clips, 1):
        lines += [
            f"CLIP {idx:02d}  {fmt_time(clip.start)} → {fmt_time(clip.end)}  ({clip.duration:.1f}s)",
            f"file: {prefix}clip_{idx:02d}.mp4",
            f"title: {clip.title}",
            f"caption: {clip.caption}",
            f"hashtags: {' '.join(clip.hashtags)}",
        ]
        sponsor = sponsors.get(idx)
        if sponsor is not None:
            lines.append(f"sponsor: {sponsor.id}")
            if sponsor.link:
                lines.append(f"link: {sponsor.link}")
            if sponsor.disclosure:
                lines.append(f"disclosure: {sponsor.disclosure}")
        lines.append("")
    (out_dir / f"{prefix}clips.txt").write_text("\n".join(lines), encoding="utf-8")
    _save_json(
        out_dir / f"{prefix}clips.json",
        {"source": meta.to_dict(), "clips": [c.to_dict() for c in clips]},
    )


def run(
    cfg: Config,
    *,
    url: str | None = None,
    file: str | None = None,
    dry_run: bool = False,
    start_stage: str = "download",
) -> int:
    started = time.time()
    if start_stage not in STAGES:
        raise ClipperError(f"unknown stage '{start_stage}', expected one of {', '.join(STAGES)}")
    stage_idx = STAGES.index(start_stage)

    cache_root = cfg.path("general.cache_dir")
    output_root = cfg.path("general.output_dir")
    cache_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    # ── meta + source ────────────────────────────────────────────────────
    if stage_idx == 0:
        meta = fetch(url, file, cache_root, cfg)
    else:
        meta = _cached_meta(url, file, cfg)
        cached_source = Path(meta.path) if meta.path else None
        if not cached_source or not cached_source.is_file():
            # Try the cache directory from a previous run.
            candidate_dir = cache_root / meta.id
            files = sorted(
                [p for p in candidate_dir.glob("source.*") if p.suffix.lower() not in {".part", ".ytdl"}],
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            if files:
                meta.path = str(files[0])
                info = media_info(files[0])
                meta.width, meta.height, meta.has_audio = info.width, info.height, info.has_audio
                if not meta.duration:
                    meta.duration = info.duration
            else:
                log(f"  no cached source for '{meta.id}'")

    work_dir = cache_root / meta.id
    work_dir.mkdir(parents=True, exist_ok=True)
    source = Path(meta.path)
    source_ok = source.is_file()
    if not source_ok and (stage_idx <= 1 or (stage_idx <= 3 and not dry_run)):
        raise ClipperError(f"source file missing: {source}")

    _save_json(work_dir / "meta.json", meta.to_dict())

    # ── transcript ───────────────────────────────────────────────────────
    profile = str(cfg.get("select.profile", "talk")).lower()
    allow_silent = profile == "gameplay"
    transcript_path = work_dir / "transcript.json"
    if stage_idx <= 1:
        if not meta.has_audio:
            if not allow_silent:
                raise ClipperError(
                    "source has no audio track — use --profile gameplay to cut silently"
                )
            log("  no audio track — clips will be spread evenly")
            transcript = Transcript(language="en", duration=meta.duration, words=[])
        else:
            transcript = transcribe.transcribe(source, cfg, allow_empty=allow_silent)
            if not transcript.duration:
                transcript.duration = meta.duration
        transcribe.save(transcript, transcript_path)
    else:
        if not transcript_path.is_file():
            raise ClipperError(f"no cached transcript at {transcript_path} — run without --from first")
        transcript = transcribe.load(transcript_path)
        if not transcript.duration and meta.duration:
            transcript.duration = meta.duration
        log(f"▸ transcript: {len(transcript.words)} words")

    # ── clip selection ───────────────────────────────────────────────────
    clips_path = work_dir / "clips.json"
    if stage_idx <= 2:
        log("▸ selecting moments")
        clips = llm.select(transcript, cfg, source if source_ok else None)
        _save_json(clips_path, [c.to_dict() for c in clips])
    else:
        if not clips_path.is_file():
            raise ClipperError(f"no cached clips at {clips_path} — run without --from first")
        clips = [Clip.from_dict(d) for d in _load_json(clips_path)]
        log(f"▸ clips: {len(clips)} cached")

    if not clips:
        raise ClipperError("no clips selected")

    _print_clips(clips, meta)

    # ── output ───────────────────────────────────────────────────────────
    slug = f"{slugify(meta.title)}-{meta.id[:6]}"
    if bool(cfg.get("general.flat_output", False)):
        out_dir = output_root
        prefix = f"{slug}_"
    else:
        out_dir = output_root / slug
        prefix = ""
    out_dir.mkdir(parents=True, exist_ok=True)
    sponsors: dict[int, Sticker] = {}

    if dry_run:
        layout_on = str(cfg.get("render.layout", "single")).lower() == "split"
        preview_layout = layout_mod.compute(cfg, layout_on)
        last_sticker = None
        for idx in range(1, len(clips) + 1):
            sticker = stickers_mod.pick(cfg, idx, preview_layout, exclude=last_sticker)
            if sticker is not None:
                sponsors[idx] = sticker
                last_sticker = sticker.id
        _write_notes(out_dir, clips, meta, prefix, sponsors=sponsors)
        log(f"dry run: no render. notes → {out_dir / f'{prefix}clips.txt'}")
        return 0

    if stage_idx <= 3:
        log("▸ rendering")
        last_sticker = None
        for idx, clip in enumerate(clips, 1):
            split_src = split_mod.pick(cfg, idx, clip.duration)
            lay = layout_mod.compute(cfg, split_src is not None)
            sticker = stickers_mod.pick(cfg, idx, lay, exclude=last_sticker)
            if sticker is not None:
                sponsors[idx] = sticker
                last_sticker = sticker.id
            ass_path = work_dir / f"clip_{idx:02d}.ass"
            base_margin = int(cfg.get("render.margin_v", 300))
            subtitles.build(
                transcript.words,
                clip.start,
                clip.end,
                cfg,
                ass_path,
                margin_v=lay.subtitle_margin(base_margin),
            )
            plan = face.plan_crop(meta, clip, cfg, lay.width, lay.main_height)
            render_clip(
                meta,
                clip,
                ass_path,
                out_dir / f"{prefix}clip_{idx:02d}.mp4",
                cfg,
                idx,
                len(clips),
                plan=plan,
                split=split_src,
                layout=lay,
                sticker=sticker,
            )
        _write_notes(out_dir, clips, meta, prefix, sponsors=sponsors)

    if not bool(cfg.get("general.keep_source", False)) and not meta.local:
        try:
            source.unlink(missing_ok=True)
            log(f"  removed source ({source.name})")
        except OSError:
            pass

    elapsed = time.time() - started
    log("")
    log(f"done in {elapsed / 60:.1f} min → {out_dir}")
    for idx in range(1, len(clips) + 1):
        clip_path = out_dir / f"{prefix}clip_{idx:02d}.mp4"
        if clip_path.is_file():
            log(f"  {clip_path.name}  {clip_path.stat().st_size / 1e6:.1f} MB")
    log(f"  {prefix}clips.txt")
    return 0
