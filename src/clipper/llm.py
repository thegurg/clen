from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from . import heuristics
from .config import Config, log
from .models import Clip, Transcript, Word, fmt_time

SYSTEM_PROMPT = """You are a short-form video editor. You get a timestamped transcript of a
YouTube video and must pick the moments most likely to go viral as vertical shorts.

Rules:
- Pick moments that stand on their own: a complete thought with a hook in the first 2 seconds.
- Prefer surprising claims, concrete numbers, strong opinions, mistakes, "how/why" explanations.
- Avoid intros, outros, sponsor reads, housekeeping, and mid-sentence starts.
- Respect the requested duration range.
- Return ONLY a JSON array, no prose, no markdown fences.

Each item:
{"start": <seconds>, "end": <seconds>, "hook": "<max 60 chars, English>",
 "title": "<max 60 chars, English>", "caption": "<max 140 chars, English>",
 "hashtags": ["#tag", ...], "score": <0..1>}"""

GAMEPLAY_PROMPT = """You are a short-form video editor working on gameplay, streams, and
reaction footage. You get a timestamped transcript and must pick the moments
most likely to go viral as vertical shorts.

Rules:
- Prefer action peaks, loud reactions, shouting, laughter, clutch plays, funny
  fails, sudden wins/losses, and self-contained surprises.
- Treat transcript lines with heavy punctuation, short exclamations, or abrupt
  topic changes as likely action/reaction beats.
- Avoid calm inventory/menu screens, intros, outros, sponsor reads, and
  mid-sentence starts.
- Respect the requested duration range.
- Return ONLY a JSON array, no prose, no markdown fences.

Each item:
{"start": <seconds>, "end": <seconds>, "hook": "<max 60 chars, English>",
 "title": "<max 60 chars, English>", "caption": "<max 140 chars, English>",
 "hashtags": ["#tag", ...], "score": <0..1>}"""


def _transcript_lines(words: list[Word], start_idx: int, end_idx: int) -> str:
    lines: list[str] = []
    buf: list[str] = []
    buf_start = words[start_idx].start
    for idx in range(start_idx, end_idx):
        w = words[idx]
        if not buf:
            buf_start = w.start
        buf.append(w.text)
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        boundary = (
            nxt is None
            or w.text.rstrip("\"')]”’").endswith((".", "!", "?", "…"))
            or nxt.start - w.end > 0.5
        )
        if boundary and buf:
            lines.append(f"[{fmt_time(buf_start)}] {' '.join(buf)}")
            buf = []
    if buf:
        lines.append(f"[{fmt_time(buf_start)}] {' '.join(buf)}")
    return "\n".join(lines)


def _chunks(words: list[Word], max_chars: int = 24000) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    start = 0
    size = 0
    for idx, w in enumerate(words):
        size += len(w.text) + 1
        if size >= max_chars:
            chunks.append((start, idx + 1))
            start = idx + 1
            size = 0
    if start < len(words):
        chunks.append((start, len(words)))
    return chunks or [(0, len(words))]


def _post(url: str, payload: dict, api_key: str | None, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "clipper/0.1 (local short-form cutter)",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {body[:600]}") from exc


def _parse_json_array(content: str) -> list[dict]:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    start = content.find("[")
    end = content.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("model did not return a JSON array")
    data = json.loads(content[start : end + 1])
    if not isinstance(data, list):
        raise ValueError("expected a JSON array")
    return [item for item in data if isinstance(item, dict)]


def _nearest_word(words: list[Word], t: float) -> int:
    best = 0
    best_delta = float("inf")
    for idx, w in enumerate(words):
        delta = abs(w.start - t)
        if delta < best_delta:
            best_delta = delta
            best = idx
        elif w.start > t + 5:
            break
    return best


def _to_clips(items: list[dict], words: list[Word], cfg: Config) -> list[Clip]:
    min_sec = float(cfg.get("select.min_sec", 30))
    max_sec = float(cfg.get("select.max_sec", 60))
    clips: list[Clip] = []

    for item in items:
        try:
            raw_start = float(item.get("start"))
            raw_end = float(item.get("end"))
        except (TypeError, ValueError):
            continue

        i = _nearest_word(words, raw_start)
        j = _nearest_word(words, raw_end)
        if j <= i:
            continue
        start, end = words[i].start, words[j].end
        duration = end - start
        if duration < min_sec * 0.85 or duration > max_sec * 1.15:
            continue
        if any(heuristics._overlap(start, end, c.start, c.end) > 0.2 for c in clips):
            continue

        text = " ".join(w.text for w in words[i : j + 1])
        title = str(item.get("title") or item.get("hook") or "").strip() or heuristics._title_from(text)
        caption = str(item.get("caption") or "").strip() or heuristics._caption_from(text)
        raw_tags = item.get("hashtags") or []
        tags = [str(t) for t in raw_tags if str(t).strip()]
        tags = [t if t.startswith("#") else f"#{t}" for t in tags][:5]
        if "#shorts" not in [t.lower() for t in tags]:
            tags.append("#shorts")

        clips.append(
            Clip(
                start=round(start, 2),
                end=round(end, 2),
                text=re.sub(r"\s+", " ", text).strip(),
                title=title[:60],
                caption=caption[:140],
                hashtags=tags,
                score=round(float(item.get("score") or 0.0), 4),
                reason="llm",
            )
        )
        if len(clips) >= int(cfg.get("select.clips", 3)):
            break

    clips.sort(key=lambda c: c.start)
    return clips


def _llm_select(transcript: Transcript, cfg: Config, provider: str) -> list[Clip]:
    base_url = str(cfg.get(f"llm.{provider}.base_url")).rstrip("/")
    model = str(cfg.get(f"llm.{provider}.model"))
    api_key = cfg.api_key(provider)
    if provider == "groq" and not api_key:
        raise RuntimeError(f"missing API key: set {cfg.get('llm.groq.api_key_env')} in .env")

    min_sec = float(cfg.get("select.min_sec", 30))
    max_sec = float(cfg.get("select.max_sec", 60))
    want = int(cfg.get("select.clips", 3))
    profile = str(cfg.get("select.profile", "talk")).lower()
    system_prompt = GAMEPLAY_PROMPT if profile == "gameplay" else SYSTEM_PROMPT

    all_items: list[dict] = []
    for chunk_start, chunk_end in _chunks(transcript.words):
        body = _transcript_lines(transcript.words, chunk_start, chunk_end)
        user = (
            f"Profile: {profile}.\n"
            f"Duration range: {min_sec:.0f}-{max_sec:.0f} seconds.\n"
            f"Pick the best {want} moments. Transcript:\n\n{body}"
        )
        payload = {
            "model": model,
            "temperature": 0.4,
            "max_tokens": 2500,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
        }
        reasoning = cfg.get(f"llm.{provider}.reasoning_effort")
        if reasoning:
            payload["reasoning_effort"] = str(reasoning)
        log(f"  asking {provider}:{model} ({len(body)} chars)")
        data = _post(f"{base_url}/chat/completions", payload, api_key)
        content = data["choices"][0]["message"].get("content") or ""
        if not content.strip():
            raise RuntimeError("model returned empty content (reasoning-only response)")
        all_items.extend(_parse_json_array(content))

    all_items.sort(key=lambda it: float(it.get("score") or 0), reverse=True)
    return _to_clips(all_items, transcript.words, cfg)


def select(transcript: Transcript, cfg: Config, source: Path | None = None) -> list[Clip]:
    provider = str(cfg.get("select.provider", "heuristic")).lower()
    if provider in {"heuristic", "none", "off"}:
        return heuristics.select(transcript, cfg, source)

    if not transcript.words:
        # Nothing for the model to read; audio energy is the only signal left.
        log(f"  no speech — using audio heuristics instead of {provider}")
        return heuristics.select(transcript, cfg, source)

    try:
        clips = _llm_select(transcript, cfg, provider)
        if clips:
            log(f"  {provider} picked {len(clips)} clip(s)")
            return clips
        log(f"  {provider} returned no usable clips, falling back to heuristics")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError, RuntimeError) as exc:
        log(f"  {provider} failed ({exc}); falling back to heuristics")

    return heuristics.select(transcript, cfg, source)
