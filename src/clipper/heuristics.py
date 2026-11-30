from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, log
from .models import Clip, Transcript, Word, fmt_time

HOOK_WORDS = {
    "why", "how", "secret", "mistake", "never", "always", "actually", "because",
    "truth", "nobody", "everyone", "best", "worst", "free", "money", "stop",
    "started", "learned", "changed", "biggest", "insane", "crazy", "simple",
    "hack", "problem", "fix", "wrong", "believe", "fake", "scam", "warning",
    "important", "unbelievable", "shocking", "honestly", "literally", "basically",
    "dont", "doesnt", "didnt", "isnt", "wont", "cant", "worth", "million",
    "billion", "percent", "expensive", "cheap", "easy", "hard",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "i", "you", "he", "she", "it", "we", "they", "me", "him",
    "her", "us", "them", "my", "your", "his", "its", "our", "their", "is",
    "are", "was", "were", "be", "been", "being", "do", "does", "did", "done",
    "have", "has", "had", "will", "would", "can", "could", "should", "may",
    "might", "must", "not", "no", "nor", "so", "as", "at", "by", "for", "from",
    "in", "into", "of", "off", "on", "out", "over", "to", "up", "with",
    "about", "after", "before", "again", "against", "all", "am", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "too", "very", "just", "here", "there", "when", "where", "what",
    "who", "whom", "which", "while", "also", "get", "got", "going", "gonna",
    "like", "one", "two", "know", "well", "really", "thing", "things", "make",
    "made", "say", "said", "says", "see", "look", "want", "way", "time",
}

PUNCT = ".,!?;:\"'“”‘’()[]—–-…"

# Weight sets per selection profile. "talk" is the original, tuned for
# interviews/talking heads; "gameplay" leans on loudness and audio dynamics.
PROFILE_WEIGHTS: dict[str, dict[str, float]] = {
    "talk": {
        "density": 0.22,
        "wps": 0.18,
        "hook": 0.18,
        "open": 0.12,
        "question": 0.05,
        "numbers": 0.05,
        "unique": 0.08,
        "energy": 0.12,
    },
    "gameplay": {
        "density": 0.05,
        "wps": 0.04,
        "hook": 0.12,
        "open": 0.03,
        "question": 0.01,
        "numbers": 0.02,
        "unique": 0.05,
        "energy_mean": 0.18,
        "energy_std": 0.22,
        "energy_peak": 0.28,
    },
}


@dataclass
class Candidate:
    i: int
    j: int
    start: float
    end: float
    score: float
    reason: str
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _clean(word: str) -> str:
    return word.strip(PUNCT).lower()


def _ends_sentence(word: str) -> bool:
    return word.rstrip("\"')]”’").endswith((".", "!", "?", "…"))


def audio_energy(source: Path, sr: int = 8000, hop: float = 0.1) -> tuple[object, int]:
    """RMS envelope of the audio track, normalised to roughly 0..1.

    Cheap: decodes mono 8 kHz s16le and averages in 100 ms buckets.
    """
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32), sr

    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    bucket = max(1, int(sr * hop))
    usable = (len(raw) // bucket) * bucket
    if usable == 0:
        return np.zeros(0, dtype=np.float32), sr
    frames = raw[:usable].reshape(-1, bucket)
    rms = np.sqrt(np.mean(frames * frames, axis=1))

    scale = float(np.percentile(rms, 90)) if rms.size else 0.0
    if scale > 1e-6:
        rms = np.clip(rms / scale, 0.0, 2.0)
    return rms.astype(np.float32), int(1.0 / hop)


def _energy_stats(energy, start: float, end: float) -> tuple[float, float, float]:
    if energy is None or len(energy) == 0:
        return 0.0, 0.0, 0.0
    a = max(0, int(start * 10))
    b = min(len(energy), int(end * 10))
    if b <= a:
        return 0.0, 0.0, 0.0
    seg = energy[a:b]
    return float(seg.mean()), float(seg.std()), float(np.percentile(seg, 95))


def _sentence_maps(words: list[Word]) -> tuple[set[int], set[int]]:
    starts: set[int] = {0}
    ends: set[int] = set()
    for idx, word in enumerate(words):
        if idx > 0:
            gap = word.start - words[idx - 1].end
            if gap > 0.5 or _ends_sentence(words[idx - 1].text):
                starts.add(idx)
        if _ends_sentence(word.text):
            ends.add(idx)
        elif idx + 1 < len(words) and words[idx + 1].start - word.end > 0.5:
            ends.add(idx)
    ends.add(len(words) - 1)
    return starts, ends


def _snap_end(words: list[Word], idx: int, ends: set[int], max_end: float, window: float = 3.0) -> int:
    limit = words[idx].end + window
    for k in range(idx, min(len(words), idx + 80)):
        if words[k].end > limit:
            break
        if k in ends and words[k].end <= max_end:
            return k
    return idx


def _first_sentence(words: list[Word], i: int, j: int) -> list[Word]:
    chunk = words[i : j + 1]
    out: list[Word] = []
    for word in chunk:
        out.append(word)
        if _ends_sentence(word.text) or len(out) >= 16:
            break
    return out


WEAK_OPENERS = {"and", "so", "but", "then", "because", "also", "plus", "or", "well", "now"}


def _open_score(words: list[Word], i: int, j: int) -> float:
    opening = _first_sentence(words, i, j)
    if not opening:
        return 0.0
    lowered = [_clean(w.text) for w in opening]
    hooks = sum(1 for w in lowered if w in HOOK_WORDS)
    score = min(hooks / max(len(opening), 1) * 4.0, 1.0)
    text = " ".join(w.text for w in opening)
    if "?" in text:
        score += 0.2
    if any(ch.isdigit() for ch in text):
        score += 0.1
    if lowered and lowered[0] in WEAK_OPENERS:
        score -= 0.25
    return max(0.0, min(1.0, score))


def _score(
    words: list[Word],
    i: int,
    j: int,
    energy,
    total_duration: float = 0.0,
    profile: str = "talk",
) -> tuple[float, str]:
    chunk = words[i : j + 1]
    span = chunk[-1].end - chunk[0].start
    if span <= 0.2:
        return 0.0, "too short"

    speech = sum(max(0.0, w.end - w.start) for w in chunk)
    density = min(speech / span, 1.0)
    wps = len(chunk) / span

    s_density = math.exp(-((density - 0.62) / 0.22) ** 2)
    s_wps = math.exp(-((wps - 3.2) / 1.4) ** 2)

    lowered = [_clean(w.text) for w in chunk]
    hooks = sum(1 for w in lowered if w in HOOK_WORDS)
    hook_rate = hooks / max(len(chunk), 1) * 100
    s_hook = min(hook_rate / 3.0, 1.0)

    text = " ".join(w.text for w in chunk)
    s_question = 1.0 if "?" in text else 0.0
    numbers = sum(1 for w in chunk if any(ch.isdigit() for ch in w.text))
    s_numbers = min(numbers / 3.0, 1.0)

    unique = len({w for w in lowered if w}) / max(len(chunk), 1)
    s_unique = min(unique / 0.72, 1.0)

    mean_e, std_e, peak_e = _energy_stats(energy, chunk[0].start, chunk[-1].end)
    s_open = _open_score(words, i, j)

    weights = PROFILE_WEIGHTS.get(profile, PROFILE_WEIGHTS["talk"])
    if profile == "gameplay":
        s_mean = min(1.0, mean_e / 1.2)
        s_std = min(1.0, std_e / 0.8)
        s_peak = min(1.0, peak_e / 1.8)
        total = (
            weights["density"] * s_density
            + weights["wps"] * s_wps
            + weights["hook"] * s_hook
            + weights["open"] * s_open
            + weights["question"] * s_question
            + weights["numbers"] * s_numbers
            + weights["unique"] * s_unique
            + weights["energy_mean"] * s_mean
            + weights["energy_std"] * s_std
            + weights["energy_peak"] * s_peak
        )
        reason = f"{wps:.1f} w/s · {hooks} hooks · peak {peak_e:.2f} · dyn {std_e:.2f}"
    else:
        s_energy = max(0.0, min(1.0, 0.55 * mean_e + 1.6 * std_e))
        total = (
            weights["density"] * s_density
            + weights["wps"] * s_wps
            + weights["hook"] * s_hook
            + weights["open"] * s_open
            + weights["question"] * s_question
            + weights["numbers"] * s_numbers
            + weights["unique"] * s_unique
            + weights["energy"] * s_energy
        )
        reason = f"{wps:.1f} w/s · {hooks} hooks · open {s_open:.2f} · energy {s_energy:.2f}"

    if total_duration and (
        chunk[0].start < total_duration * 0.03 or chunk[-1].end > total_duration * 0.97
    ):
        total *= 0.93
        reason += " · edge"
    return total, reason


def _dedupe(candidates: list[Candidate], want: int, max_overlap: float = 0.2) -> list[Candidate]:
    candidates.sort(key=lambda c: c.score, reverse=True)
    chosen: list[Candidate] = []
    for cand in candidates:
        if len(chosen) >= want:
            break
        if any(_overlap(cand.start, cand.end, c.start, c.end) > max_overlap for c in chosen):
            continue
        chosen.append(cand)
    chosen.sort(key=lambda c: c.start)
    return chosen


def _energy_candidates(
    energy,
    duration: float,
    min_sec: float,
    max_sec: float,
    step: float,
) -> list[Candidate]:
    if energy is None or len(energy) == 0 or duration <= 0:
        return []

    weights = PROFILE_WEIGHTS["gameplay"]
    scale = weights["energy_mean"] + weights["energy_std"] + weights["energy_peak"]
    candidates: list[Candidate] = []
    start = 0.0
    while start + min_sec <= duration + 1e-6:
        end = min(duration, start + max_sec)
        mean_e, std_e, peak_e = _energy_stats(energy, start, end)
        s_mean = min(1.0, mean_e / 1.2)
        s_std = min(1.0, std_e / 0.8)
        s_peak = min(1.0, peak_e / 1.8)
        score = (
            weights["energy_mean"] * s_mean
            + weights["energy_std"] * s_std
            + weights["energy_peak"] * s_peak
        ) / scale
        reason = f"action · peak {peak_e:.2f} · dyn {std_e:.2f} · loud {mean_e:.2f}"
        if start < duration * 0.03 or end > duration * 0.97:
            score *= 0.93
            reason += " · edge"
        candidates.append(
            Candidate(i=0, j=0, start=start, end=end, score=score, reason=reason, text="")
        )
        start += step
    return candidates


def _energy_only(
    energy,
    duration: float,
    min_sec: float,
    max_sec: float,
    step: float,
    want: int,
) -> list[Clip]:
    """Pick loud, dynamic windows when there is no usable speech.

    Used by the gameplay profile on no-commentary footage: the transcript is
    empty, so loudness peaks and short-term dynamics are the only signal.
    """
    candidates = _energy_candidates(energy, duration, min_sec, max_sec, step)
    if not candidates:
        return _uniform(duration, min_sec, max_sec, want)
    # Highlights should not reuse the same action beat in two clips.
    return _clips_from(_dedupe(candidates, want, max_overlap=0.05))


def _uniform(duration: float, min_sec: float, max_sec: float, want: int) -> list[Clip]:
    """Last resort: spread clips evenly across the runtime."""
    if duration < min_sec:
        raise RuntimeError(
            f"video is {duration:.0f}s long, shorter than min_sec={min_sec:.0f}"
        )
    length = min(max_sec, max(min_sec, duration / max(want, 1)))
    clips: list[Clip] = []
    for idx in range(want):
        start = (duration - length) * idx / max(want - 1, 1)
        clips.append(
            Clip(
                start=round(start, 2),
                end=round(min(duration, start + length), 2),
                text="",
                title=f"Highlight {idx + 1}",
                caption="",
                hashtags=["#gameplay", "#shorts"],
                score=0.0,
                reason="evenly spaced (no audio signal)",
            )
        )
    return clips


def _clips_from(chosen: list[Candidate]) -> list[Clip]:
    clips: list[Clip] = []
    for c in chosen:
        if c.text:
            title = _title_from(c.text)
            caption = _caption_from(c.text)
            tags = _hashtags_from(c.text)
        else:
            tag = fmt_time(c.start)
            title = f"Action at {tag}"
            caption = f"Highlight from {tag}"
            tags = ["#gameplay", "#shorts"]
        clips.append(
            Clip(
                start=round(c.start, 2),
                end=round(c.end, 2),
                text=re.sub(r"\s+", " ", c.text).strip(),
                title=title,
                caption=caption,
                hashtags=tags,
                score=round(c.score, 4),
                reason=c.reason,
            )
        )
    return clips


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    shorter = max(1e-6, min(a_end - a_start, b_end - b_start))
    return inter / shorter


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]


TRAILING_WEAK = {
    "and", "or", "but", "the", "a", "an", "to", "of", "is", "are", "was",
    "were", "that", "this", "i", "you", "we", "they", "it", "what", "when",
    "how", "why", "if", "so", "then", "because", "with", "for", "in", "on",
    "at", "as", "my", "your", "his", "her", "their", "our", "not", "do",
}


def _trim_tail(text: str) -> str:
    words = text.split()
    while len(words) > 3 and _clean(words[-1]) in TRAILING_WEAK:
        words.pop()
    return " ".join(words)


def _title_from(text: str, limit: int = 60) -> str:
    sentences = _split_sentences(text) or [text]
    best = ""
    best_score = float("-inf")
    for sentence in sentences:
        words = [_clean(w) for w in sentence.split()]
        if len(words) < 3:
            continue
        hooks = sum(1 for w in words if w in HOOK_WORDS)
        score = hooks / len(words) * 3.0
        if "?" in sentence:
            score += 0.5
        if any(ch.isdigit() for ch in sentence):
            score += 0.25
        if words[0] in WEAK_OPENERS:
            score -= 0.4
        if len(sentence) > limit:
            score -= 0.3
        if len(sentence) < 20:
            score -= 0.2
        score -= abs(len(sentence) - 45) / 200.0
        if score > best_score:
            best, best_score = sentence, score

    if not best:
        best = sentences[0]
    best = best.rstrip(".!?…,;:").strip()
    best = _trim_tail(best)
    if len(best) > limit:
        best = best[:limit].rsplit(" ", 1)[0].rstrip(",;:")
        best = _trim_tail(best)
    if not best:
        best = text[:limit]
    return best[:1].upper() + best[1:]


def _caption_from(text: str, limit: int = 140) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return text[:1].upper() + text[1:] if text else text


def _hashtags_from(text: str, limit: int = 4) -> list[str]:
    counts = Counter(
        w
        for w in (_clean(x) for x in text.split())
        if len(w) >= 4 and w.isalpha() and w not in STOPWORDS and w not in HOOK_WORDS
    )
    tags = [f"#{w}" for w, _ in counts.most_common(limit)]
    return tags + ["#shorts"]


def select(transcript: Transcript, cfg: Config, source: Path | None = None) -> list[Clip]:
    words = transcript.words
    profile = str(cfg.get("select.profile", "talk")).lower()
    if profile not in PROFILE_WEIGHTS:
        profile = "talk"

    min_sec = float(cfg.get("select.min_sec", 30))
    max_sec = float(cfg.get("select.max_sec", 60))
    step = float(cfg.get("select.step_sec", 4))
    want = int(cfg.get("select.clips", 3))

    if transcript.duration and transcript.duration < min_sec:
        raise RuntimeError(
            f"video is {transcript.duration:.0f}s long, shorter than min_sec={min_sec:.0f}"
        )

    energy = None
    if source is not None:
        try:
            energy, _ = audio_energy(source)
        except Exception:
            energy = None

    if profile == "gameplay" and len(words) < 6:
        # No commentary (or almost none): rank by audio instead of speech.
        log("  no speech — ranking windows by audio energy")
        return _energy_only(
            energy,
            transcript.duration,
            min_sec,
            max_sec,
            step,
            want,
        )

    min_words = 6 if profile == "gameplay" else 20
    if len(words) < min_words:
        raise RuntimeError("not enough speech to cut anything meaningful")

    starts, ends = _sentence_maps(words)
    if profile == "gameplay":
        # Action does not wait for sentence boundaries; scan every word.
        anchors = list(range(len(words)))
    else:
        anchors = sorted(starts)
        if len(anchors) < 8:
            # Punctuation is unreliable (music, heavy accents) — fall back to every word.
            anchors = list(range(len(words)))

    candidates: list[Candidate] = []
    next_allowed = 0.0
    for si in anchors:
        start = words[si].start
        if start < next_allowed:
            continue

        j = si
        while j + 1 < len(words) and words[j + 1].end - start <= max_sec:
            j += 1
        if profile == "gameplay":
            # Keep the full action window instead of trimming to a sentence end.
            sj = j
        else:
            sj = _snap_end(words, j, ends, start + max_sec)
        while sj > si and words[sj].end - start > max_sec:
            sj -= 1

        duration = words[sj].end - words[si].start
        min_text = 10 if profile == "gameplay" else 40
        if duration >= min_sec:
            score, reason = _score(
                words, si, sj, energy, transcript.duration, profile=profile
            )
            text = " ".join(w.text for w in words[si : sj + 1])
            if len(text) >= min_text:
                candidates.append(
                    Candidate(
                        i=si,
                        j=sj,
                        start=words[si].start,
                        end=words[sj].end,
                        score=score,
                        reason=reason,
                        text=text,
                    )
                )

        next_allowed = start + step

    if profile == "gameplay":
        # Word anchors only cover commentary; loud action can happen in silence.
        candidates.extend(
            _energy_candidates(energy, transcript.duration, min_sec, max_sec, step)
        )

    if not candidates:
        raise RuntimeError(
            "no candidate windows found — try lowering min_sec or raising max_sec"
        )

    max_overlap = 0.05 if profile == "gameplay" else 0.2
    return _clips_from(_dedupe(candidates, want, max_overlap=max_overlap))
