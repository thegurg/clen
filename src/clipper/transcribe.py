from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import Config, log
from .models import Transcript, Word

MODEL_CACHE: dict[str, object] = {}


def decode_audio(source: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any container to mono float32 16 kHz with ffmpeg.

    We do this instead of letting faster-whisper use PyAV: PyAV's API drifts
    between releases and this path is both faster and dependency-free.
    """
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"could not decode audio from {source.name}: {detail[-500:]}")
    raw = np.frombuffer(proc.stdout, dtype=np.int16)
    return raw.astype(np.float32) / 32768.0


def _model(model_name: str, compute_type: str):
    key = f"{model_name}:{compute_type}"
    if key in MODEL_CACHE:
        return MODEL_CACHE[key]
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed. Run: uv sync") from exc

    log(f"  loading whisper model '{model_name}' ({compute_type})")
    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type=compute_type,
        cpu_threads=max(1, (os.cpu_count() or 4) - 1),
    )
    MODEL_CACHE[key] = model
    return model


def transcribe(source: Path, cfg: Config, allow_empty: bool = False) -> Transcript:
    model_name = str(cfg.get("transcribe.model", "small.en"))
    compute_type = str(cfg.get("transcribe.compute_type", "int8"))
    language = str(cfg.get("transcribe.language", "en") or "en")
    beam_size = int(cfg.get("transcribe.beam_size", 5))
    use_vad = bool(cfg.get("transcribe.vad", True))

    model = _model(model_name, compute_type)

    log(f"  decoding audio...")
    audio = decode_audio(source)
    if audio.size == 0:
        raise RuntimeError("audio track is empty")

    log(f"  transcribing (language={language})...")
    segments, info = model.transcribe(
        audio,
        language=None if language == "auto" else language,
        beam_size=beam_size,
        word_timestamps=True,
        vad_filter=use_vad,
        vad_parameters={"min_silence_duration_ms": 500} if use_vad else None,
        condition_on_previous_text=False,
    )

    duration = float(getattr(info, "duration", 0.0) or 0.0)
    words: list[Word] = []
    texts: list[str] = []
    last_report = 0.0

    for segment in segments:
        if segment.text.strip():
            texts.append(segment.text.strip())
        for word in getattr(segment, "words", None) or []:
            text = (word.word or "").strip()
            if not text:
                continue
            start = max(0.0, float(word.start))
            end = max(start, float(word.end))
            words.append(Word(start=start, end=end, text=text))

        if duration > 0:
            progress = min(segment.end / duration, 1.0)
            if progress - last_report >= 0.05 or progress >= 1.0:
                last_report = progress
                sys.stderr.write(f"\r  {progress * 100:5.1f}%  {segment.end:7.1f}s / {duration:.1f}s")
                sys.stderr.flush()

    if duration > 0:
        sys.stderr.write("\r" + " " * 40 + "\r")
        sys.stderr.flush()

    if not words:
        if not allow_empty:
            raise RuntimeError("no speech detected — the video may be music-only or silent")
        log("  no speech detected — keeping an empty transcript for audio-only selection")
        return Transcript(
            language=str(getattr(info, "language", language) or language),
            duration=duration,
            words=[],
            text="",
        )

    words.sort(key=lambda w: w.start)
    transcript = Transcript(
        language=str(getattr(info, "language", language) or language),
        duration=duration if duration > 0 else words[-1].end,
        words=words,
        text=" ".join(texts),
    )
    log(f"  {len(words)} words, {len(texts)} segments")
    return transcript


def save(transcript: Transcript, path: Path) -> None:
    path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding="utf-8")


def load(path: Path) -> Transcript:
    return Transcript.from_dict(json.loads(path.read_text(encoding="utf-8")))
