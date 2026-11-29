from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    language: str
    duration: float
    words: list[Word] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration": self.duration,
            "text": self.text,
            "words": [asdict(w) for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Transcript":
        return cls(
            language=data.get("language", "en"),
            duration=float(data.get("duration", 0.0)),
            text=data.get("text", ""),
            words=[Word(float(w["start"]), float(w["end"]), str(w["text"])) for w in data.get("words", [])],
        )


@dataclass
class Clip:
    start: float
    end: float
    text: str
    title: str
    caption: str
    hashtags: list[str] = field(default_factory=list)
    score: float = 0.0
    reason: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Clip":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=data.get("text", ""),
            title=data.get("title", ""),
            caption=data.get("caption", ""),
            hashtags=list(data.get("hashtags", [])),
            score=float(data.get("score", 0.0)),
            reason=data.get("reason", ""),
        )


@dataclass
class SourceMeta:
    id: str
    title: str
    duration: float
    path: str
    url: str = ""
    uploader: str = ""
    width: int = 0
    height: int = 0
    has_audio: bool = True
    local: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceMeta":
        return cls(**data)


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:04.1f}"
    return f"{m:02d}:{s:04.1f}"
