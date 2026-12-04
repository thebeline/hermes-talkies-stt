"""Assemble Talkies events into the whole hypothesis Hermes expects to poll."""

from __future__ import annotations

from .settings import PartialMode


def normalize(text: str) -> str:
    return " ".join(text.split())


class Transcript:
    def __init__(self, mode: PartialMode) -> None:
        self._mode: PartialMode = mode
        self._committed: list[str] = []
        self._current: str = ""

    @property
    def text(self) -> str:
        return " ".join(part for part in (*self._committed, self._current) if part)

    def apply(self, event: dict[str, object]) -> None:
        kind = event.get("type")
        if kind not in ("partial", "endpoint", "final"):
            return
        raw = event.get("text")
        text = normalize(raw) if isinstance(raw, str) else ""
        if self._mode == "snapshot":
            self._current = text
        else:
            words = event.get("words")
            if isinstance(words, list):
                # Talkies strips spaces from text deltas, even when they begin in the
                # middle of a word. Prefer complete words; an empty list adds nothing.
                text = " ".join(_word_text(word) for word in words).strip()
                text = normalize(text)
            # A compatible text-only delta server may omit the words field entirely.
            if text:
                self._current = " ".join(filter(None, (self._current, text)))
        if kind != "partial":
            if self._current:
                self._committed.append(self._current)
            self._current = ""


def _word_text(record: object) -> str:
    word = record.get("word") if isinstance(record, dict) else None
    return word if isinstance(word, str) else ""
