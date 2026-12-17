"""Assemble Talkies events into the whole hypothesis Hermes expects to poll."""

from __future__ import annotations

from unicodedata import category

from .settings import PartialMode


def normalize(text: str) -> str:
    return " ".join(text.split())


def tail(hypothesis: str, words: int) -> str:
    """The last ``words`` words of ``hypothesis`` for the display-only partial.

    Return just the newest ``words``, prefixed with ``… `` when truncated.
    A value of 0 returns the whole hypothesis unchanged.
    """
    if words <= 0:
        return hypothesis
    parts = hypothesis.split()
    if len(parts) <= words:
        return hypothesis
    return "… " + " ".join(parts[-words:])


class Transcript:
    def __init__(self, mode: PartialMode) -> None:
        self._mode: PartialMode = mode
        self._committed: list[str] = []
        self._current: str = ""
        self._fragments: str = ""

    @property
    def text(self) -> str:
        return " ".join(part for part in (*self._committed, self._current) if part)

    @property
    def hypothesis(self) -> str:
        """The live preview, including any unconfirmed delta text."""
        text = self.text
        if self._fragments:
            complete = "".join(self._current.split())
            pending = _pending_delta(self._fragments, complete)
            if pending:
                return f"{text} {pending}" if text else pending
        return text

    def apply(self, event: dict[str, object]) -> None:
        kind = event.get("type")
        if kind not in ("partial", "endpoint", "final"):
            return
        raw = event.get("text")
        text = normalize(raw) if isinstance(raw, str) else ""
        if self._mode == "snapshot":
            self._current = text
        else:
            if kind == "partial":
                # Talkies strips spaces even when a delta begins mid-word.
                # Keep fragments only for display; word records drive assembly.
                self._fragments += text.replace(" ", "")
            words = event.get("words")
            if isinstance(words, list):
                text = " ".join(_word_text(word) for word in words).strip()
                text = normalize(text)
            # A compatible text-only delta server may omit the words field entirely.
            if text:
                self._current = " ".join(filter(None, (self._current, text)))
        if kind != "partial":
            if self._current:
                self._committed.append(self._current)
            self._current = ""
            self._fragments = ""


def _pending_delta(fragments: str, complete: str) -> str:
    if fragments[:len(complete)].casefold() == complete.casefold():
        return fragments[len(complete):]
    # Text deltas have no word boundaries. Estimate the confirmed width without
    # punctuation, rather than dropping every pending character on a mismatch.
    remaining = sum(not category(char).startswith("P") for char in complete)
    for index, char in enumerate(fragments):
        if not category(char).startswith("P"):
            if remaining == 0:
                return fragments[index:]
            remaining -= 1
    return ""


def _word_text(record: object) -> str:
    word = record.get("word") if isinstance(record, dict) else None
    return word if isinstance(word, str) else ""
