"""Assemble Talkies events into the whole hypothesis Hermes expects to poll."""

from __future__ import annotations

import re
from itertools import chain
from unicodedata import category

from .settings import PartialMode


# Talkies removes standalone language-tag word records but only strips a tag
# from native delta text if it is at the end of that delta.
_LANGUAGE_TAG = re.compile(r"(?<!\S)<[a-z]{2,3}(?:-[a-z]{2,4})?>(?=\s|$)", re.IGNORECASE | re.ASCII)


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
        self._committed_ends: list[float | None] = []
        self._current: str = ""
        self._current_ends: list[float | None] = []
        self._fragments: str = ""

    @property
    def text(self) -> str:
        return " ".join(part for part in (*self._committed, self._current) if part)

    @property
    def hypothesis(self) -> str:
        """The live preview, including any unconfirmed delta text."""
        text = self.text
        if self._fragments:
            pending = _pending_delta(self._fragments, self._current)
            if pending:
                return f"{text} {pending}" if text else pending
        return text

    def after_cut(self, hypothesis: str, seconds: float, fallback_words: int) -> str:
        """Split the live hypothesis on the take's clock, keeping words that cross the cut."""
        # Every timestamp constrains the split. For words without a timestamp
        # (including the unfinished delta), use the count captured at the cut.
        split = fallback_words
        for index, end in enumerate(chain(self._committed_ends, self._current_ends)):
            if end is None:
                continue
            if end > seconds:
                split = min(split, index)
                break
            split = max(split, index + 1)
        return " ".join(hypothesis.split()[split:])

    def apply(self, event: dict[str, object]) -> None:
        kind = event.get("type")
        if kind not in ("partial", "endpoint", "final"):
            return
        raw = event.get("text")
        text = normalize(raw) if isinstance(raw, str) else ""
        records = event.get("words")
        words: list[str] = []
        ends: list[float | None] = []
        if isinstance(records, list):
            for record in records:
                parts = _word_text(record).split()
                if parts:
                    words.extend(parts)
                    ends.extend([_word_end(record)] * len(parts))
        if self._mode == "snapshot":
            self._current = text
            count = len(text.split())
            # Snapshot text is authoritative. Use metadata only if its words
            # line up one-to-one with the words in the displayed snapshot.
            self._current_ends = ends if len(ends) == count else [None] * count
        else:
            if isinstance(records, list):
                if kind == "partial":
                    # Native deltas lose edge spaces, not the spaces inside an
                    # event. Keep those boundaries and drop metadata from preview.
                    self._fragments += _LANGUAGE_TAG.sub("", text).strip()
                text = " ".join(words)
            else:
                ends = [None] * len(text.split())
            # A compatible text-only delta server may omit the words field entirely.
            if text:
                self._current = " ".join(filter(None, (self._current, text)))
                self._current_ends.extend(ends)
        if kind != "partial":
            if self._current:
                self._committed.append(self._current)
                self._committed_ends.extend(self._current_ends)
            self._current = ""
            self._current_ends.clear()
            self._fragments = ""


def _pending_delta(fragments: str, complete: str) -> str:
    # Native word records trail by one open word. Expose it only after matching
    # the confirmed prefix by content; equal widths can cut inside an old word.
    confirmed = "".join(_alignment_char(char) for char in complete)
    matched = 0
    for index, char in enumerate(fragments):
        piece = _alignment_char(char)
        if not piece:
            continue
        if matched == len(confirmed):
            return fragments[index:].strip()
        if not confirmed.startswith(piece, matched):
            return ""
        matched += len(piece)
    return ""


def _alignment_char(char: str) -> str:
    return "" if char.isspace() or category(char).startswith("P") else char.casefold()


def _word_text(record: object) -> str:
    word = record.get("word") if isinstance(record, dict) else None
    return word if isinstance(word, str) else ""


def _word_end(record: object) -> float | None:
    if isinstance(record, dict):
        start, end = record.get("start"), record.get("end")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and 0 <= start <= end < float("inf"):
            return end
    return None
