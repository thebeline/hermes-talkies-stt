"""Find sample-aligned final-pass cuts in 16 kHz mono s16le audio."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from struct import Struct
from typing import Literal

from .settings import FinalPassSettings

SAMPLE_RATE = 16000
SAMPLE_BYTES = 2
PCM_BYTES_PER_S = SAMPLE_RATE * SAMPLE_BYTES
_FRAME = Struct(f"<{SAMPLE_RATE // 50}h")  # 20 ms
_QUIET_MEAN_SQUARE = 160 ** 2  # About -46 dBFS RMS.


@dataclass(frozen=True)
class Cut:
    size: int
    end: int  # PCM byte offset from the start of the take.
    voiced_bytes: int
    kind: Literal["sentence", "forced"]
    mark: str = ""


@dataclass(frozen=True)
class _Pause:
    end: int
    size: int
    voiced_bytes: int  # Cumulative at its midpoint; no voice anywhere in the pause.


def _is_quiet(samples: tuple[int, ...]) -> bool:
    return sum(sample * sample for sample in samples) <= _QUIET_MEAN_SQUARE * len(samples)


class Segmentation:
    """Scan each complete frame once, even when a cut goes back into buffered audio."""

    def __init__(self, settings: FinalPassSettings) -> None:
        self._settings: FinalPassSettings = settings
        # Take-relative offsets leave already scanned pauses valid after a retroactive cut.
        self._offset: int = 0
        self._part_start: int = 0
        self._voiced_bytes: int = 0
        self._part_voiced_start: int = 0
        self._silent_bytes: int = 0
        self._pause_used: bool = False
        self._mark: str = ""
        self._pauses: deque[_Pause] = deque()

    def update_text(self, hypothesis: str) -> None:
        self._mark = hypothesis[-1] if self._silent_bytes and hypothesis.endswith((".", "?", "!")) else ""

    def advance(self, pcm: bytearray) -> Cut | None:
        """Return the next cut; the caller must remove that prefix before scanning again."""
        # A live update can qualify a pause even when no new audio has arrived.
        cut = self._cut()
        while cut is None and (offset := self._offset - self._part_start) + _FRAME.size <= len(pcm):
            if _is_quiet(_FRAME.unpack_from(pcm, offset)):
                self._silent_bytes += _FRAME.size
            else:
                if self._pause_qualified and self._past_minimum(self._offset):
                    self._pauses.append(self._current_pause())
                self._silent_bytes = 0
                self._pause_used = False
                self._mark = ""
                self._voiced_bytes += _FRAME.size
            self._offset += _FRAME.size
            cut = self._cut()
        return cut

    def tail_voiced_bytes(self, pcm: bytearray) -> int:
        """Count the tail's voice, including any complete samples in its last short frame."""
        voiced = self._voiced_bytes - self._part_voiced_start
        remainder = pcm[self._offset - self._part_start:]
        if remainder and not _is_quiet(Struct(f"<{len(remainder) // SAMPLE_BYTES}h").unpack(remainder)):
            voiced += len(remainder)
        return voiced

    @property
    def _pause_qualified(self) -> bool:
        return not self._pause_used and self._silent_bytes / (PCM_BYTES_PER_S // 1000) >= self._settings.min_silence_ms

    def _past_minimum(self, offset: int) -> bool:
        return (offset - self._part_start) / PCM_BYTES_PER_S > self._settings.segment_min_s

    def _current_pause(self) -> _Pause:
        return _Pause(self._offset, self._silent_bytes, self._voiced_bytes)

    def _cut(self) -> Cut | None:
        elapsed = (self._offset - self._part_start) / PCM_BYTES_PER_S
        if self._mark and elapsed >= self._settings.segment_min_s and self._pause_qualified:
            return self._use_pause(self._current_pause(), mark=self._mark)
        if elapsed >= self._settings.segment_max_s:
            if self._pauses:
                return self._use_pause(max(self._pauses, key=lambda pause: pause.size))
            if self._pause_qualified:
                return self._use_pause(self._current_pause())
        return None

    def _use_pause(self, pause: _Pause, *, mark: str = "") -> Cut:
        midpoint = pause.end - pause.size // 2
        cut = Cut(midpoint - self._part_start, midpoint, pause.voiced_bytes - self._part_voiced_start,
                  "sentence" if mark else "forced", mark)
        self._part_start = midpoint
        self._part_voiced_start = pause.voiced_bytes
        # Drop the consumed pause and any later pause now too early in the new part.
        while self._pauses:
            end = self._pauses[0].end
            if end > pause.end and self._past_minimum(end):
                break
            self._pauses.popleft()
        if pause.end == self._offset:
            # Don't cut twice in the same ongoing pause or reuse its sentence mark.
            self._pause_used = True
            self._mark = ""
        return cut
