"""Find sample-aligned final-pass cuts in 16 kHz mono s16le audio."""

from __future__ import annotations

from struct import Struct

from .settings import FinalPassSettings

SAMPLE_RATE = 16000
SAMPLE_BYTES = 2
_BYTES_PER_S = SAMPLE_RATE * SAMPLE_BYTES
_FRAME = Struct(f"<{SAMPLE_RATE // 50}h")  # 20 ms
_QUIET_ENERGY = (160 ** 2) * (SAMPLE_RATE // 50)  # About -46 dBFS RMS.


class Segmentation:
    """Scan each complete frame once; only use live punctuation while still in the pause."""

    def __init__(self, settings: FinalPassSettings) -> None:
        self._settings: FinalPassSettings = settings
        self._offset: int = 0
        self._silent_bytes: int = 0
        self._pause_used: bool = False
        self._punctuated: bool = False

    def update_text(self, hypothesis: str) -> None:
        self._punctuated = hypothesis.endswith((".", "?", "!"))

    def advance(self, pcm: bytearray) -> int | None:
        """Return the next cut; the caller must remove that prefix before scanning again."""
        # A live update can qualify a pause even when no new audio has arrived.
        cut = self._cut()
        while cut is None and self._offset + _FRAME.size <= len(pcm):
            samples = _FRAME.unpack_from(pcm, self._offset)
            self._offset += _FRAME.size
            if sum(sample * sample for sample in samples) <= _QUIET_ENERGY:
                self._silent_bytes += _FRAME.size
                cut = self._cut()
            else:
                if self._pause_qualified:
                    self._punctuated = False  # A sentence ending can't qualify a later pause.
                self._silent_bytes = 0
                self._pause_used = False
        return cut

    @property
    def _pause_qualified(self) -> bool:
        return self._silent_bytes / (_BYTES_PER_S // 1000) >= self._settings.segment_pause_ms

    def _cut(self) -> int | None:
        if self._pause_used or not self._pause_qualified:
            return None
        elapsed = self._offset / _BYTES_PER_S
        if elapsed < self._settings.segment_max_s and (elapsed < self._settings.segment_min_s or not self._punctuated):
            return None
        cut = self._offset - self._silent_bytes // 2
        self._offset -= cut
        # Don't cut twice in the same pause or reuse the same sentence ending.
        self._pause_used = True
        self._punctuated = False
        return cut
