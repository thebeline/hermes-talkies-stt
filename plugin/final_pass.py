"""Bounded take buffering, WAV encoding, and serial OpenAI-compatible final-pass requests."""

from __future__ import annotations

import asyncio
import logging
import re
import wave
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from io import BytesIO
from threading import Condition, Thread
from time import monotonic
from typing import BinaryIO

import httpx

from .segmentation import PCM_BYTES_PER_S, SAMPLE_BYTES, SAMPLE_RATE, Cut, Segmentation
from .settings import FinalPassSettings
from .transcript import normalize

MAX_PCM_BYTES = 20 * 1024 * 1024  # Hermes caps takes at 600 s (19,200,000 bytes).
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PassResult:
    outcome: str
    text: str = ""
    duration_s: float = 0.0


@dataclass(frozen=True)
class _Part:
    pcm: bytearray
    voiced_bytes: int
    cut: Cut | None = None
    live_words: int = 0


@dataclass(frozen=True)
class SegmentPreview:
    text: str
    cut_seconds: float
    live_words: int


_FIRST_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_FIRST_PERSON = {"I", "I'm", "I'll", "I'd", "I've"}


def _repair_join(previous: str, following: str, cut: Cut) -> str:
    if previous.rstrip("\"')]").endswith((".", "?", "!")):
        return previous
    if cut.kind == "sentence":
        return previous.rstrip(",;:") + cut.mark
    if following[0].isupper():
        word = _FIRST_WORD.match(following)
        if word and word[0].replace("’", "'") not in _FIRST_PERSON:
            return previous.rstrip(",;:") + "."
    return previous


def log_take(size: int, result: PassResult, *, stop_to_text_s: float, segments: int, forced: int) -> None:
    _LOG.info("Talkies final pass audio_s=%.3f pass_s=%.3f stop_to_text_s=%.3f outcome=%s segments=%d forced=%d",
              size / PCM_BYTES_PER_S, result.duration_s, stop_to_text_s, result.outcome, segments, forced)


def pcm_wav(pcm: bytes | bytearray) -> BytesIO:
    """Wrap 16 kHz mono s16le PCM in a rewound, in-memory WAV file."""
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, SAMPLE_BYTES, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    buf.seek(0)
    return buf


async def request_transcript(
    settings: FinalPassSettings, audio: BinaryIO, timeout_s: float, *,
    filename: str = "take.wav", content_type: str | None = "audio/wav", language: str | None = None,
) -> tuple[str, str]:
    """Return normalized text and a log-safe outcome; enforce a total HTTP deadline."""
    form = {"model": settings.model, "response_format": "json"}
    if language is not None:
        form["language"] = language
    async with asyncio.timeout(timeout_s):
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False, follow_redirects=False) as client:
            response = await client.post(
                settings.url, data=form,
                files={"file": (filename, audio, content_type)}, headers=settings.auth_headers,
            )
        if not response.is_success:
            return "", f"fallback:http_{response.status_code}"
        try:
            payload = response.json()
        except ValueError:
            return "", "fallback:invalid_response"
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return "", "fallback:invalid_response"
        text = normalize(payload["text"])
        return (text, "used") if text else ("", "fallback:empty_text")


class FinalPass:
    """One serial worker per take. Never join it on the caller's deadline."""

    def __init__(self, settings: FinalPassSettings) -> None:
        self._settings: FinalPassSettings = settings
        self._ready: Condition = Condition()
        self._pending: deque[_Part] = deque()
        self._result: Future[PassResult] = Future()
        self._preview: SegmentPreview | None = None
        self._deadline: float | None = None
        self._closed: bool = False
        try:
            Thread(target=self._run, name="talkies-stt-final-pass", daemon=True).start()
        except RuntimeError:
            self._complete(PassResult("fallback:worker_error"))

    def submit(self, part: _Part) -> None:
        with self._ready:
            if not self._closed:
                self._pending.append(part)
                self._ready.notify()

    def finish(self, tail: _Part | None, deadline: float) -> None:
        with self._ready:
            if not self._closed and tail is not None:
                self._pending.append(tail)
            self._deadline = deadline
            self._ready.notify()

    def abort(self) -> None:
        with self._ready:
            self._closed = True
            self._pending.clear()
            self._preview = None
            self._ready.notify()

    @property
    def preview(self) -> SegmentPreview | None:
        # The request worker releases this lock before encoding WAVs or doing I/O.
        with self._ready:
            return self._preview

    def wait(self, started: float) -> PassResult:
        deadline = self._deadline
        assert deadline is not None  # finish() sets the Stop budget before wait().
        try:
            result = self._result.result(timeout=max(0, deadline - monotonic()))
        except TimeoutError:
            self.abort()
            result = PassResult("fallback:timeout")
        return replace(result, duration_s=min(monotonic(), deadline) - started)

    def _complete(self, result: PassResult) -> None:
        with self._ready:
            if self._closed or (self._deadline is not None and monotonic() >= self._deadline):
                result = PassResult("fallback:timeout")
            self._closed = True
            self._pending.clear()
            if not result.text:
                self._preview = None
            self._result.set_result(result)

    def _next_request(self) -> tuple[_Part, float] | None:
        with self._ready:
            self._ready.wait_for(lambda: self._closed or bool(self._pending) or self._deadline is not None)
            if self._closed or not self._pending:
                return None
            deadline = monotonic() + self._settings.timeout_s
            if self._deadline is not None:
                deadline = min(deadline, self._deadline)
            return self._pending.popleft(), deadline

    def _run(self) -> None:
        texts: list[str] = []
        previous_cut: Cut | None = None
        while (request := self._next_request()) is not None:
            part, deadline = request
            result = self._transcribe(part.pcm, deadline)
            if not result.text:
                if result.outcome == "fallback:empty_text" and part.voiced_bytes < PCM_BYTES_PER_S:
                    self._publish_preview(part, " ".join(texts))
                    continue
                self._complete(result)
                return
            if previous_cut is not None:
                texts[-1] = _repair_join(texts[-1], result.text, previous_cut)
            texts.append(result.text)
            previous_cut = part.cut
            self._publish_preview(part, " ".join(texts))
        self._complete(PassResult("used", normalize(" ".join(texts))) if texts else PassResult("fallback:empty_text"))

    def _publish_preview(self, part: _Part, text: str) -> None:
        if part.cut is not None:
            with self._ready:
                if not self._closed:
                    self._preview = SegmentPreview(text, part.cut.end / PCM_BYTES_PER_S, part.live_words)

    def _transcribe(self, pcm: bytearray, deadline: float) -> PassResult:
        text = ""
        outcome = "fallback:timeout"
        try:
            if monotonic() < deadline:
                with pcm_wav(pcm) as wav:
                    pcm.clear()
                    remaining = deadline - monotonic()
                    if remaining > 0:
                        text, outcome = asyncio.run(request_transcript(self._settings, wav, remaining))
        except (TimeoutError, httpx.TimeoutException):
            outcome = "fallback:timeout"
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RuntimeError, wave.Error):
            # Exception details can include a URL or payload; log only the outcome.
            outcome = "fallback:request_error"
        if monotonic() >= deadline:
            return PassResult("fallback:timeout")
        return PassResult(outcome, text)


class TakeAudio:
    """Collect caller audio, not the wire queue or synthetic tail padding.

    The session owns the lock; cuts and Stop transfer PCM to the request worker.
    """

    def __init__(self, settings: FinalPassSettings | None) -> None:
        self._settings: FinalPassSettings | None = settings
        self._pcm: bytearray | None = bytearray() if settings is not None else None
        self._segmentation: Segmentation | None = Segmentation(settings) if settings is not None else None
        self._pass: FinalPass | None = None
        self._live_words: int = 0
        self.size: int = 0
        self.segments: int = 0
        self.forced: int = 0
        self.abandoned: bool = False

    @property
    def can_collect(self) -> bool:
        return self._settings is not None and not self.abandoned

    @property
    def preview(self) -> SegmentPreview | None:
        return self._pass.preview if self._pass is not None else None

    def append(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self._pcm is None:
            return
        if self.size > MAX_PCM_BYTES:
            self._discard()
            return
        self._pcm.extend(chunk)
        self._submit_cuts()

    def update_text(self, hypothesis: str) -> None:
        if self._segmentation is not None and self._pcm is not None:
            self._live_words = len(hypothesis.split())
            self._segmentation.update_text(hypothesis)
            self._submit_cuts()

    def _worker(self, settings: FinalPassSettings) -> FinalPass:
        if self._pass is None:
            self._pass = FinalPass(settings)
        return self._pass

    def _submit_cuts(self) -> None:
        pcm, segmentation, settings = self._pcm, self._segmentation, self._settings
        if pcm is None or segmentation is None or settings is None:
            return
        while (cut := segmentation.advance(pcm)) is not None:
            if cut.voiced_bytes:
                self._worker(settings).submit(_Part(pcm[:cut.size], cut.voiced_bytes, cut, self._live_words))
                self.segments += 1
            del pcm[:cut.size]
            self.forced += cut.kind == "forced"

    def _discard(self) -> None:
        self._pcm = None
        self._segmentation = None
        if self._pass is not None:
            self._pass.abort()
            self._pass = None

    def abandon(self) -> None:
        self._discard()
        self.abandoned = True

    def start(self, started: float, deadline: float) -> FinalPass | PassResult:
        pcm, self._pcm = self._pcm, None
        segmentation, self._segmentation = self._segmentation, None
        if self.abandoned:
            return PassResult("fallback:abandoned")
        if self._settings is None:
            return PassResult("fallback:disabled")
        if pcm is None or segmentation is None:
            return PassResult("fallback:audio_limit")
        if len(pcm) % SAMPLE_BYTES:
            self._discard()
            return PassResult("fallback:incomplete_sample")
        voiced = segmentation.tail_voiced_bytes(pcm)
        if self.segments == 0:
            if not voiced:
                return PassResult("fallback:empty_audio")
            deadline = min(deadline, started + self._settings.timeout_s)
        worker = self._worker(self._settings)
        tail = _Part(pcm, voiced) if voiced else None
        worker.finish(tail, deadline)
        self.segments += tail is not None  # Count queued parts, even if an earlier request fails first.
        return worker
