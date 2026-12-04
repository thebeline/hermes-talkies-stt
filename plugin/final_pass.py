"""Bounded take buffering, WAV encoding, and the optional Speaches request."""

from __future__ import annotations

import asyncio
import logging
import wave
from concurrent.futures import Future
from dataclasses import dataclass
from io import BytesIO
from threading import Thread
from time import monotonic
from typing import BinaryIO

import httpx

from .settings import FinalPassSettings
from .transcript import normalize

SAMPLE_RATE = 16000
_SAMPLE_BYTES = 2
MAX_PCM_BYTES = 20 * 1024 * 1024  # Hermes caps takes at 600 s (19,200,000 bytes).
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PassResult:
    outcome: str
    text: str = ""
    duration_s: float = 0.0


def log_take(size: int, result: PassResult, *, stop_to_text_s: float) -> None:
    _LOG.info("Talkies final pass audio_s=%.3f pass_s=%.3f stop_to_text_s=%.3f outcome=%s",
              size / (SAMPLE_RATE * _SAMPLE_BYTES), result.duration_s, stop_to_text_s, result.outcome)


def pcm_wav(pcm: bytes | bytearray) -> BytesIO:
    """Wrap 16 kHz mono s16le PCM in a rewound, in-memory WAV file."""
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, _SAMPLE_BYTES, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    buf.seek(0)
    return buf


async def request_transcript(settings: FinalPassSettings, wav: BinaryIO, timeout_s: float) -> tuple[str, str]:
    """Return normalized text and a log-safe outcome; enforce a total HTTP deadline."""
    async with asyncio.timeout(timeout_s):
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False, follow_redirects=False) as client:
            response = await client.post(
                settings.url, data={"model": settings.model, "response_format": "json"},
                files={"file": ("take.wav", wav, "audio/wav")}, headers=settings.auth_headers,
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
    """One optional request. Never join the worker on the caller's deadline."""

    def __init__(self, settings: FinalPassSettings, pcm: bytearray, started: float, deadline: float) -> None:
        self._started: float = started
        self._deadline: float = min(deadline, started + settings.timeout_s)
        self._result: Future[PassResult] = Future()
        try:
            Thread(target=self._run, args=(settings, pcm), name="talkies-stt-final-pass", daemon=True).start()
        except RuntimeError:
            self._result.set_result(PassResult("fallback:worker_error"))

    def wait(self) -> PassResult:
        try:
            return self._result.result(timeout=max(0, self._deadline - monotonic()))
        except TimeoutError:
            return self._timed_out()

    def _timed_out(self) -> PassResult:
        return PassResult("fallback:timeout", duration_s=min(monotonic(), self._deadline) - self._started)

    def _run(self, settings: FinalPassSettings, pcm: bytearray) -> None:
        text = ""
        outcome = "fallback:request_error"
        try:
            if monotonic() < self._deadline:
                with pcm_wav(pcm) as wav:
                    pcm.clear()
                    remaining = self._deadline - monotonic()
                    if remaining > 0:
                        text, outcome = asyncio.run(request_transcript(settings, wav, remaining))
        except (TimeoutError, httpx.TimeoutException):
            outcome = "fallback:timeout"
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RuntimeError, wave.Error):
            # Exception details can include a URL or payload; log only the outcome.
            outcome = "fallback:request_error"
        finished = monotonic()
        self._result.set_result(self._timed_out() if finished >= self._deadline else
                                PassResult(outcome, text, finished - self._started))


class TakeAudio:
    """Collect the caller's audio, not the stream queue or synthetic tail padding.

    The session owns the lock; starting a pass transfers its PCM to the request worker.
    """

    def __init__(self, settings: FinalPassSettings | None) -> None:
        self._settings: FinalPassSettings | None = settings
        self._pcm: bytearray | None = bytearray() if settings is not None else None
        self.size: int = 0
        self.abandoned: bool = False

    @property
    def can_collect(self) -> bool:
        return self._settings is not None and not self.abandoned

    def append(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self._pcm is not None:
            if self.size > MAX_PCM_BYTES:
                self._pcm = None
            else:
                self._pcm.extend(chunk)

    def abandon(self) -> None:
        self._pcm = None
        self.abandoned = True

    def start(self, started: float, deadline: float) -> FinalPass | PassResult:
        pcm, self._pcm = self._pcm, None
        if self.abandoned:
            return PassResult("fallback:abandoned")
        if self._settings is None:
            return PassResult("fallback:disabled")
        if pcm is None:
            return PassResult("fallback:audio_limit")
        if not pcm:
            return PassResult("fallback:empty_audio")
        if len(pcm) % _SAMPLE_BYTES:
            return PassResult("fallback:incomplete_sample")
        return FinalPass(self._settings, pcm, started, deadline)
