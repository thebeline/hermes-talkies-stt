"""Talkies WebSocket transport and bounded stream lifecycle."""

from __future__ import annotations

import json
import logging
from _thread import LockType
from collections import deque
from contextlib import suppress
from socket import SHUT_RDWR
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import Any

from agent.transcription_provider import TranscriptionStreamSession
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection, connect

from .settings import Settings, TalkiesError, failure, success
from .transcript import Transcript, tail

_SAMPLE_RATE = 16000
_FRAME_BYTES = 3200  # 100 ms; under the Talkies default 64 KiB frame limit.
_MAX_BACKLOG_BYTES = 2 * 1024 * 1024
_OPEN_TIMEOUT = 8.0
_FINALIZE_TIMEOUT = 18.0  # Finish inside the Hermes wrapper's 20 s deadline.
_CLOSE_TIMEOUT = 0.75
_POLL = 0.03
_IDLE_ERROR = "Talkies stream canceled after no audio (idle timeout)"
_FINALIZE_ERROR = "Talkies did not finalize before the live dictation deadline"
_AUTH_ERROR = "Talkies rejected authentication; check the configured bearer token"
_SAFE_SERVER_ERRORS: dict[str, str] = {
    "unknown_model": "The configured model is not enabled on Talkies",
    "streaming_not_supported": "The configured model does not support Talkies streaming",
    "connection_limit": "Talkies has no free stream slots",
    "model_busy": "The Talkies model is busy",
    "idle_timeout": "Talkies closed the stream after an idle timeout",
    "duration_limit": "The Talkies stream reached its duration limit",
}


def _drop_wire_record(record: logging.LogRecord) -> bool:
    # The websockets DEBUG handshake trace includes the Authorization header.
    return False


_WIRE_LOG = logging.getLogger("talkies-stt.wire")
_WIRE_LOG.addFilter(_drop_wire_record)
_WIRE_LOG.setLevel(logging.CRITICAL + 1)


def _event(raw: str | bytes) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise TalkiesError("Talkies returned an unexpected binary response")
    try:
        event = json.loads(raw)
    except ValueError:
        raise TalkiesError("Talkies returned invalid JSON") from None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise TalkiesError("Talkies returned an invalid event")
    if event["type"] == "error":
        code = event.get("code")
        message = _SAFE_SERVER_ERRORS.get(code) if isinstance(code, str) else None
        raise TalkiesError(message or "Talkies returned a streaming error")
    return event


def _open_wire(settings: Settings, language: str) -> ClientConnection:
    try:
        ws = connect(settings.ws_url, additional_headers=settings.auth_headers, open_timeout=_OPEN_TIMEOUT,
                     close_timeout=_CLOSE_TIMEOUT, logger=_WIRE_LOG, proxy=None, compression=None)
    except InvalidStatus as exc:
        if exc.response.status_code in (401, 403):
            raise
        raise TalkiesError(f"Talkies refused the WebSocket upgrade (HTTP {exc.response.status_code})") from None
    except (OSError, ValueError, WebSocketException):
        raise TalkiesError("Could not connect to Talkies; check the URL, network and TLS") from None
    try:
        ws.send(json.dumps({
            "type": "start", "model": settings.model, "encoding": "pcm_s16le",
            "sample_rate": _SAMPLE_RATE, "channels": 1, "language": language,
            "interim_results": True, "word_timestamps": settings.mode == "delta",
        }))
        if _event(ws.recv(timeout=_OPEN_TIMEOUT))["type"] != "ready":
            raise TalkiesError("Talkies did not acknowledge the stream start")
    except BaseException as exc:
        _close_wire(ws, cancel=False)
        if isinstance(exc, TalkiesError) or not isinstance(exc, Exception):
            raise
        raise TalkiesError("Talkies did not become ready; check server health and model preload") from None
    return ws


def _abort_socket(ws: ClientConnection) -> None:
    # Interrupt a blocked send as well as recv without waiting for the protocol lock.
    with suppress(OSError):
        ws.socket.shutdown(SHUT_RDWR)


def _close_wire(ws: ClientConnection, *, cancel: bool) -> None:
    if cancel:
        with suppress(OSError, WebSocketException):
            ws.send('{"type":"cancel"}')
    try:
        ws.close(code=1000)
    except (OSError, WebSocketException):
        _abort_socket(ws)


class TalkiesStreamSession(TranscriptionStreamSession):
    """Single utterance. The I/O worker alone sends frames and consumes events."""

    def __init__(self, settings: Settings, language: str) -> None:
        self._lock: LockType = Lock()
        self._done: Event = Event()
        self._audio: deque[bytes] = deque()
        self._queued_bytes: int = 0
        self._carry: bytes = b""
        self._last_audio: float = monotonic()
        self._idle: float = settings.idle_timeout_s
        self._padding: int = settings.tail_padding_ms * (_SAMPLE_RATE * 2 // 1000)
        self._tail_words: int = settings.partial_tail_words
        self._deadline: float | None = None
        self._stop_error: str | None = None
        self._result: dict[str, Any] = {}
        self._partial: str = ""
        self._watchdog: Timer | None = None
        self._worker: Thread | None = None
        self._ws: ClientConnection | None = None
        try:
            ws = _open_wire(settings, language)
        except InvalidStatus:
            self._complete(failure(_AUTH_ERROR))
            return
        self._ws = ws
        self._last_audio = monotonic()
        self._worker = Thread(target=self._run, args=(ws, Transcript(settings.mode)),
                              name="talkies-stt-stream", daemon=True)
        try:
            self._arm_watchdog()
            self._worker.start()
        except BaseException:
            if self._watchdog is not None:
                self._watchdog.cancel()
            _abort_socket(ws)
            raise

    def _arm_watchdog(self) -> None:
        # Normal idle cancellation is handled by the worker. This is a hard stop
        # only if TCP backpressure prevents that worker from sending cancel/close.
        remaining = self._last_audio + self._idle + _CLOSE_TIMEOUT * 2 - monotonic()
        watchdog = Timer(max(0, min(remaining, 30)), self._force_idle_cleanup)
        watchdog.daemon = True
        self._watchdog = watchdog
        watchdog.start()

    def _force_idle_cleanup(self) -> None:
        with self._lock:
            if self._done.is_set() or self._deadline is not None or self._ws is None:
                return
            if monotonic() < self._last_audio + self._idle + _CLOSE_TIMEOUT * 2:
                self._arm_watchdog()
                return
            self._stop_error = _IDLE_ERROR
            _abort_socket(self._ws)

    def push_audio(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._done.is_set() or self._deadline is not None or self._stop_error is not None:
                return
            self._last_audio = monotonic()
            if self._queued_bytes + len(chunk) + len(self._carry) > _MAX_BACKLOG_BYTES:
                self._stop_error = "Talkies could not keep up with incoming audio"
                return
            chunk = self._carry + chunk
            complete = len(chunk) & ~1
            self._carry = chunk[complete:]
            self._audio.extend(chunk[offset:min(offset + _FRAME_BYTES, complete)]
                               for offset in range(0, complete, _FRAME_BYTES))
            self._queued_bytes += complete

    def partial_transcript(self) -> str:
        with self._lock:
            return tail(self._partial, self._tail_words)

    def finalize(self) -> dict[str, Any]:
        with self._lock:
            if self._deadline is None:
                self._deadline = monotonic() + _FINALIZE_TIMEOUT
            deadline = self._deadline
        if not self._done.wait(max(0, deadline - monotonic())):
            if self._ws is not None:
                _abort_socket(self._ws)
            self._complete(failure(_FINALIZE_ERROR))
        with self._lock:
            return dict(self._result)

    def _complete(self, result: dict[str, Any]) -> None:
        with self._lock:
            if not self._done.is_set():
                if self._watchdog is not None:
                    self._watchdog.cancel()
                self._audio.clear()
                self._result = result
                self._done.set()

    def _next_frame(self) -> tuple[bytes | None, bool]:
        with self._lock:
            now = monotonic()
            if self._stop_error:
                raise TalkiesError(self._stop_error)
            if self._deadline is None and now - self._last_audio >= self._idle:
                raise TalkiesError(_IDLE_ERROR)
            if self._deadline is not None and now >= self._deadline:
                raise TalkiesError(_FINALIZE_ERROR)
            if self._audio:
                frame = self._audio.popleft()
                self._queued_bytes -= len(frame)
                return frame, False
            ending = self._deadline is not None
            if ending and self._carry:
                raise TalkiesError("Live audio ends with an incomplete PCM16 sample")
            return None, ending

    def _run(self, ws: ClientConnection, transcript: Transcript) -> None:
        result: dict[str, Any] | None = None
        try:
            # Do not let transport exceptions escape the thread with request details.
            with suppress(Exception):
                try:
                    result = success(self._exchange(ws, transcript))
                except TalkiesError as exc:
                    result = failure(str(exc))
        finally:
            if result is None:
                with self._lock:
                    result = failure(self._stop_error or "Talkies stream disconnected before final transcription")
            try:
                _close_wire(ws, cancel=not result["success"])
            finally:
                self._complete(result)

    def _exchange(self, ws: ClientConnection, transcript: Transcript) -> str:
        end_sent = final_seen = False
        zeros_sent = 0
        while True:
            frame, ending = self._next_frame()
            if frame is None and ending and not end_sent:
                remaining = self._padding - zeros_sent
                if remaining > 0:
                    frame = bytes(min(_FRAME_BYTES, remaining))
                    zeros_sent += len(frame)
                else:
                    ws.send('{"type":"end"}')
                    end_sent = True
            if frame is not None:
                ws.send(frame)
            try:
                raw = ws.recv(timeout=0 if frame is not None else _POLL)
            except TimeoutError:
                continue
            event = _event(raw)
            kind = event["type"]
            if kind == "stats":
                if not final_seen or event.get("canceled") is not False:
                    raise TalkiesError("Talkies sent stream statistics without a completed transcription")
                return transcript.text
            if kind == "final":
                if not end_sent or final_seen:
                    raise TalkiesError("Talkies sent an unexpected final transcript")
                final_seen = True
            if kind in ("partial", "endpoint", "final"):
                transcript.apply(event)
                with self._lock:
                    self._partial = transcript.text
