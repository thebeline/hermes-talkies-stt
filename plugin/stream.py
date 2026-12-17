"""Talkies WebSocket transport and bounded stream lifecycle."""

from __future__ import annotations

import json
import logging
from _thread import LockType
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from socket import SHUT_RDWR
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import Any

from agent.transcription_provider import TranscriptionStreamSession
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection, connect

from .final_pass import FinalPass, PassResult, TakeAudio, log_take
from .segmentation import SAMPLE_RATE
from .settings import Settings, TalkiesError, failure, success
from .transcript import Transcript, tail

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
_LIVE_ERROR_OUTCOMES = {
    _IDLE_ERROR: "idle_timeout",
    _SAFE_SERVER_ERRORS["idle_timeout"]: "idle_timeout",
    _FINALIZE_ERROR: "finalize_timeout",
}
_LOG = logging.getLogger(__name__)


def _log_live_take(
    open_s: float | None, first_partial_s: float | None, partial_count: int,
    outcome: str, *, reason_class: str | None = None,
) -> None:
    _LOG.info("Talkies live take open_s=%s first_partial_s=%s partial_count=%d outcome=%s%s",
              "none" if open_s is None else f"{open_s:.3f}",
              "none" if first_partial_s is None else f"{first_partial_s:.3f}",
              partial_count, outcome, f" reason_class={reason_class}" if reason_class else "")


def log_live_open_failure(error: Exception, *, outcome: str, open_s: float | None = None) -> None:
    _log_live_take(open_s, None, 0, outcome, reason_class=type(error).__name__)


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
            "sample_rate": SAMPLE_RATE, "channels": 1, "language": language,
            "interim_results": True, "word_timestamps": settings.mode == "delta" or settings.final_pass is not None,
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
        self._finalize_lock: LockType = Lock()
        self._final_result: dict[str, Any] | None = None
        self._take: TakeAudio = TakeAudio(settings.final_pass)
        self._done: Event = Event()
        self._audio: deque[bytes] = deque()
        self._queued_bytes: int = 0
        self._carry: bytes = b""
        self._last_audio: float = monotonic()
        self._idle: float = settings.idle_timeout_s
        self._padding: int = settings.tail_padding_ms * (SAMPLE_RATE * 2 // 1000)
        self._tail_words: int = settings.partial_tail_words
        self._deadline: float | None = None
        self._stop_error: str | None = None
        self._result: dict[str, Any] = {}
        self._partial: str = ""
        self._transcript: Transcript = Transcript(settings.mode)
        self._watchdog: Timer | None = None
        self._worker: Thread | None = None
        self._ws: ClientConnection | None = None
        self._open_s: float | None = None
        self._first_partial_s: float | None = None
        self._partial_count: int = 0
        opening = monotonic()
        try:
            ws = _open_wire(settings, language)
        except InvalidStatus as exc:
            self._last_audio = monotonic()
            log_live_open_failure(exc, outcome="auth", open_s=self._last_audio - opening)
            self._complete(failure(_AUTH_ERROR))
            return
        except TalkiesError as exc:
            self._last_audio = monotonic()
            log_live_open_failure(exc, outcome="connect_failed", open_s=self._last_audio - opening)
            if settings.final_pass is None:
                raise
            # An enabled whole-take pass still has a chance without a live wire.
            self._complete(failure(str(exc)))
            return
        self._opened_at: float = monotonic()
        self._open_s = self._opened_at - opening
        self._ws = ws
        self._last_audio = self._opened_at
        self._worker = Thread(target=self._run, args=(ws,),
                              name="talkies-stt-stream", daemon=True)
        try:
            self._arm_watchdog()
            self._worker.start()
        except BaseException:
            if self._watchdog is not None:
                self._watchdog.cancel()
            _abort_socket(ws)
            raise

    def _idle_deadline(self) -> float:
        # The wire worker gets a brief grace period to send cancel and close.
        return self._last_audio + self._idle + (0 if self._done.is_set() else _CLOSE_TIMEOUT * 2)

    def _arm_watchdog(self) -> None:
        remaining = self._idle_deadline() - monotonic()
        self._start_watchdog(min(remaining, 30), self._force_idle_cleanup)

    def _start_watchdog(self, remaining: float, callback: Callable[[], None]) -> None:
        watchdog = Timer(max(0, remaining), callback)
        watchdog.daemon = True
        self._watchdog = watchdog
        watchdog.start()

    def _abandon_audio(self) -> None:
        self._take.abandon()
        log_take(self._take.size, PassResult("fallback:abandoned"), stop_to_text_s=0.0,
                 segments=self._take.segments, forced=self._take.forced)

    def _force_idle_cleanup(self) -> None:
        with self._lock:
            if self._deadline is not None or self._take.abandoned:
                return
            if self._done.is_set() and not self._take.can_collect:
                return
            if monotonic() < self._idle_deadline():
                self._arm_watchdog()
                return
            self._abandon_audio()
            if not self._done.is_set() and self._ws is not None:
                self._stop_error = _IDLE_ERROR
                _abort_socket(self._ws)

    def push_audio(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._deadline is not None or self._take.abandoned:
                return
            if self._done.is_set() and not self._take.can_collect:
                return
            self._last_audio = monotonic()
            self._take.append(chunk)
            if self._done.is_set() or self._stop_error is not None:
                return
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
            hypothesis = self._partial
            if (preview := self._take.preview) is not None:
                live = self._transcript.after_cut(hypothesis, preview.cut_seconds, preview.live_words)
                hypothesis = " ".join(filter(None, (preview.text, live)))
        return tail(hypothesis, self._tail_words)

    def finalize(self) -> dict[str, Any]:
        with self._finalize_lock:
            if self._final_result is None:
                self._final_result = self._finalize_once()
            return dict(self._final_result)

    def _finalize_once(self) -> dict[str, Any]:
        started = monotonic()
        deadline = started + _FINALIZE_TIMEOUT
        with self._lock:
            self._deadline = deadline
            if self._watchdog is not None:
                self._watchdog.cancel()
            # Set the wire's end signal and launch the HTTP request in the same
            # transition. Neither waits for a result from the other.
            attempt = self._take.start(started, deadline)
        result = attempt.wait(started) if isinstance(attempt, FinalPass) else attempt
        if result.text:
            self._bound_remaining_wire(deadline)
            final = success(result.text)
        else:
            final = self._wait_for_live(deadline)
        if not self._take.abandoned:
            log_take(self._take.size, result, stop_to_text_s=monotonic() - started,
                     segments=self._take.segments, forced=self._take.forced)
        return final

    def _bound_remaining_wire(self, deadline: float) -> None:
        # The preferred text is ready. Let the live worker finish its normal
        # end/stats exchange, but still interrupt a blocked send at the deadline.
        try:
            with self._lock:
                if not self._done.is_set():
                    self._start_watchdog(deadline - monotonic(), self._expire_wire)
        except RuntimeError:
            self._wait_for_live(deadline)

    def _expire_wire(self) -> None:
        if not self._done.is_set():
            if self._ws is not None:
                _abort_socket(self._ws)
            self._complete(failure(_FINALIZE_ERROR))

    def _wait_for_live(self, deadline: float) -> dict[str, Any]:
        if not self._done.wait(max(0, deadline - monotonic())):
            self._expire_wire()
        with self._lock:
            return self._result

    def _complete(self, result: dict[str, Any]) -> None:
        with self._lock:
            if not self._done.is_set():
                self._audio.clear()
                self._result = result
                # Failed opens are reported at the attempt, including HTTP fallback.
                if self._open_s is not None:
                    outcome = "ok" if result["success"] else _LIVE_ERROR_OUTCOMES.get(result["error"], "server_error")
                    _log_live_take(self._open_s, self._first_partial_s, self._partial_count, outcome)
                self._done.set()
                if self._deadline is None and self._take.can_collect:
                    # A broken live wire shouldn't lose the take. The idle
                    # watchdog still releases it if Hermes abandons the session.
                    if self._watchdog is None:
                        self._arm_watchdog()
                elif self._watchdog is not None:
                    self._watchdog.cancel()

    def _next_frame(self) -> tuple[bytes | None, bool]:
        with self._lock:
            now = monotonic()
            if self._stop_error:
                raise TalkiesError(self._stop_error)
            if self._deadline is None and now - self._last_audio >= self._idle:
                self._abandon_audio()
                self._stop_error = _IDLE_ERROR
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

    def _run(self, ws: ClientConnection) -> None:
        result: dict[str, Any] | None = None
        try:
            # Do not let transport exceptions escape the thread with request details.
            with suppress(Exception):
                try:
                    result = success(self._exchange(ws))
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

    def _exchange(self, ws: ClientConnection) -> str:
        transcript = self._transcript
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
                with self._lock:
                    transcript.apply(event)
                    hypothesis = transcript.hypothesis
                    if hypothesis != self._partial:
                        self._partial = hypothesis
                        if self._deadline is None:
                            self._take.update_text(hypothesis)
                    if kind == "partial":
                        self._partial_count += 1
                        if self._first_partial_s is None and self._partial:
                            self._first_partial_s = monotonic() - self._opened_at
