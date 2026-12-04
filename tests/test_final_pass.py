from __future__ import annotations

import io
import json
import socket
import wave
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic
from typing import Any

import pytest
from websockets.sync.server import ServerConnection, serve

from plugin.final_pass import pcm_wav
from plugin.settings import FinalPassSettings, Settings
from plugin.stream import TalkiesStreamSession

MODEL = "istupakov/parakeet-tdt-0.6b-v2-onnx"
AUDIO = bytes(range(256)) * 21


@pytest.fixture
def speaches() -> Iterator[tuple[str, dict[str, Any], Event, Event]]:
    state: dict[str, Any] = {"status": 200, "text": "  Refined,\nwith punctuation.  "}
    requested = Event()
    respond = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            message = BytesParser(policy=default).parsebytes(self.headers.as_bytes() + body)
            state["request"] = (self.path, self.headers.get("Authorization"), {
                part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
                for part in message.walk() if part.get_content_disposition() == "form-data"
            })
            requested.set()
            if not respond.wait(3):
                return
            payload = json.dumps({"text": state["text"]}).encode()
            try:
                self.send_response(state["status"])
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A deadline can cancel the HTTP request before the server replies.

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        listener = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        listener.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/audio/transcriptions", state, requested, respond
        finally:
            respond.set()
            server.shutdown()
            listener.join(timeout=3)


@contextmanager
def talkies_wire(handler: Callable[[ServerConnection], None]) -> Iterator[str]:
    with serve(handler, "127.0.0.1", 0) as server:
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        finally:
            server.shutdown()
            listener.join(timeout=3)


def new_session(ws_url: str, http_url: str, *, timeout: float = 2, idle: float = 3, token: str = "") -> TalkiesStreamSession:
    # Settings parsing separately enforces HTTPS; use a plaintext origin only for this wire test.
    final_pass = FinalPassSettings(url=http_url, model=MODEL, token=token, timeout_s=timeout)
    return TalkiesStreamSession(Settings(ws_url, "", "test", "dummy-token", 10, idle, "snapshot", 0, final_pass), "en")


@pytest.mark.parametrize(
    ("case", "expected", "outcome"),
    [
        ("fast", "Refined, with punctuation.", "used"),
        ("slow", "LIVE TEXT", "fallback:timeout"),
        ("overall_budget", "LIVE TEXT", "fallback:timeout"),
        ("http_error", "LIVE TEXT", "fallback:http_500"),
        ("empty_text", "LIVE TEXT", "fallback:empty_text"),
        ("talkies_error", "Refined, with punctuation.", "used"),
        ("empty_audio", "LIVE TEXT", "fallback:empty_audio"),
        ("over_cap", "LIVE TEXT", "fallback:audio_limit"),
    ],
)
def test_whole_take_final_pass_over_loopback(
    case: str, expected: str, outcome: str, speaches: tuple[str, dict[str, Any], Event, Event],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    url, state, requested, respond = speaches
    allow_flush = Event()
    saw_end = Event()
    talkies_closed = Event()
    if case == "http_error":
        state["status"] = 500
    if case == "empty_text":
        state["text"] = " \t "
    sends_audio = case != "empty_audio"
    expects_upload = case not in ("empty_audio", "over_cap")

    def talkies(ws: ServerConnection) -> None:
        ws.recv(timeout=3)
        ws.send('{"type":"ready"}')
        for frame in ws:
            if isinstance(frame, bytes):
                if case == "talkies_error":
                    ws.send('{"type":"error","code":"model_busy"}')
                    ws.close()
                    talkies_closed.set()
                    return
                ws.send('{"type":"partial","text":"LIVE ONLY"}')
                continue
            if json.loads(frame)["type"] == "end":
                saw_end.set()
                if allow_flush.wait(3):
                    ws.send('{"type":"final","text":"LIVE TEXT"}')
                    ws.send('{"type":"stats","canceled":false}')
                ws.close()
                return

    if case == "over_cap":
        monkeypatch.setattr("plugin.final_pass.MAX_PCM_BYTES", len(AUDIO) - 2)
    if case == "overall_budget":
        monkeypatch.setattr("plugin.stream._FINALIZE_TIMEOUT", 0.6)
    timeout = 0.6 if case == "slow" else 2.0
    with talkies_wire(talkies) as ws_url:
        session = new_session(ws_url, url, timeout=timeout)
        if sends_audio:
            session.push_audio(AUDIO[:137])  # Split on an odd byte, as allowed by the Hermes ABC.
            if case == "talkies_error":
                assert talkies_closed.wait(2)
                assert session._done.wait(2)
            session.push_audio(AUDIO[137:])
        assert not requested.is_set()
        with caplog.at_level("INFO"), ThreadPoolExecutor() as pool:
            started = monotonic()
            result = pool.submit(session.finalize)
            try:
                if case != "talkies_error":
                    assert saw_end.wait(1.5)
                if expects_upload:
                    # Talkies hasn't sent a final and HTTP hasn't replied: both must have started.
                    assert requested.wait(1.5)
                if case == "fast":
                    assert session.partial_transcript() == "LIVE ONLY"
                    respond.set()
                    assert result.result(timeout=1)["transcript"] == expected
                if case not in ("slow", "overall_budget"):
                    respond.set()
            finally:
                allow_flush.set()
            assert result.result(timeout=1)["transcript"] == expected
            if case in ("slow", "overall_budget"):
                assert monotonic() - started < 1.1
            assert session.finalize() == result.result()
        assert session._done.wait(2)  # The preferred result can return before the live wire closes.

    assert requested.is_set() is expects_upload
    if expects_upload:
        path, authorization, fields = state["request"]
        assert path == "/v1/audio/transcriptions"
        assert authorization is None
        assert fields["model"] == MODEL.encode()
        assert fields["response_format"] == b"json"
        with wave.open(io.BytesIO(fields["file"]), "rb") as audio:
            assert audio.readframes(audio.getnframes()) == AUDIO  # Whole take, no Talkies-only padding.
    metrics = [record.getMessage() for record in caplog.records if "Talkies final pass" in record.getMessage()]
    assert len(metrics) == 1
    assert f"outcome={outcome}" in metrics[0]
    assert "audio_s=" in metrics[0] and "pass_s=" in metrics[0] and "stop_to_text_s=" in metrics[0]
    assert expected not in metrics[0] and "dummy-token" not in metrics[0]


@pytest.mark.parametrize("wire_failed", [False, True])
def test_abandoned_take_drops_audio_without_upload(
    wire_failed: bool, speaches: tuple[str, dict[str, Any], Event, Event],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    url, _, requested, respond = speaches
    respond.set()
    monkeypatch.setattr("plugin.stream._CLOSE_TIMEOUT", 0.1)

    def talkies(ws: ServerConnection) -> None:
        ws.recv(timeout=2)
        ws.send('{"type":"ready"}')
        assert isinstance(ws.recv(timeout=2), bytes)
        if wire_failed:
            ws.send('{"type":"error","code":"model_busy"}')
        assert json.loads(ws.recv(timeout=2))["type"] == "cancel"

    with talkies_wire(talkies) as ws_url, caplog.at_level("INFO"):
        session = new_session(ws_url, url, idle=0.20)
        session.push_audio(AUDIO[:3200])
        assert session._done.wait(2)
        assert session._watchdog is not None
        session._watchdog.join(timeout=2)
        assert session._take.abandoned and session._take._pcm is None
        session.push_audio(AUDIO[3200:])  # An abandoned session can't start buffering again.
        assert not session.finalize()["success"]
    assert not requested.is_set()
    assert caplog.text.count("outcome=fallback:abandoned") == 1


def test_pass_can_rescue_take_when_talkies_connection_is_refused(
    speaches: tuple[str, dict[str, Any], Event, Event], caplog: pytest.LogCaptureFixture,
) -> None:
    url, state, requested, respond = speaches
    respond.set()
    with socket.socket() as sock, caplog.at_level("INFO"):
        sock.bind(("127.0.0.1", 0))  # Keep the port reserved without listening.
        session = new_session(f"ws://127.0.0.1:{sock.getsockname()[1]}", url, token="dummy-speaches-token")
        session.push_audio(AUDIO)
        assert session.partial_transcript() == ""
        assert session.finalize()["transcript"] == "Refined, with punctuation."
    assert requested.is_set()
    assert state["request"][1] == "Bearer dummy-speaches-token"
    assert "dummy-speaches-token" not in caplog.text


def test_wav_wrap_preserves_samples_and_parameters() -> None:
    frames = b"\x00\x80\x00\x00\xff\x7f"
    with wave.open(pcm_wav(frames), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, 16000, 3)
        assert audio.readframes(3) == frames
