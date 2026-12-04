from __future__ import annotations

import json
import os
import secrets
import socket
import time
import wave
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest
from agent.transcription_provider import (
    TranscriptionProvider,
    TranscriptionStreamSession,
)
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from plugin import TalkiesProvider

pytestmark = pytest.mark.integration
MODEL = "sherpa-zipformer-en-int8-left-64"
PHRASE = "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS"
FRAME_BYTES = 3200


@pytest.fixture(scope="module")
def live_url() -> str:
    url = os.environ.get("TALKIES_TEST_URL", "ws://127.0.0.1:28865")
    parts = urlsplit(url)
    scheme = "https" if parts.scheme == "wss" else "http"
    health = urlunsplit((scheme, parts.netloc, "/healthz", "", ""))
    assert parts.hostname, "TALKIES_TEST_URL must be a WebSocket origin"
    try:
        with socket.create_connection((parts.hostname, parts.port or (443 if scheme == "https" else 80)), timeout=3):
            pass
    except ConnectionRefusedError:
        pytest.skip("Talkies is not listening; start the CPU Sherpa server and set TALKIES_TEST_URL")
    response = httpx.get(health, timeout=3, trust_env=False)
    response.raise_for_status()
    assert MODEL in response.json()["models"], "Talkies must serve the Sherpa fixture model"
    return url


@pytest.fixture
def make_provider(
    live_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., TalkiesProvider]:
    if not os.environ.get("TALKIES_STT_TOKEN"):
        pytest.fail("Set TALKIES_STT_TOKEN for the running authenticated Talkies test server")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"

    def make(*, padding: int = 500, idle: float = 30, url: str = live_url) -> TalkiesProvider:
        path.write_text(f"stt:\n  talkies:\n    url: {url}\n    model: {MODEL}\n"
                        f"    tail_padding_ms: {padding}\n    idle_timeout_s: {idle}\n", encoding="utf-8")
        return TalkiesProvider()

    return make


@pytest.fixture(scope="module")
def speech_file(live_url: str) -> Path:
    path = Path(os.environ.get("TALKIES_TEST_WAV", Path(__file__).with_name("fixtures") / "speech.wav"))
    if not path.is_file():
        pytest.fail("Set TALKIES_TEST_WAV to the 16 kHz mono PCM16 speech fixture described in the README")
    return path


@pytest.fixture(scope="module")
def speech(speech_file: Path) -> bytes:
    with wave.open(str(speech_file), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        return audio.readframes(audio.getnframes())


def feed(session: TranscriptionStreamSession, audio: bytes) -> list[str]:
    start = time.monotonic()
    changes: list[str] = []
    for offset in range(0, len(audio), FRAME_BYTES):
        time.sleep(max(0, start + offset / 32000 - time.monotonic()))
        session.push_audio(audio[offset:offset + FRAME_BYTES])
        text = session.partial_transcript()
        if text and (not changes or text != changes[-1]):
            changes.append(text)
    return changes


@pytest.mark.parametrize("padding", [0, 500])
def test_paced_partials_and_tail_padding(
    make_provider: Callable[..., TalkiesProvider], speech: bytes, padding: int,
) -> None:
    provider = make_provider(padding=padding)
    assert isinstance(provider, TranscriptionProvider)
    assert provider.is_available()
    session = provider.open_stream_session()
    assert isinstance(session, TranscriptionStreamSession)
    try:
        partials = feed(session, speech)
    finally:
        result = session.finalize()
    assert any(b.startswith(a + " ") for a, b in pairwise(partials)), partials
    expected = PHRASE if padding else PHRASE.removesuffix("S")
    assert result == {"success": True, "provider": "talkies", "transcript": expected}


def test_pause_preserves_first_segment_while_second_is_live(
    make_provider: Callable[..., TalkiesProvider], speech: bytes,
) -> None:
    session = make_provider().open_stream_session()
    try:
        partials = feed(session, speech + bytes(32000 * 3) + speech)
    finally:
        result = session.finalize()
    assert any(text.startswith(PHRASE + " AFTER EARLY") for text in partials), partials
    assert result.get("success"), result
    assert result["transcript"] == PHRASE + " " + PHRASE


def test_abandoned_session_releases_server_slot(make_provider: Callable[..., TalkiesProvider], live_url: str) -> None:
    # Use a Talkies server with a single stream slot and its own idle timeout much longer than ours.
    session = make_provider(idle=1.25).open_stream_session()
    parts = urlsplit(live_url)
    url = urlunsplit((parts.scheme, parts.netloc, "/v1/audio/transcriptions/stream", "", ""))
    headers = {"Authorization": "Bearer " + os.environ["TALKIES_STT_TOKEN"]}
    start = json.dumps({"type": "start", "model": MODEL, "encoding": "pcm_s16le", "sample_rate": 16000,
                        "channels": 1, "language": "en", "interim_results": True, "word_timestamps": False})
    with connect(url, additional_headers=headers, open_timeout=3, proxy=None) as probe:
        probe.send(start)
        assert json.loads(probe.recv(timeout=3))["code"] == "connection_limit"
    time.sleep(1.6)
    with connect(url, additional_headers=headers, open_timeout=3, proxy=None) as probe:
        probe.send(start)
        assert json.loads(probe.recv(timeout=3))["type"] == "ready"
        probe.send('{"type":"cancel"}')
        assert json.loads(probe.recv(timeout=3))["canceled"]
    assert "idle" in session.finalize()["error"].lower()
    assert not session._worker.is_alive()


def test_bad_bearer_does_not_escape_finalize(
    make_provider: Callable[..., TalkiesProvider], live_url: str, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad = secrets.token_hex(24)
    monkeypatch.setenv("TALKIES_STT_TOKEN", bad)
    url = live_url.rstrip("/") + "/v1/audio/transcriptions/stream"
    with pytest.raises(InvalidStatus) as rejected, connect(url, open_timeout=3, proxy=None):
        pytest.fail("Talkies must be configured to require auth")
    assert rejected.value.response.status_code in (401, 403)
    with caplog.at_level("DEBUG"):
        session = make_provider().open_stream_session()
        session.push_audio(bytes(FRAME_BYTES))
        result = session.finalize()
    assert not result["success"] and not result["transcript"] and result["provider"] == "talkies"
    assert "auth" in result["error"].lower()
    assert bad not in str(result) and bad not in caplog.text


def test_rest_file_upload(make_provider: Callable[..., TalkiesProvider], speech_file: Path) -> None:
    result = make_provider().transcribe(str(speech_file), language="en", ignored=True)
    assert result.get("success"), result
    assert result["transcript"].startswith("AFTER EARLY NIGHTFALL THE YELLOW LAMPS")
    assert "SQUALID QUARTER" in result["transcript"]
