from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest
from websockets.sync.server import ServerConnection, serve

from plugin import TalkiesProvider


@pytest.mark.parametrize("tail_words", [None, 3], ids=["default-full", "last-three"])
def test_websocket_accepts_split_samples_and_waits_for_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail_words: int | None,
) -> None:
    # Use a real socket to inspect the byte stream, not a stub ClientConnection.
    transcript = "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN"
    expected_partial = transcript if tail_words is None else "… ELEVEN TWELVE THIRTEEN"
    sent_final = Event()
    send_stats = Event()
    frames: list[bytes] = []
    received: dict[str, object] = {}

    def talkies(ws: ServerConnection) -> None:
        assert ws.request is not None
        received["path"] = ws.request.path
        received["authorized"] = ws.request.headers["Authorization"] == "Bearer dummy-local-test-token"
        received["start"] = json.loads(ws.recv(timeout=3))
        ws.send('{"type":"ready"}')
        for frame in ws:
            if isinstance(frame, str):
                received["end"] = json.loads(frame)
                ws.send(json.dumps({"type": "partial", "text": transcript}))
                ws.send(json.dumps({"type": "final", "text": transcript}))
                sent_final.set()
                if send_stats.wait(3):
                    ws.send('{"type":"stats","canceled":false}')
                ws.close(code=1000)
                return
            frames.append(frame)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    audio = bytes(range(256)) * 21
    with serve(talkies, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        tail_config = "" if tail_words is None else f"    partial_tail_words: {tail_words}\n"
        (tmp_path / "config.yaml").write_text(f"stt:\n  talkies:\n    url: ws://127.0.0.1:{port}/\n"
                                             "    partial_mode: snapshot\n    tail_padding_ms: 10\n"
                                             + tail_config, encoding="utf-8")
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            session = TalkiesProvider().open_stream_session(language="en-GB")
            session.push_audio(audio[:1])
            session.push_audio(audio[1:3208])
            session.push_audio(audio[3208:])
            with ThreadPoolExecutor() as pool:
                final = pool.submit(session.finalize)
                try:
                    assert sent_final.wait(3)
                    deadline = monotonic() + 2
                    while session.partial_transcript() != expected_partial and monotonic() < deadline:
                        sleep(0.01)
                    # Capping the live text never caps the committed transcript.
                    assert session.partial_transcript() == expected_partial
                    assert not final.done(), "finalize must not return on final before stats"
                finally:
                    send_stats.set()
                assert final.result(timeout=3)["transcript"] == transcript
            assert session.finalize() == {"success": True, "provider": "talkies", "transcript": transcript}
        finally:
            server.shutdown()
            listener.join(timeout=3)

    assert frames and all(0 < len(frame) <= 3200 and len(frame) % 2 == 0 for frame in frames)
    assert b"".join(frames) == audio + bytes(320)
    assert received == {
        "path": "/v1/audio/transcriptions/stream", "authorized": True,
        "start": {"type": "start", "model": "nemotron-3.5-asr-0.6b", "encoding": "pcm_s16le", "sample_rate": 16000,
                  "channels": 1, "language": "en-GB", "interim_results": True, "word_timestamps": False},
        "end": {"type": "end"},
    }


def test_delta_preview_shows_pending_text_before_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def talkies(ws: ServerConnection) -> None:
        ws.recv(timeout=3)
        ws.send('{"type":"ready"}')
        ws.recv(timeout=3)  # Audio frame.
        ws.send('{"type":"partial","text":"Finish in","words":[{"word":"Finish"}]}')
        assert json.loads(ws.recv(timeout=3)) == {"type": "end"}
        ws.send('{"type":"final","text":"g","words":[]}')
        ws.send('{"type":"stats","canceled":false}')

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    caplog.set_level("INFO", logger="plugin.stream")
    with serve(talkies, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        (tmp_path / "config.yaml").write_text(f"stt:\n  talkies:\n    url: ws://127.0.0.1:{port}/\n"
                                             "    partial_mode: delta\n    tail_padding_ms: 0\n", encoding="utf-8")
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            session = TalkiesProvider().open_stream_session(language="en")
            session.push_audio(bytes(3200))
            try:
                deadline = monotonic() + 2
                while session.partial_transcript() != "Finish in" and monotonic() < deadline:
                    sleep(0.01)
                assert session.partial_transcript() == "Finish in"
            finally:
                final = session.finalize()
            assert final == {"success": True, "provider": "talkies", "transcript": "Finish"}
            assert session.finalize() == final
        finally:
            server.shutdown()
            listener.join(timeout=3)

    (message,) = (record.getMessage() for record in caplog.records if record.name == "plugin.stream")
    assert re.fullmatch(r"Talkies live take open_s=\d+\.\d{3} first_partial_s=\d+\.\d{3} "
                        r"partial_count=1 outcome=ok", message)
