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
from itertools import count
from queue import Empty, Queue
from struct import pack
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any

import pytest
from websockets.sync.server import ServerConnection, serve

from plugin.final_pass import FinalPass, PassResult, TakeAudio, pcm_wav
from plugin.settings import FinalPassSettings, Settings
from plugin.stream import TalkiesStreamSession

MODEL = "istupakov/parakeet-tdt-0.6b-v2-onnx"
AUDIO = bytes(range(256)) * 21


@pytest.fixture
def speaches() -> Iterator[tuple[str, dict[str, Any], Event, Event]]:
    state: dict[str, Any] = {"status": 200, "text": "  Refined,\nwith punctuation.  ", "uploads": Queue()}
    request_index = count()
    requested = Event()
    respond = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            message = BytesParser(policy=default).parsebytes(self.headers.as_bytes() + body)
            request = (self.path, self.headers.get("Authorization"), {
                part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
                for part in message.walk() if part.get_content_disposition() == "form-data"
            })
            index = next(request_index)
            state["request"] = request
            state["uploads"].put(request[2]["file"])
            requested.set()
            gate = state["response_gates"][index] if "response_gates" in state else respond
            if not gate.wait(3):
                return
            status, text = state["responses"][index] if "responses" in state else (state["status"], state["text"])
            payload = json.dumps({"text": text}).encode()
            try:
                self.send_response(status)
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


def new_session(
    ws_url: str, http_url: str, *, timeout: float = 2, idle: float = 3, token: str = "", **segmentation: float,
) -> TalkiesStreamSession:
    # Settings parsing separately enforces HTTPS; use a plaintext origin only for this wire test.
    final_pass = FinalPassSettings(url=http_url, model=MODEL, token=token, timeout_s=timeout, **segmentation)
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
    pcm = tone(1000) if case == "empty_text" else AUDIO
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
            session.push_audio(pcm[:137])  # Split on an odd byte, as allowed by the Hermes ABC.
            if case == "talkies_error":
                assert talkies_closed.wait(2)
                assert session._done.wait(2)
            session.push_audio(pcm[137:])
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
            assert audio.readframes(audio.getnframes()) == pcm  # Whole take, no Talkies-only padding.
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


def tone(ms: int, amplitude: int = 2800) -> bytes:
    period = pack("<20h", *([amplitude] * 10 + [-amplitude] * 10))
    return period * (16 * ms // 20)


def quiet(ms: int) -> bytes:
    return pack("<h", 12) * (16 * ms)  # Low-level noise, not digital silence.


def read_upload(uploads: Queue[bytes]) -> bytes:
    with wave.open(io.BytesIO(uploads.get(timeout=1.5)), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        return wav.readframes(wav.getnframes())


@contextmanager
def scripted_talkies(stages: list[tuple[bytes, str]]) -> Iterator[tuple[str, Event]]:
    saw_end = Event()

    def talkies(ws: ServerConnection) -> None:
        ws.recv(timeout=3)
        ws.send('{"type":"ready"}')
        for pcm, text in stages:
            received = bytearray()
            while len(received) < len(pcm):
                frame = ws.recv(timeout=3)
                assert isinstance(frame, bytes)
                received.extend(frame)
            assert received == pcm
            ws.send(json.dumps({"type": "partial", "text": text}))
        assert ws.recv(timeout=3) == bytes(320)  # Talkies-only tail padding.
        assert json.loads(ws.recv(timeout=3))["type"] == "end"
        saw_end.set()
        ws.send('{"type":"final","text":"LIVE FALLBACK"}')
        ws.send('{"type":"stats","canceled":false}')

    with talkies_wire(talkies) as ws_url:
        yield ws_url, saw_end


def push_stage(session: TalkiesStreamSession, stage: tuple[bytes, str]) -> None:
    pcm, text = stage
    session.push_audio(pcm[:137])
    session.push_audio(pcm[137:])
    assert_preview(session, text)


def assert_preview(session: TalkiesStreamSession, text: str) -> None:
    deadline = monotonic() + 2
    while session.partial_transcript() != text and monotonic() < deadline:
        sleep(0.005)
    assert session.partial_transcript() == text


@pytest.mark.parametrize("case", ["timestamps", "no-words", "tail-limit", "segment-error", "skip-empty"])
def test_completed_segments_replace_live_preview_mid_take(
    case: str, speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, state, _, _ = speaches
    timed = case != "no-words"
    limit = 4 if case == "tail-limit" else 0
    gates = [Event(), Event(), Event()]
    state["response_gates"] = gates
    second_result = {"segment-error": (500, "Do not use"), "skip-empty": (200, "")}.get(case, (200, "Second result"))
    state["responses"] = [(200, "Refined start"), second_result, (200, "Third result.")]
    uploads: Queue[bytes] = state["uploads"]
    stages = [tone(600) + quiet(200) + tone(200), tone(200), tone(200) + quiet(100), tone(200)]
    live = ["Draft start Later ta" if timed else "Draft start", "Draft start Later tail",
            "Draft start Later tail!", "Draft start Later tail! Stay here"]

    def delta(kind: str, text: str, *words: tuple[str, float, float]) -> dict[str, object]:
        return {"type": kind, "text": text,
                "words": [{"word": word, "start": start, "end": end} for word, start, end in words]}

    events = [
        delta("partial", "DraftstartLaterta", ("Draft", 0.03, 0.21), ("start", 0.24, 0.59), ("Later", 0.82, 0.97)),
        delta("partial", "il"),
        delta("endpoint", "!", ("tail!", 0.98, 1.24)),
        delta("partial", "Stayhere", ("Stay", 1.52, 1.58)),
        delta("final", "", ("here", 1.61, 1.69)),
    ] if timed else [delta("partial", text) for text in live] + [delta("final", live[-1])]

    def talkies(ws: ServerConnection) -> None:
        assert json.loads(ws.recv(timeout=3))["word_timestamps"] is True
        ws.send('{"type":"ready"}')
        for pcm, event in zip(stages, events[:-1], strict=True):
            received = bytearray()
            while len(received) < len(pcm):
                frame = ws.recv(timeout=3)
                assert isinstance(frame, bytes)
                received.extend(frame)
            assert received == pcm
            ws.send(json.dumps(event))
        assert json.loads(ws.recv(timeout=3)) == {"type": "end"}
        ws.send(json.dumps(events[-1]))
        ws.send('{"type":"stats","canceled":false}')

    with talkies_wire(talkies) as ws_url:
        settings = FinalPassSettings(url, MODEL, "", 3, 0.4, 1.2, 100)
        session = TalkiesStreamSession(
            Settings(ws_url, "", "test", "dummy-token", 0, 10, "delta" if timed else "snapshot", limit, settings), "en",
        )
        remaining = iter(stages)
        try:
            push_stage(session, (next(remaining), live[0]))
            # The forced cut goes back to 0.70 s. In delta mode "Later" was
            # already confirmed at the cut but falls *after* it in the audio.
            push_stage(session, (next(remaining), live[1]))
            assert read_upload(uploads) == tone(600) + quiet(100)
            gates[0].set()
            assert_preview(session, "Refined start Later tail")

            session.push_audio(next(remaining))
            assert read_upload(uploads) == quiet(100) + tone(600) + quiet(50)
            session.push_audio(next(remaining))
            assert_preview(session, "… Later tail! Stay here" if limit else "Refined start Later tail! Stay here")
            gates[1].set()
            expected = {
                "segment-error": live[-1],
                "skip-empty": "Refined start Stay here",
                "tail-limit": "… Second result Stay here",
            }.get(case, "Refined start. Second result Stay here")
            assert_preview(session, expected)
            gates[2].set()
            final = {
                "segment-error": live[-1],
                "skip-empty": "Refined start. Third result.",
            }.get(case, "Refined start. Second result! Third result.")
            assert session.finalize()["transcript"] == final
            if case != "segment-error":
                assert read_upload(uploads) == quiet(50) + stages[3]
            assert uploads.empty()
        finally:
            for gate in gates:
                gate.set()
            for pcm in remaining:
                session.push_audio(pcm)
            session.finalize()


def test_punctuated_pauses_upload_before_stop_in_order_without_losing_pcm(
    speaches: tuple[str, dict[str, Any], Event, Event], caplog: pytest.LogCaptureFixture,
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    state["responses"] = [(200, "  First sentence.\n"), (200, "Second one!"), (200, "\tAnd the tail. ")]
    stages = [
        (tone(6000) + quiet(900), "Too early."),
        (tone(10000, 3500) + quiet(500), "Still talking"),
        (tone(300) + quiet(100), "First sentence."),
        (quiet(200), "First sentence."),
        (quiet(200), "First sentence."),
        (tone(16000, 4700) + quiet(500), "First sentence. Second one!"),
        (tone(300, 6200), "First sentence. Second one! And the tail"),
    ]
    with scripted_talkies(stages) as (ws_url, saw_end), caplog.at_level("INFO"):
        session = new_session(ws_url, url, timeout=3)
        try:
            for stage in stages[:4]:
                push_stage(session, stage)
                assert uploads.empty()
            push_stage(session, stages[4])
            try:
                first = read_upload(uploads)
            finally:
                for stage in stages[5:]:
                    push_stage(session, stage)
            with ThreadPoolExecutor() as pool:
                result = pool.submit(session.finalize)
                try:
                    assert saw_end.wait(1.5)
                    with pytest.raises(Empty):
                        uploads.get(timeout=0.15)  # First response still blocked; no second POST.
                finally:
                    respond.set()
                assert result.result(timeout=2)["transcript"] == "First sentence. Second one! And the tail."
        finally:
            respond.set()
            session.finalize()
    second, tail_pcm = read_upload(uploads), read_upload(uploads)
    assert first == b"".join(pcm for pcm, _ in stages[:3]) + quiet(150)
    assert second == quiet(250) + tone(16000, 4700) + quiet(250)
    assert tail_pcm == quiet(250) + stages[-1][0]
    assert uploads.empty()
    assert "outcome=used segments=3 forced=0" in caplog.text


@pytest.mark.parametrize("case", ["short", "continuous", "max_then_pause"])
def test_take_only_cuts_at_qualified_pauses(
    case: str, speaches: tuple[str, dict[str, Any], Event, Event], caplog: pytest.LogCaptureFixture,
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    if case != "max_then_pause":
        respond.set()
    before_max = tone(500) + quiet(80)
    cross_max = tone(800, 4100)
    stages = [(tone(100) + quiet(100), "Short.")] if case == "short" else [
        (before_max, "No punctuation"), (cross_max, "Still no punctuation"),
    ]
    if case == "max_then_pause":
        state["responses"] = [(200, "First part"), (200, "and the remainder")]
        stages.extend([(quiet(100), "At a pause"), (tone(200), "And I go on")])
    with scripted_talkies(stages) as (ws_url, _), caplog.at_level("INFO"):
        session = new_session(ws_url, url, segment_min_s=0.4, segment_max_s=1.2, min_silence_ms=100)
        try:
            for pcm, text in stages[:2]:
                push_stage(session, (pcm, text))
                assert uploads.empty()
            if case == "max_then_pause":
                push_stage(session, stages[2])
                try:
                    assert read_upload(uploads) == before_max + cross_max + quiet(50)
                finally:
                    push_stage(session, stages[3])
                respond.set()
                assert session.finalize()["transcript"] == "First part and the remainder"
                assert read_upload(uploads) == quiet(50) + stages[3][0]
                assert "outcome=used segments=2 forced=1" in caplog.text
            else:
                assert session.finalize()["transcript"] == "Refined, with punctuation."
                assert read_upload(uploads) == b"".join(pcm for pcm, _ in stages)
            assert uploads.empty()
        finally:
            respond.set()
            session.finalize()


@pytest.mark.parametrize(("case", "outcome"), [
    ("segment_error", "fallback:http_500"), ("tail_error", "fallback:http_503"),
    ("tail_empty", "fallback:empty_text"),
    ("segment_timeout", "fallback:timeout"), ("stop_budget", "fallback:timeout"), ("audio_limit", "fallback:audio_limit"),
])
def test_segmented_take_uses_only_live_text_on_fallback(
    case: str, outcome: str, speaches: tuple[str, dict[str, Any], Event, Event],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    tail = tone(1000) if case == "tail_empty" else tone(200)
    stages = [(tone(600) + quiet(100), "First."), (tail, "First. Then more")]
    state["responses"] = [
        (500 if case == "segment_error" else 200, "Do not use this."),
        (200, "") if case == "tail_empty" else (503, "Do not use this either."),
    ]
    if case == "stop_budget":
        monkeypatch.setattr("plugin.stream._FINALIZE_TIMEOUT", 0.4)
    elif case == "segment_error":
        respond.set()
    if case == "audio_limit":
        # The tail alone is within the cap, but the cumulative size is not.
        monkeypatch.setattr("plugin.final_pass.MAX_PCM_BYTES", len(stages[0][0]))
    timeout = 0.5 if case == "segment_timeout" else 3
    with scripted_talkies(stages) as (ws_url, _), caplog.at_level("INFO"):
        session = new_session(ws_url, url, timeout=timeout, segment_min_s=0.4, segment_max_s=1.2, min_silence_ms=100)
        push_stage(session, stages[0])
        try:
            assert read_upload(uploads) == tone(600) + quiet(50)
        finally:
            push_stage(session, stages[1])
        if case in ("tail_error", "tail_empty"):
            respond.set()
        started = monotonic()
        try:
            assert session.finalize()["transcript"] == "LIVE FALLBACK"
            if case in ("stop_budget", "segment_timeout"):
                assert monotonic() - started < 1.3  # Neither deadline waits for the fake server's response.
        finally:
            respond.set()
        assert session._done.wait(1.5)
    if case in ("tail_error", "tail_empty"):
        assert read_upload(uploads) == quiet(50) + stages[1][0]
    with pytest.raises(Empty):
        uploads.get(timeout=0.15)
    assert f"outcome={outcome} segments={1 if case == 'audio_limit' else 2}" in caplog.text
    assert "Do not use this" not in caplog.text


def stop_take(take: TakeAudio) -> PassResult:
    started = monotonic()
    attempt = take.start(started, started + 3)
    return attempt.wait(started) if isinstance(attempt, FinalPass) else attempt


@pytest.mark.parametrize("click", [False, True], ids=["silent", "click"])
def test_sentence_cut_keeps_refinement_when_tail_has_no_words(
    click: bool, speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    state["responses"] = [(200, "Refined sentence."), (200, "")]
    respond.set()
    take = TakeAudio(FinalPassSettings(url, MODEL, "", 2, 0.4, 2, 100))
    speech = tone(1200)
    take.append(speech + quiet(100))
    take.update_text("Live sentence.")
    assert read_upload(uploads) == speech + quiet(50)
    tail = quiet(20) + (pack("<h", 32767) if click else pack("<h", 12)) + quiet(100)
    take.append(tail)
    result = stop_take(take)
    assert (result.outcome, result.text) == ("used", "Refined sentence.")
    if click:
        assert read_upload(uploads) == quiet(50) + tail
    assert uploads.empty()


@pytest.mark.parametrize("pcm", [quiet(200), quiet(180) + bytes(30)], ids=["full-frames", "partial-frame"])
def test_quiet_take_does_not_upload(
    pcm: bytes, speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, _, requested, respond = speaches
    respond.set()
    take = TakeAudio(FinalPassSettings(url, MODEL, "", 2))
    take.append(pcm)
    assert stop_take(take).outcome == "fallback:empty_audio"
    assert not requested.is_set()


@pytest.mark.parametrize("brief_pause", [False, True], ids=["late-during-voice", "voice-resumed"])
def test_live_mark_does_not_carry_into_next_pause(
    brief_pause: bool, speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, state, requested, respond = speaches
    respond.set()
    take = TakeAudio(FinalPassSettings(url, MODEL, "", 2, 0.4, 2, 100))
    speech = tone(600) + (quiet(40) if brief_pause else b"")
    take.append(speech)
    take.update_text("That was the previous sentence.")
    resumed = tone(80) if brief_pause else b""
    take.append(resumed + quiet(120))
    assert stop_take(take).outcome == "used"
    assert requested.is_set()
    assert read_upload(state["uploads"]) == speech + resumed + quiet(120)
    assert state["uploads"].empty()


@pytest.mark.parametrize(("speech_before_mark", "live", "first", "second", "expected"), [
    (600, "Live.", "First clause,", "second clause", "First clause. second clause"),
    (600, "Live.", 'First clause?"', "Second clause", 'First clause?" Second clause'),
    (600, "Live!", "First clause:", "Second clause", "First clause! Second clause"),
    (900, "Live", "First clause;", "Second clause", "First clause. Second clause"),
    (900, "Live", "First clause,", "I continued", "First clause, I continued"),
    (900, "Live", "First clause,", "I’ll continue", "First clause, I’ll continue"),
    (900, "Live", "First clause:", "It continued", "First clause. It continued"),
])
def test_join_repairs_only_previous_part(
    speech_before_mark: int, live: str, first: str, second: str, expected: str,
    speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    state["responses"] = [(200, first), (200, second)]
    respond.set()
    take = TakeAudio(FinalPassSettings(url, MODEL, "", 2, 0.4, 0.9, 100))
    speech = tone(speech_before_mark)
    take.append(speech + quiet(100))
    take.update_text(live)
    assert read_upload(uploads) == speech + quiet(50)
    take.append(tone(200))
    result = stop_take(take)
    assert (result.outcome, result.text) == ("used", expected)
    assert read_upload(uploads) == quiet(50) + tone(200)
    assert uploads.empty()


def test_forced_cut_uses_longest_completed_pause(
    speaches: tuple[str, dict[str, Any], Event, Event],
) -> None:
    url, state, _, respond = speaches
    uploads: Queue[bytes] = state["uploads"]
    respond.set()
    take = TakeAudio(FinalPassSettings(url, MODEL, "", 2, 0.4, 1.8, 100))
    too_early = tone(20) + quiet(360)
    speech = tone(200)
    longest = quiet(300)
    remainder = tone(300, 4700) + quiet(120) + tone(240)
    take.append(too_early + speech + longest + remainder)  # 1.54 s; no cut yet.
    assert uploads.empty()
    crossing = tone(300, 6400)
    take.append(crossing)  # Cross the maximum during speech, not during the next pause.
    assert read_upload(uploads) == too_early + speech + quiet(150)
    next_crossing = tone(700)
    take.append(next_crossing)
    # The shorter pause was already scanned but now belongs to the next segment.
    assert read_upload(uploads) == quiet(150) + tone(300, 4700) + quiet(60)
    assert stop_take(take).outcome == "used"
    assert read_upload(uploads) == quiet(60) + tone(240) + crossing + next_crossing
    assert uploads.empty()


def test_wav_wrap_preserves_samples_and_parameters() -> None:
    frames = b"\x00\x80\x00\x00\xff\x7f"
    with wave.open(pcm_wav(frames), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, 16000, 3)
        assert audio.readframes(3) == frames
