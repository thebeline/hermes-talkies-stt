from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from struct import pack
from threading import Event, Thread
from time import sleep

import pytest

from plugin import TalkiesProvider
from plugin.settings import ASR_PATH, final_pass_url


@dataclass(frozen=True)
class Upload:
    endpoint: str
    path: str
    token: str | None
    filename: str | None
    audio: bytes
    fields: dict[str, str]


@contextmanager
def endpoint(
    name: str, uploads: list[Upload], status: int, body: bytes, *, stall: bool = False,
) -> Iterator[str]:
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = self.rfile.read(int(self.headers["Content-Length"]))
            message = BytesParser(policy=default).parsebytes(self.headers.as_bytes() + request)
            fields: dict[str, str] = {}
            filename = None
            audio = None
            for part in message.iter_parts():
                key = part.get_param("name", header="Content-Disposition")
                payload = part.get_payload(decode=True)
                assert isinstance(key, str) and isinstance(payload, bytes)
                if key == "file":
                    filename, audio = part.get_filename(), payload
                else:
                    fields[key] = payload.decode()
            assert audio is not None
            uploads.append(Upload(name, self.path, self.headers.get("Authorization"), filename, audio, fields))
            if stall:
                release.wait(3)
                return
            if name == "final_pass":
                sleep(0.02)  # Longer than the live timeout configured below.
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"127.0.0.1:{server.server_port}"
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=3)


@pytest.mark.parametrize(("case", "status", "body", "batch_status", "pass_outcome"), [
    ("success", 200, b'{"text":"  Refined   file transcript.  "}', 500, "used"),
    ("active_loop", 200, b'{"text":"  Refined   file transcript.  "}', 500, "used"),
    ("http_error", 503, b'{"text":"private failure payload"}', 200, "fallback:http_503"),
    ("timeout", 200, b"", 200, "fallback:timeout"),
    ("empty", 200, b'{"text":"   "}', 200, "fallback:empty_text"),
    ("invalid_response", 200, b"private malformed JSON", 200, "fallback:invalid_response"),
    ("batch_auth_error", 401, b"", 403, "fallback:http_401"),
    ("batch_model_error", 503, b"", 404, "fallback:http_503"),
    ("disabled", 200, b'{"text":"unused final pass"}', 200, "disabled"),
], ids=["success", "active-loop", "http-error", "timeout", "empty", "invalid-response", "batch-auth", "batch-model", "disabled"])
def test_file_transcription_routes_and_preserves_upload(
    case: str, status: int, body: bytes, batch_status: int, pass_outcome: str,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    # Sun AU, 8 kHz mono 16-bit PCM: this is not the live pipeline's 16 kHz WAV.
    samples = pack(">4h", 0, -32768, 32767, 0)
    audio_data = pack(">4s5I", b".snd", 24, len(samples), 3, 8000, 1) + samples
    audio_path = tmp_path / "private voice message.au"
    audio_path.write_bytes(audio_data)
    uploads: list[Upload] = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-batch-token")
    monkeypatch.setenv("TEST_FINAL_PASS_TOKEN", "dummy-final-token")
    # Only TLS is bypassed: settings still validate the configured origin and build the route.
    def loopback_final_pass_url(origin: str) -> str:
        return final_pass_url(origin).replace("https://", "http://", 1)

    monkeypatch.setattr("plugin.settings.final_pass_url", loopback_final_pass_url)
    if case == "timeout":
        monkeypatch.setattr("plugin._FILE_TIMEOUT_S", 0.2, raising=False)
    caplog.set_level("INFO", logger="plugin")
    with (
        endpoint("final_pass", uploads, status, body, stall=case == "timeout") as final,
        endpoint("talkies_batch", uploads, batch_status, json.dumps({"text": "Batch file transcript."}).encode()) as batch,
    ):
        (tmp_path / "config.yaml").write_text(
            f"stt:\n  talkies:\n    url: ws://{batch}\n    final_pass:\n"
            f"      enabled: {str(case != 'disabled').lower()}\n      url: https://{final}\n"
            "      model: final-file-model\n      token_env: TEST_FINAL_PASS_TOKEN\n      timeout_s: 0.001\n",
            encoding="utf-8",
        )
        provider = TalkiesProvider()

        def transcribe() -> dict[str, object]:
            return provider.transcribe(str(audio_path), model="batch-file-model", language="fr")

        async def transcribe_in_loop() -> dict[str, object]:
            return transcribe()

        result = asyncio.run(transcribe_in_loop()) if case == "active_loop" else transcribe()

    expected_batch = Upload("talkies_batch", ASR_PATH, "Bearer dummy-batch-token", audio_path.name, audio_data,
                            {"model": "batch-file-model", "language": "fr", "response_format": "json"})
    expected_pass = Upload("final_pass", ASR_PATH, "Bearer dummy-final-token", audio_path.name, audio_data,
                           {"model": "final-file-model", "language": "fr", "response_format": "json"})
    if pass_outcome == "used":
        assert result == {"success": True, "transcript": "Refined file transcript.", "provider": "talkies"}
        assert uploads == [expected_pass]
    else:
        assert uploads == ([expected_batch] if case == "disabled" else [expected_pass, expected_batch])
        if batch_status == 403:
            assert result == {"success": False, "transcript": "", "provider": "talkies",
                              "error": "Talkies rejected authentication; check the configured bearer token"}
        elif batch_status == 404:
            assert result == {"success": False, "transcript": "", "provider": "talkies",
                              "error": "Talkies file endpoint or model was not found; check the proxy route and enabled models"}
        else:
            assert result == {"success": True, "transcript": "Batch file transcript.", "provider": "talkies"}

    (summary,) = (record.getMessage() for record in caplog.records if record.name == "plugin")
    assert summary.startswith("Talkies file transcription ")
    assert f"final_pass_outcome={pass_outcome}" in summary
    served_by = "final_pass" if pass_outcome == "used" else "talkies_batch" if result["success"] else "none"
    assert f"served_by={served_by}" in summary
    assert f"outcome={'success' if result['success'] else 'failure'}" in summary
    assert "total_s=" in summary and "final_pass_s=" in summary and "batch_s=" in summary
    for sensitive in ("transcript.", "private", "dummy-", final, batch):
        assert sensitive not in summary
