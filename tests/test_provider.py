from __future__ import annotations

import re
import socket
from pathlib import Path

import pytest
from agent.secret_scope import (
    load_env_file,
    reset_multiplex_context,
    reset_secret_scope,
    set_multiplex_context,
    set_secret_scope,
)
from agent.transcription_provider import TranscriptionProvider
from agent.transcription_registry import get_provider
from hermes_cli.config import load_config
from hermes_cli.plugins import PluginManager, scan_directory
from speech.transcription.streaming import streaming_available

from plugin import TalkiesProvider
from plugin.settings import TalkiesError, load_settings


def test_profile_config_and_env_are_resolved_at_call_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = TalkiesProvider()
    assert isinstance(provider, TranscriptionProvider)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("TALKIES_TEST_PROFILE_TOKEN", raising=False)
    (tmp_path / "config.yaml").write_text("stt:\n  talkies:\n    url: wss://example.test\n"
                                         "    token_env: TALKIES_TEST_PROFILE_TOKEN\n"
                                         "    model: sherpa-zipformer-en-int8-left-64\n", encoding="utf-8")
    assert load_config()["stt"]["talkies"]["url"] == "wss://example.test"
    assert not provider.is_available()
    dotenv = tmp_path / ".env"
    dotenv.write_text("TALKIES_TEST_PROFILE_TOKEN=dummy-local-test-token\n", encoding="utf-8")
    monkeypatch.setenv("TALKIES_TEST_PROFILE_TOKEN", "dummy-ambient-token")
    multiplex = set_multiplex_context(True)
    try:
        scope = set_secret_scope(load_env_file(dotenv))
        try:
            assert provider.is_available()
            assert load_settings().auth_headers == {"Authorization": "Bearer dummy-local-test-token"}
            assert provider.default_model() == "sherpa-zipformer-en-int8-left-64"
            assert provider.transcribe(str(tmp_path / "no.wav")) == {
                "success": False, "transcript": "", "provider": "talkies", "error": "Could not read the audio file",
            }
        finally:
            reset_secret_scope(scope)

        # The active scope is authoritative even if the ambient env and on-disk .env contain a value.
        scope = set_secret_scope({})
        try:
            assert not provider.is_available()
        finally:
            reset_secret_scope(scope)
    finally:
        reset_multiplex_context(multiplex)


def test_connection_refused_fails_open_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    caplog.set_level("INFO", logger="plugin.stream")
    # Bind without listen: the port can't be stolen during the test, but connections are refused.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        (_, port) = sock.getsockname()
        (tmp_path / "config.yaml").write_text(f"stt:\n  talkies:\n    url: ws://127.0.0.1:{port}\n", encoding="utf-8")
        with pytest.raises(TalkiesError, match="Could not connect to Talkies"):
            TalkiesProvider().open_stream_session()

    (message,) = (record.getMessage() for record in caplog.records if record.name == "plugin.stream")
    assert re.fullmatch(r"Talkies live take open_s=\d+\.\d{3} first_partial_s=none partial_count=0 "
                        r"outcome=connect_failed reason_class=TalkiesError", message)


def _write_stt_config(tmp_path: Path, *, talkies: str) -> None:
    (tmp_path / "config.yaml").write_text(f"stt:\n  talkies:\n    url: ws://127.0.0.1:9\n{talkies}", encoding="utf-8")


@pytest.mark.parametrize(
    "invalid",
    [
        "    partial_tail_words: true\n",      # booleans are rejected, not accepted as 1
        "    partial_tail_words: false\n",
        "    partial_tail_words: 12.0\n",       # floats are rejected
        "    partial_tail_words: -1\n",        # below the floor
        "    partial_tail_words: 1001\n",      # above the ceiling
        "    partial_tail_words: twelve\n",    # non-numeric text
    ],
)
def test_partial_tail_words_rejects_invalid_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    _write_stt_config(tmp_path, talkies=invalid)
    with pytest.raises(TalkiesError, match="partial_tail_words"):
        load_settings()


@pytest.mark.parametrize(("yaml", "expected"), [("    partial_tail_words: 20\n", 20), ("", 0)])
def test_partial_tail_words_accepts_valid_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yaml: str, expected: int) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    _write_stt_config(tmp_path, talkies=yaml)
    assert load_settings().partial_tail_words == expected


@pytest.mark.parametrize(
    ("yaml", "field"),
    [
        ("    final_pass: []\n", "final_pass"),
        ("      enabled: 'true'\n", "enabled"),
        ("      enabled: true\n", "url"),
        ("      url: http://example.test\n", "url"),
        ("      url: https://example.test/v1\n", "url"),
        ("      url: https://dummy-secret@example.test\n", "url"),
        ("      url: https://example.test?dummy-secret\n", "url"),
        ("      url: https://example.test:abc\n", "url"),
        ("      model: 42\n", "model"),
        ("      token_env: dummy-secret\n", "token_env"),
        ("      token_env: MISSING_FINAL_PASS_TOKEN\n", "token_env"),
        ("      timeout_s: true\n", "timeout_s"),
        ("      timeout_s: 0\n", "timeout_s"),
        ("      timeout_s: -2\n", "timeout_s"),
        ("      timeout_s: .inf\n", "timeout_s"),
        ("      timeout_s: '6'\n", "timeout_s"),
    ],
)
def test_final_pass_rejects_invalid_config_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yaml: str, field: str,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    monkeypatch.delenv("MISSING_FINAL_PASS_TOKEN", raising=False)
    if yaml.startswith("      "):
        yaml = "    final_pass:\n" + yaml
        if field not in ("url", "enabled"):
            yaml += "      enabled: true\n      url: https://example.test\n"
    _write_stt_config(tmp_path, talkies=yaml)
    path = "stt.talkies.final_pass" + (f".{field}" if field != "final_pass" else "")
    with pytest.raises(TalkiesError, match=path) as rejected:
        load_settings()
    assert "dummy-secret" not in str(rejected.value)


@pytest.mark.parametrize("field", ["segment_min_s", "segment_max_s", "min_silence_ms"])
@pytest.mark.parametrize("value", ["true", "0", "-1", ".inf", ".nan", "'700'", "null"])
def test_final_pass_rejects_invalid_segment_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    _write_stt_config(tmp_path, talkies="    final_pass:\n      enabled: true\n      url: https://speaches.example.com\n"
                      f"      {field}: {value}\n")
    with pytest.raises(TalkiesError, match=rf"stt\.talkies\.final_pass\.{field}"):
        load_settings()


def test_final_pass_rejects_max_below_min(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    _write_stt_config(tmp_path, talkies="    final_pass:\n      enabled: true\n      url: https://speaches.example.com\n"
                      "      segment_min_s: 45.5\n      segment_max_s: 45\n")
    with pytest.raises(TalkiesError, match=r"stt\.talkies\.final_pass\.segment_max_s.*segment_min_s"):
        load_settings()


def test_final_pass_opt_in_and_default_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TALKIES_STT_TOKEN", "dummy-local-test-token")
    _write_stt_config(tmp_path, talkies="    final_pass:\n      url: https://example.test\n")
    assert load_settings().final_pass is None
    _write_stt_config(tmp_path, talkies="    final_pass:\n      enabled: true\n      url: https://example.test/\n")
    final_pass = load_settings().final_pass
    assert final_pass is not None
    assert final_pass.url == "https://example.test/v1/audio/transcriptions"
    assert final_pass.model == "istupakov/parakeet-tdt-0.6b-v2-onnx"
    assert final_pass.timeout_s == 6
    assert (final_pass.segment_min_s, final_pass.segment_max_s) == (15, 30)
    assert final_pass.min_silence_ms == 500
    assert final_pass.auth_headers == {}
    monkeypatch.setenv("TEST_SPEACHES_TOKEN", "dummy-speaches-token")
    _write_stt_config(tmp_path, talkies="    final_pass:\n      enabled: true\n      url: https://example.test\n"
                                      "      token_env: TEST_SPEACHES_TOKEN\n      timeout_s: 1.25\n"
                                      "      min_silence_ms: 640\n")
    final_pass = load_settings().final_pass
    assert final_pass is not None
    assert final_pass.timeout_s == 1.25
    assert final_pass.min_silence_ms == 640
    assert final_pass.auth_headers == {"Authorization": "Bearer dummy-speaches-token"}
    assert "dummy-speaches-token" not in repr(final_pass)


def test_real_hermes_loader_registers_streaming_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n  isolation: in_process\n"
                                         "stt:\n  enabled: true\n  provider: talkies\n  streaming: true\n",
                                         encoding="utf-8")
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "talkies-stt").symlink_to(Path(__file__).resolve().parents[1] / "plugin", target_is_directory=True)
    manifests = scan_directory(plugins, "user")
    assert [manifest.name for manifest in manifests] == ["talkies-stt"]
    manager = PluginManager(owner_home=tmp_path)
    try:
        manager._load_plugin(manifests[0])
        assert isinstance(get_provider("talkies"), TranscriptionProvider)
        assert streaming_available()
    finally:
        manager.unload()
    assert get_provider("talkies") is None
