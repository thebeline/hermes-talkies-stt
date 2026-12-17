"""Resolve Talkies configuration and credentials inside the caller's Hermes profile."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from agent.secret_scope import get_secret
from hermes_cli.config import load_config

PROVIDER = "talkies"
DEFAULT_MODEL = "nemotron-3.5-asr-0.6b"
DEFAULT_FINAL_PASS_MODEL = "istupakov/parakeet-tdt-0.6b-v2-onnx"
_SEGMENT_MIN_S = 45
_SEGMENT_MAX_S = 120
_SEGMENT_PAUSE_MS = 700
_FINAL_PASS = "stt.talkies.final_pass"
ASR_PATH = "/v1/audio/transcriptions"
STREAM_PATH = ASR_PATH + "/stream"
PartialMode = Literal["snapshot", "delta"]
_MODEL_MODES: dict[str, PartialMode] = {
    "sherpa-zipformer-en-int8-left-64": "snapshot",
    DEFAULT_MODEL: "delta",
}


class TalkiesError(RuntimeError):
    """A user-facing error whose text excludes credentials and wire payloads."""


@dataclass(frozen=True)
class FinalPassSettings:
    url: str
    model: str
    token: str = field(repr=False)
    timeout_s: float
    segment_min_s: float = _SEGMENT_MIN_S
    segment_max_s: float = _SEGMENT_MAX_S
    segment_pause_ms: float = _SEGMENT_PAUSE_MS

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}


@dataclass(frozen=True)
class Settings:
    ws_url: str
    rest_url: str
    model: str
    token: str = field(repr=False)
    tail_padding_ms: int
    idle_timeout_s: float
    mode: PartialMode
    partial_tail_words: int
    final_pass: FinalPassSettings | None = None

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}


def _text(section: dict[str, Any], key: str, default: str = "", *, prefix: str = "stt.talkies") -> str:
    value = section.get(key, default)
    if not isinstance(value, str):
        raise TalkiesError(f"{prefix}.{key} must be a string")
    return value.strip() or default


def _section() -> dict[str, Any]:
    stt = load_config().get("stt")
    section = stt.get(PROVIDER) if isinstance(stt, dict) else None
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise TalkiesError("stt.talkies must be a configuration object")
    return section


def configured_model() -> str:
    return _text(_section(), "model", DEFAULT_MODEL)


def _urls(url: str) -> tuple[str, str]:
    try:
        address = urlsplit(url)
        valid = (
            address.scheme in ("ws", "wss") and address.hostname and address.port != 0
            and address.username is None and address.password is None
            and not any(character.isspace() for character in url)
            and not address.query and not address.fragment and "?" not in url and "#" not in url
            and address.path.rstrip("/") in ("", STREAM_PATH)
        )
    except ValueError:
        valid = False
    if not valid:
        raise TalkiesError("Set stt.talkies.url to a ws:// or wss:// origin or the Talkies stream URL")
    http_scheme = "https" if address.scheme == "wss" else "http"
    return (
        urlunsplit((address.scheme, address.netloc, STREAM_PATH, "", "")),
        urlunsplit((http_scheme, address.netloc, ASR_PATH, "", "")),
    )


def _check_token_env(env: str, prefix: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
        raise TalkiesError(f"{prefix}.token_env must be an environment variable name")


def _bearer(env: str, error: str) -> str:
    token = (get_secret(env) or "").strip()
    if not token or not all(33 <= ord(character) <= 126 for character in token):
        raise TalkiesError(error)
    return token


def _token(section: dict[str, Any]) -> str:
    env = _text(section, "token_env", "TALKIES_STT_TOKEN")
    _check_token_env(env, "stt.talkies")
    return _bearer(env, "Talkies bearer token is missing or invalid; check token_env and the Hermes .env")


def final_pass_url(origin: str) -> str:
    """Return the transcription endpoint for a credential-free HTTPS origin."""
    try:
        address = urlsplit(origin)
        if (
            address.scheme == "https" and address.hostname and address.port != 0
            and not address.netloc.endswith(":") and address.username is None and address.password is None
            and address.path in ("", "/") and not any(char in origin for char in "?#\\")
            and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in origin)
        ):
            return urlunsplit((address.scheme, address.netloc, ASR_PATH, "", ""))
    except ValueError:
        pass
    raise TalkiesError(f"Set {_FINAL_PASS}.url to an https:// origin without credentials")


def _positive_final_pass_number(raw: dict[str, Any], key: str, default: float, unit: str) -> float:
    value = raw.get(key, default)
    try:
        if type(value) in (int, float) and math.isfinite(value) and value > 0:
            return float(value)
    except OverflowError:
        pass
    raise TalkiesError(f"{_FINAL_PASS}.{key} must be a positive finite number of {unit}")


def _final_pass_settings(raw: object) -> FinalPassSettings | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TalkiesError(f"{_FINAL_PASS} must be a configuration object")
    enabled = raw.get("enabled", False)
    if type(enabled) is not bool:
        raise TalkiesError(f"{_FINAL_PASS}.enabled must be a boolean")
    origin = _text(raw, "url", prefix=_FINAL_PASS)
    url = final_pass_url(origin) if enabled or origin else ""
    model = _text(raw, "model", DEFAULT_FINAL_PASS_MODEL, prefix=_FINAL_PASS)
    env = _text(raw, "token_env", prefix=_FINAL_PASS)
    if env:
        _check_token_env(env, _FINAL_PASS)
    timeout = _positive_final_pass_number(raw, "timeout_s", 6, "seconds")
    minimum = _positive_final_pass_number(raw, "segment_min_s", _SEGMENT_MIN_S, "seconds")
    maximum = _positive_final_pass_number(raw, "segment_max_s", _SEGMENT_MAX_S, "seconds")
    pause = _positive_final_pass_number(raw, "segment_pause_ms", _SEGMENT_PAUSE_MS, "milliseconds")
    if maximum < minimum:
        raise TalkiesError(f"{_FINAL_PASS}.segment_max_s must be greater than or equal to segment_min_s")
    if not enabled:
        return None
    token = _bearer(env, f"{_FINAL_PASS}.token_env refers to a missing or invalid bearer token") if env else ""
    return FinalPassSettings(url, model, token, timeout, minimum, maximum, pause)


def load_settings(*, model: str | None = None) -> Settings:
    section = _section()
    ws_url, rest_url = _urls(_text(section, "url"))
    resolved_model = model or _text(section, "model", DEFAULT_MODEL)
    mode = _text(section, "partial_mode", "auto")
    if mode not in ("auto", "snapshot", "delta"):
        raise TalkiesError("stt.talkies.partial_mode must be auto, snapshot, or delta")
    partial_mode: PartialMode = _MODEL_MODES.get(resolved_model, "snapshot") if mode == "auto" else (
        "delta" if mode == "delta" else "snapshot"
    )
    padding = section.get("tail_padding_ms", 500)
    if type(padding) is not int or not 0 <= padding <= 10000:
        raise TalkiesError("stt.talkies.tail_padding_ms must be an integer from 0 to 10000")
    idle = section.get("idle_timeout_s", 25)
    if type(idle) not in (int, float) or not math.isfinite(idle) or idle <= 0:
        raise TalkiesError("stt.talkies.idle_timeout_s must be a positive number of seconds")
    tail_words = section.get("partial_tail_words", 0)
    if type(tail_words) is not int or not 0 <= tail_words <= 1000:
        raise TalkiesError("stt.talkies.partial_tail_words must be an integer from 0 to 1000")
    return Settings(ws_url, rest_url, resolved_model, _token(section), padding, float(idle),
                    partial_mode, tail_words, _final_pass_settings(section.get("final_pass")))


def success(text: str) -> dict[str, Any]:
    return {"success": True, "transcript": text, "provider": PROVIDER}


def failure(message: str) -> dict[str, Any]:
    return {"success": False, "transcript": "", "provider": PROVIDER, "error": message}
