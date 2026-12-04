"""Resolve Talkies configuration and credentials inside the caller's Hermes profile."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from hermes_cli.config import get_env_value, load_config

PROVIDER = "talkies"
DEFAULT_MODEL = "nemotron-3.5-asr-0.6b"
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
class Settings:
    ws_url: str
    rest_url: str
    model: str
    token: str = field(repr=False)
    tail_padding_ms: int
    idle_timeout_s: float
    mode: PartialMode
    partial_tail_words: int

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}


def _text(section: dict[str, Any], key: str, default: str = "") -> str:
    value = section.get(key, default)
    if not isinstance(value, str):
        raise TalkiesError(f"stt.talkies.{key} must be a string")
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


def _token(section: dict[str, Any]) -> str:
    env = _text(section, "token_env", "TALKIES_STT_TOKEN")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
        raise TalkiesError("stt.talkies.token_env must be an environment variable name")
    token = (get_env_value(env) or "").strip()
    if not token or not all(33 <= ord(character) <= 126 for character in token):
        raise TalkiesError("Talkies bearer token is missing or invalid; check token_env and the Hermes .env")
    return token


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
    tail_words = section.get("partial_tail_words", 12)
    if type(tail_words) is not int or not 0 <= tail_words <= 1000:
        raise TalkiesError("stt.talkies.partial_tail_words must be an integer from 0 to 1000")
    return Settings(ws_url, rest_url, resolved_model, _token(section), padding, float(idle),
                    partial_mode, tail_words)


def success(text: str) -> dict[str, Any]:
    return {"success": True, "transcript": text, "provider": PROVIDER}


def failure(message: str) -> dict[str, Any]:
    return {"success": False, "transcript": "", "provider": PROVIDER, "error": message}
