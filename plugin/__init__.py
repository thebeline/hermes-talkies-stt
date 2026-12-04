"""Hermes entry point and Talkies file-transcription provider."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from agent.transcription_provider import (
    TranscriptionProvider,
    TranscriptionStreamSession,
)

from .settings import (
    DEFAULT_MODEL,
    PROVIDER,
    TalkiesError,
    configured_model,
    failure,
    load_settings,
    success,
)
from .stream import TalkiesStreamSession, log_live_open_failure
from .transcript import normalize

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginContext


class TalkiesProvider(TranscriptionProvider):
    @property
    def name(self) -> str:
        return PROVIDER

    @property
    def streaming_capable(self) -> bool:
        return True

    def is_available(self) -> bool:
        # Hermes calls this on the picker path; invalid local config must not escape.
        with suppress(Exception):
            load_settings()
            return True
        return False

    def default_model(self) -> str:
        with suppress(Exception):
            return configured_model()
        return DEFAULT_MODEL

    def open_stream_session(
        self, *, language: str | None = None, prompt: str | None = None,
    ) -> TranscriptionStreamSession:
        # Talkies's streaming protocol does not accept a vocabulary prompt.
        settings = None
        try:
            settings = load_settings()
            return TalkiesStreamSession(settings, language or "en")
        except TalkiesError as exc:
            # Session construction already logs expected wire-open failures.
            if settings is None:
                log_live_open_failure(exc, outcome="config_error")
            raise
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            log_live_open_failure(exc, outcome="config_error" if settings is None else "open_failed")
            raise TalkiesError("Could not open the Talkies stream; check the provider configuration") from None

    def transcribe(
        self, file_path: str, *, model: str | None = None, language: str | None = None, **extra: Any,
    ) -> dict[str, Any]:
        # The Hermes file API must always get an envelope, never an exception or raw request details.
        with suppress(Exception):
            return self._transcribe_file(Path(file_path), model, language)
        return failure("Could not complete Talkies file transcription; check the configuration and server")

    @staticmethod
    def _transcribe_file(path: Path, model: str | None, language: str | None) -> dict[str, Any]:
        try:
            settings = load_settings(model=model)
            form = {"model": settings.model, "language": language or "en", "response_format": "json"}
            with path.open("rb") as audio, httpx.Client(timeout=60.0, trust_env=False) as client:
                response = client.post(settings.rest_url, data=form, files={"file": (path.name, audio)},
                                       headers=settings.auth_headers, follow_redirects=False)
            if response.status_code in (401, 403):
                return failure("Talkies rejected authentication; check the configured bearer token")
            if response.status_code == 404:
                return failure("Talkies file endpoint or model was not found; check the proxy route and enabled models")
            if not response.is_success:
                return failure(f"Talkies file transcription failed (HTTP {response.status_code})")
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                return failure("Talkies did not return a file transcript")
            return success(normalize(payload["text"]))
        except TalkiesError as exc:
            return failure(str(exc))
        except OSError:
            return failure("Could not read the audio file")
        except httpx.TimeoutException:
            return failure("Talkies file transcription timed out")
        except httpx.HTTPError:
            return failure("Could not reach the Talkies file transcription endpoint")


def register(ctx: PluginContext) -> None:
    ctx.register_transcription_provider(TalkiesProvider())
