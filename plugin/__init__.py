"""Hermes entry point and Talkies file-transcription provider."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

import httpx
from agent.transcription_provider import (
    TranscriptionProvider,
    TranscriptionStreamSession,
)

from .final_pass import request_transcript
from .settings import (
    DEFAULT_MODEL,
    PROVIDER,
    FinalPassSettings,
    Settings,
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

_LOG = logging.getLogger(__name__)
_FILE_TIMEOUT_S = 60.0
_FILE_ERROR = "Could not complete Talkies file transcription; check the configuration and server"


def _file_final_pass(settings: FinalPassSettings, path: Path, language: str) -> tuple[str, str]:
    def request() -> tuple[str, str]:
        with path.open("rb") as audio:
            # A whole file has the file budget, not the per-segment live timeout.
            return asyncio.run(request_transcript(settings, audio, _FILE_TIMEOUT_S,
                                                  filename=path.name, content_type=None, language=language))

    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # The synchronous provider can be called from a thread already running a loop.
            with ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(request).result()
        return request()
    except (TimeoutError, httpx.TimeoutException):
        return "", "fallback:timeout"
    except Exception:
        # Optional endpoint failures must not suppress the Talkies batch attempt.
        return "", "fallback:request_error"


def _talkies_batch(settings: Settings, path: Path, language: str) -> dict[str, Any]:
    form = {"model": settings.model, "language": language, "response_format": "json"}
    with path.open("rb") as audio, httpx.Client(timeout=_FILE_TIMEOUT_S, trust_env=False) as client:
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
            return self._transcribe_file(file_path, model, language)
        return failure(_FILE_ERROR)

    @staticmethod
    def _transcribe_file(file_path: str, model: str | None, language: str | None) -> dict[str, Any]:
        started = monotonic()
        pass_outcome = "not_attempted"
        pass_s = 0.0
        batch_started: float | None = None
        served_by = "none"
        try:
            path = Path(file_path)
            settings = load_settings(model=model)
            language = language or "en"
            text = ""
            if settings.final_pass is None:
                pass_outcome = "disabled"
            else:
                pass_started = monotonic()
                text, pass_outcome = _file_final_pass(settings.final_pass, path, language)
                pass_s = monotonic() - pass_started
            if text:
                result = success(text)
                served_by = "final_pass"
            else:
                batch_started = monotonic()
                result = _talkies_batch(settings, path, language)
                if result["success"]:
                    served_by = "talkies_batch"
        except TalkiesError as exc:
            result = failure(str(exc))
        except OSError:
            result = failure("Could not read the audio file")
        except httpx.TimeoutException:
            result = failure("Talkies file transcription timed out")
        except httpx.HTTPError:
            result = failure("Could not reach the Talkies file transcription endpoint")
        except Exception:
            result = failure(_FILE_ERROR)
        ended = monotonic()
        _LOG.info("Talkies file transcription total_s=%.3f final_pass_s=%.3f batch_s=%.3f "
                  "outcome=%s final_pass_outcome=%s served_by=%s", ended - started, pass_s,
                  ended - batch_started if batch_started is not None else 0.0,
                  "success" if result["success"] else "failure", pass_outcome, served_by)
        return result


def register(ctx: PluginContext) -> None:
    ctx.register_transcription_provider(TalkiesProvider())
