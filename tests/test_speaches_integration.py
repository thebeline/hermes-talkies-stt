from __future__ import annotations

import asyncio
import os
import re
import wave
from io import BytesIO
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest

from plugin.final_pass import pcm_wav, request_transcript
from plugin.settings import DEFAULT_FINAL_PASS_MODEL, FinalPassSettings, final_pass_url


@pytest.mark.integration
def test_speaches_parakeet_transcription_and_latency() -> None:
    origin = os.environ.get("SPEACHES_TEST_URL")
    if not origin:
        pytest.skip("Set SPEACHES_TEST_URL to a Speaches HTTPS origin serving the Parakeet model")
    model = DEFAULT_FINAL_PASS_MODEL
    settings = FinalPassSettings(final_pass_url(origin), model, os.environ.get("SPEACHES_TEST_TOKEN", ""), 30)
    parts = urlsplit(settings.url)
    models_url = urlunsplit((parts.scheme, parts.netloc, "/v1/models", "", ""))
    try:
        models = httpx.get(models_url, headers=settings.auth_headers, trust_env=False, timeout=8, follow_redirects=False)
    except httpx.RequestError as exc:
        pytest.fail(f"Could not reach GET /v1/models ({type(exc).__name__})", pytrace=False)
    assert models.is_success, f"GET /v1/models returned HTTP {models.status_code}"
    assert model in {entry["id"] for entry in models.json()["data"]}, "Speaches must already serve Parakeet"

    path = Path(__file__).with_name("fixtures") / "speech.wav"
    with wave.open(str(path), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        seconds = audio.getnframes() / audio.getframerate()
        pcm = audio.readframes(audio.getnframes())

    def measure(label: str, wav: BytesIO, duration: float) -> str:
        started = monotonic()
        with wav:
            text, outcome = asyncio.run(request_transcript(settings, wav, settings.timeout_s))
        print(f"Speaches {label}: audio={duration:.2f}s request={monotonic() - started:.3f}s outcome={outcome}")
        assert outcome == "used"
        assert text.startswith("After early nightfall"), text
        assert "the yellow lamps would light up" in text.lower(), text
        return text

    for label in ("first", "immediate repeat"):
        text = measure(label, BytesIO(path.read_bytes()), seconds)
        assert re.search(r"squalid quarter of the brothels[.!?]", text, re.IGNORECASE), text
    repeats = max(1, round(60 / seconds))
    # A back-to-back synthetic concatenation isn't natural phrasing: check all
    # repetitions for the latency probe without requiring sentence boundaries.
    text = measure("long (warm)", pcm_wav(pcm * repeats), seconds * repeats)
    assert text.lower().count("squalid quarter of the brothels") == repeats, text
