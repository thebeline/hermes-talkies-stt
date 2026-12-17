# Talkies STT for Hermes Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Talkies STT for Hermes Agent](docs/banner.png)

`talkies-stt` adds the `talkies` speech-to-text provider to [Hermes Agent](https://hermesagent.com/). Hermes streams microphone audio to your Talkies server and shows the transcript as you speak, including unfinished words when Talkies sends them. An optional OpenAI-compatible endpoint can refine the live preview and the finished dictation, and handle audio files, including voice messages.

## Requirements

- Hermes Agent **1.0.2 or newer**.
- A reachable, authenticated [Talkies v0.18.0](https://github.com/psyb0t/docker-talkies/tree/v0.18.0) server with your chosen speech recognition model enabled.
- Optional: an OpenAI-compatible `/v1/audio/transcriptions` endpoint with your chosen model available, for final dictation and file transcription. [Speaches](https://speaches.ai/) is one self-hosted option; a Talkies server or OpenAI's API also fits. Endpoints served under a different path prefix are not supported.

## Install

The plugin lives in the `plugin/` subdirectory. To install it from Git, pass the repository URL ending in `#plugin` to `hermes plugins install` and follow the prompts. For a local checkout, run these commands from its root on the host running Hermes:

```sh
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$HERMES_HOME/plugins"
ln -s "$PWD/plugin" "$HERMES_HOME/plugins/talkies-stt"
hermes plugins enable talkies-stt
```

Use the serving profile's `HERMES_HOME` if it is not the default. If Hermes runs in a container that cannot see the symlink target, copy `plugin/` to that profile's `plugins/talkies-stt/` directory instead.

## Configure

Merge the following into the serving profile's configuration (`hermes config edit`), replacing the example server addresses with yours:

```yaml
plugins:
  isolation: in_process  # Required only for live streaming.
stt:
  enabled: true
  provider: talkies
  streaming: true
  talkies:
    url: wss://talkies.example.com
    model: nemotron-3.5-asr-0.6b
    token_env: TALKIES_STT_TOKEN
    partial_tail_words: 0
    final_pass:  # Optional; omit this block for Talkies-only dictation.
      enabled: true
      url: https://speaches.example.com
      model: istupakov/parakeet-tdt-0.6b-v2-onnx
      timeout_s: 6
      # token_env: SPEACHES_STT_TOKEN  # Omit if the endpoint does not require auth.
```

**Live streaming requires `plugins.isolation: in_process`.** The isolated plugin host cannot proxy the live stream session object. This setting affects the profile's plugins, so enable only plugins you trust. File transcription does not require `in_process`; for file-only use, omit the isolation override and set `stt.streaming: false`. You can keep `final_pass` enabled for files.

Set `TALKIES_STT_TOKEN` in the serving profile's `.env`, or in the Hermes process environment for a single-profile deployment. If the final-pass endpoint requires authentication, configure its `token_env` and set that variable the same way. If the running Hermes process did not reload the plugin after enabling it, restart that process before testing.

### Provider options

Settings below are relative to `stt.talkies` unless noted otherwise.

| Setting | Meaning |
| --- | --- |
| `url` | Required. A `ws://` or `wss://` origin, or its full `/v1/audio/transcriptions/stream` URL. Use `wss://` with a trusted certificate outside a trusted network. |
| `model` | Defaults to `nemotron-3.5-asr-0.6b`. For CPU inference, try `sherpa-zipformer-en-int8-left-64`. |
| `token_env` | Defaults to `TALKIES_STT_TOKEN`. The environment variable name, not the token. |
| `tail_padding_ms` | Defaults to `500` (0–10000). Sends zero PCM at normal stop without sleeping; `0` disables padding. Keep the default if the ends of words are clipped. |
| `idle_timeout_s` | Defaults to `25`. Closes an abandoned stream after this many seconds without new audio frames. It does not measure silence in received audio. |
| `partial_mode` | `auto` (default) uses `delta` for Nemotron and `snapshot` for Sherpa and other models. Override if your model emits a different partial format. |
| `partial_tail_words` | Defaults to `0` (0–1000), sending the full live hypothesis to Hermes's native dictation renderer. A positive value shows only the last N words, prefixed `… ` when truncated. The final transcript is not clipped. |
| `stt.language` | Hermes language hint; the plugin sends `en` if Hermes does not supply a hint. Vocabulary prompts are not supported. |
| `final_pass.enabled` | Defaults to `false`. Refines completed segments in the live preview and the final dictation text, and is tried first for file transcription. Live text after the last completed segment still comes from Talkies. |
| `final_pass.url` | Required when enabled. An `https://` origin with no path, query, fragment, or credentials; the plugin posts to `/v1/audio/transcriptions` on it. |
| `final_pass.model` | Defaults to `istupakov/parakeet-tdt-0.6b-v2-onnx`. This is a Speaches model id; set the id your endpoint serves. |
| `final_pass.token_env` | Optional environment variable name for the endpoint's bearer token. Omit to send no auth header. |
| `final_pass.timeout_s` | Positive finite number, defaults to `6`. Timeout per live dictation segment. At Stop, the tail and any outstanding requests share the plugin's 18-second finalize budget, so values above 18 cannot extend the wait. File uploads use a separate 60-second deadline. |
| `final_pass.segment_min_s` | Positive finite number, defaults to `15`. Minimum elapsed audio (including silence) in the current segment before a sentence boundary can trigger a cut. Not a disable switch. |
| `final_pass.segment_max_s` | Positive finite number, defaults to `30` and must be at least `segment_min_s`. Once reached, the plugin can cut at a pause without sentence punctuation. |
| `final_pass.min_silence_ms` | Positive finite number, defaults to `500`. Minimum time the audio must stay quiet before the plugin can cut. |

### Optional final pass

While you record, a live hypothesis ending in `.`, `?`, or `!` can trigger a cut only if it arrives during the quiet run and the segment and pause meet their minimum durations. At the maximum segment duration, the plugin cuts without requiring punctuation: it uses the longest qualifying pause that already ended after the minimum, or the next qualifying pause if there isn't one. Cuts land at the midpoint of the pause, never during speech. The plugin sends parts to the final-pass endpoint in order, one at a time, with the remainder sent at Stop. Silent parts are skipped, including a silent tail.

When joining non-empty results, the plugin keeps existing terminal punctuation and otherwise restores the live mark at a sentence cut or adds a period at a forced cut before an uppercase word other than `I`, `I'm`, `I'll`, `I'd`, or `I've`.

As each segment finishes, the preview shows the joined final-pass text followed by Talkies' live text after the cut. The plugin uses word timestamps when available and otherwise splits at the live word count recorded at the cut. Skipped segments add no text. If a segment fails, the preview goes back to Talkies-only text. `partial_tail_words` applies after the preview is assembled.

The plugin can use the joined result even if Talkies didn't finalize. An empty reply from a part with less than one second of voiced audio is skipped; if no text remains, a part with at least one second of voice returns no text, any request fails or times out, or the take exceeds 20 MiB of PCM, the plugin falls back to Talkies. If a take is abandoned, the plugin drops queued segments and the remainder; a request already in flight may finish.

The request is a standard multipart upload (`model`, `file`, `response_format=json`) and the plugin reads `text` from the JSON reply, so any server that implements the OpenAI transcription API works.

When Hermes transcribes a file, including a voice message or a locally recorded take after a dropped stream, the plugin first uploads the original file as-is, with its filename, to the enabled final-pass endpoint. This request has a 60-second deadline, independent of `final_pass.timeout_s`, so longer recordings aren't cut off by the live segment budget. If the endpoint fails, times out, or returns no usable text, the plugin retries the original file against Talkies batch with its usual timeout and error messages. With the final pass disabled, only Talkies receives the file.

**Measurements from one Speaches deployment, not expected performance:** a 6.625-second clip took 0.4–0.6 seconds warm and 23.7 seconds on the first request; a 59.625-second clip took about 1.7 seconds warm. The first request would have exceeded the default timeout. If cold loads cause repeated fallbacks, [Speaches can keep the STT model loaded](https://speaches.ai/configuration/#speaches.config.Config.stt_model_ttl) with `STT_MODEL_TTL=-1`, at the cost of keeping its memory allocated.

## Disclosure

- **Talkies:** The plugin sends microphone frames by WebSocket to `/v1/audio/transcriptions/stream`. When the final pass is disabled or fails for a file, the plugin uploads the file as multipart audio to `/v1/audio/transcriptions` on the Talkies server.
- **Final-pass endpoint (optional):** The plugin sends WAV segments to `/v1/audio/transcriptions` on the configured server during recording and sends the remainder at Stop. It keeps the live audio in memory and does not save WAVs to disk. For file transcription, it uploads the whole original file to that endpoint before trying Talkies. Each server determines file codec and size support.
- **Credentials:** Set `token_env` to a variable name. Hermes resolves the token from its secret scope; the plugin sends it only as a bearer header to the server it's for. Never put token values in the configuration or a URL.
- **Telemetry:** The plugin sends no telemetry. It logs timing and outcomes locally without transcript text or credentials. It runs no shell commands; workers are scoped to individual dictations or file requests.

## Verify or troubleshoot

1. Connect a Hermes client that supports live dictation. In a browser, use HTTPS or a loopback origin for microphone access.
2. Dictate a sentence, pause while still recording, and continue speaking. Confirm that the native transcript updates before you stop and keeps the newest words visible.
3. Stop and check the final text. To check file transcription independently, send a voice message or turn off `stt.streaming` and dictate again.

- **No live text:** Check `hermes plugins list`, the serving profile, `plugins.isolation`, and `stt.streaming`. A reverse proxy must forward both the WebSocket upgrade and bearer header on `/v1/audio/transcriptions/stream`.
- **Live works but files fail:** Check the file transcription log line for the final-pass outcome and which endpoint served the request, if any. Talkies batch must accept authenticated `POST /v1/audio/transcriptions` for fallback to work. Check the proxy route, available model, and server upload limits.
- **Unauthorized:** Confirm the configured variable name and that the Talkies token matches the server's `TALKIES_AUTH_TOKEN`. Don't paste token values into logs.
- **The stream will not open:** Check the model slug, preload a slow-starting model, or check for exhausted stream slots. Sherpa may produce uppercase text without punctuation; try Nemotron if casing and punctuation matter.

## Development

Use a Hermes Agent 1.0.2+ source checkout so the unit tests exercise the real provider API and loader:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
export PYTHONPATH=/absolute/path/to/hermes-agent
python -m pytest -q -m 'not integration'
hermes plugins validate ./plugin
```

The unit tests use loopback sockets and do not require a running Talkies or Speaches server. For the Talkies integration suite, use a disposable authenticated Talkies v0.18.0 CPU server with Sherpa preloaded and **one** stream slot. For example, with `TALKIES_AUTH_TOKEN` already available in your environment:

```sh
docker run --rm --name talkies-stt-test -p 127.0.0.1:28865:8000 \
  -e TALKIES_AUTH_TOKEN -e TALKIES_DEVICE=cpu \
  -e TALKIES_ENABLED_MODELS=sherpa-zipformer-en-int8-left-64 \
  -e TALKIES_PRELOAD=sherpa-zipformer-en-int8-left-64 \
  -e TALKIES_STREAM_MAX_CONNECTIONS=1 -v talkies-stt-test-data:/data \
  psyb0t/talkies:v0.18.0
```

Set `TALKIES_STT_TOKEN` to the same secret without printing it. Once `/healthz` reports the model, run `python -m pytest -q -m integration -ra tests/test_integration.py`. `TALKIES_TEST_URL` defaults to `ws://127.0.0.1:28865`.

For the Speaches integration test, set `SPEACHES_TEST_URL=https://speaches.example.com` and, if required, `SPEACHES_TEST_TOKEN`. Run `python -m pytest -q -s tests/test_speaches_integration.py` to check transcription and report request timings.

The streaming implementation follows the [Talkies WebSocket protocol](https://psyb0t.github.io/docker-talkies/streaming). Snapshot-mode endpoints commit the current segment; delta mode requests word metadata so it can join Nemotron's partial token fragments without inserting spurious spaces. The Nemotron fixture contains four captured Talkies v0.18.0 partials; the endpoint and final-tail cases are based on the server source, not a complete Nemotron integration run.

## License and attribution

The plugin code is [MIT licensed](LICENSE). `tests/fixtures/speech.wav` is `test-clean` utterance `1089-134686-0002` from the [LibriSpeech corpus](https://www.openslr.org/12) by Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original FLAC was converted to mono 16 kHz PCM16 WAV. `TALKIES_TEST_WAV` can point to another copy of the same utterance.
