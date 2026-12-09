# Talkies STT for Hermes Agent

`talkies-stt` registers the `talkies` speech-to-text provider. It streams microphone audio from the Hermes gateway to a self-hosted Talkies v0.18.0 server and returns live transcript updates to Desktop and Webapp dictation. It also supports recorded audio and voice messages through Talkies's file endpoint.[1][5][7]

## Install

Use a Hermes build with the streaming transcription provider API (verified against `aadbd976`) and a Talkies v0.18.0 server with your chosen ASR model enabled. The plugin uses Hermes's `websockets.sync.client` and `httpx` for transport. Both are already present in the pinned Hermes runtime; no gateway dependencies need to be installed.[4][6][13]

On the host or in the container running Hermes, from this repository:

```sh
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$HERMES_HOME/plugins"
ln -s "$PWD/plugin" "$HERMES_HOME/plugins/talkies-stt"
hermes plugins enable talkies-stt
```

If the gateway can't see the symlink target, copy `plugin/` to `$HERMES_HOME/plugins/talkies-stt/` instead. The directory must contain both `plugin.yaml` and `__init__.py`. Hermes discovers the manifest, imports the directory as a package, and calls `register(ctx)`.[1][3][14]

Add or merge these settings in the active profile's `config.yaml` (`hermes config edit`):

```yaml
plugins:
  isolation: in_process
stt:
  enabled: true
  provider: talkies
  streaming: true
  talkies:
    url: wss://talkies.example.com
    model: nemotron-3.5-asr-0.6b
    token_env: TALKIES_STT_TOKEN
    tail_padding_ms: 500
    idle_timeout_s: 25
    partial_mode: auto
    partial_tail_words: 12
    final_pass:
      enabled: true  # Optional; omit this block to keep Talkies-only dictation.
      url: https://speaches.example.com
      model: istupakov/parakeet-tdt-0.6b-v2-onnx
      timeout_s: 6
      # token_env: SPEACHES_STT_TOKEN  # Omit for unauthenticated Speaches.
```

Put the Talkies bearer token in the same profile's `$HERMES_HOME/.env` as `TALKIES_STT_TOKEN=<your token>`, or supply it to the gateway process environment. Do not put the token in `config.yaml` or the URL. The provider reads `stt.talkies` through Hermes's `load_config()` and resolves `token_env` through its profile-aware `get_env_value()` at call time.[1][2]

Use `plugins.isolation: in_process` for this profile: the live adapter calls a Python session object directly; the isolated plugin host does not bridge this interface. Only enable trusted plugins in that profile. Restart the serving Hermes process if enabling the plugin or modifying its files didn't reload it.[3][4][13]

### Provider options

| Setting | Meaning |
| --- | --- |
| `url` | Required. A `ws://` or `wss://` origin, or that origin's full `/v1/audio/transcriptions/stream` URL. Use `wss://` with a trusted certificate outside a trusted loopback or private network. |
| `model` | Defaults to `nemotron-3.5-asr-0.6b`. For a CPU deployment, start with `sherpa-zipformer-en-int8-left-64`, the model verified for live dictation here. |
| `token_env` | Defaults to `TALKIES_STT_TOKEN`. The token for the authenticated Talkies server, named by environment variable. |
| `tail_padding_ms` | Defaults to `500` (range 0–10000). Zero PCM sent at normal stop, without a real-time sleep. Set `0` to disable; the tested Sherpa utterance lost the final `S` without padding. |
| `idle_timeout_s` | Defaults to `25`. The plugin cancels and closes an abandoned stream after this long without new audio frames. It does not measure how long the speaker is silent. |
| `partial_mode` | `auto` (default) maps Nemotron to `delta` and Sherpa to `snapshot`; other models default to `snapshot`. Override with `snapshot` or `delta` as appropriate for your server. |
| `partial_tail_words` | Defaults to `12` (range 0–1000). Hermes renders the live partial in a single-line pill that truncates from the front, so the newest words are hidden once the hypothesis outgrows it. The plugin returns only the last N whole words of the hypothesis, prefixed `… ` when truncated. Set `0` to return the full hypothesis (pre-tail behavior). `finalize()` always returns the full transcript regardless of this setting. |
| `language` | Optional Hermes language hint; the plugin sends `en` if Hermes does not supply one. Vocabulary prompts are not supported by the Talkies streaming wire, and Talkies ignores the optional REST prompt.[1][7] |
| `final_pass.enabled` | Defaults to `false`. When `true`, send the whole recorded take to Speaches at Stop. The dictation pill still shows Talkies partials. Voice messages and other file transcription are unchanged. |
| `final_pass.url` | Required when enabled. The Speaches `https://` origin, without a path, query, fragment, or credentials. The plugin appends `/v1/audio/transcriptions`. |
| `final_pass.model` | Defaults to `istupakov/parakeet-tdt-0.6b-v2-onnx`. The model must be available on Speaches. |
| `final_pass.token_env` | Optional environment variable name. Put the bearer token in the profile's `.env` or gateway environment. Omit this setting to send no `Authorization` header. |
| `final_pass.timeout_s` | Positive number, defaults to `6` seconds. The request starts alongside the Talkies flush and cannot extend the plugin's 18-second overall finalize budget. |

### Final pass latency

With the final pass enabled, Hermes sends the entire take as a WAV to the configured Speaches server. A non-empty response received within budget replaces the live text at Stop, even if Talkies failed. A timeout, error, empty response, or take over the 20 MiB PCM buffer limit falls back to Talkies. Empty or abandoned takes aren't sent. The gateway's `Talkies final pass` INFO line reports audio length, pass duration, stop-to-text time, and outcome without transcript text or credentials.

On the tested Speaches instance, the 6.625-second fixture took about 0.4–0.6 seconds warm; the 59.625-second repeated clip took about 1.7 seconds warm. The first 6.625-second request took 23.7 seconds, consistent with a cold load, so it would have fallen back on the default budget. On Speaches, `STT_MODEL_TTL=-1` keeps the STT model resident after its first load, at the cost of keeping its memory allocated. Speaches defaults to unloading after 300 idle seconds.[16]

### Dictation pill: newest words (Desktop and Webapp)

On Hermes **1.0.0**, the Portal composer receives the live transcript but renders only a waveform. Enable `talkies-stt` in **Capabilities → Plugins** (Rescan / Reload desktop plugins after updating the checkout). While recording, the Desktop/Webapp half now shows the full live hypothesis in place of the waveform, filling the lane and clipping the oldest words behind an ellipsis on the left so the newest words stay visible (keep `partial_tail_words: 0` so the full hypothesis arrives). An empty partial restores the waveform; Stop still shows the native spinner and inserts the full final transcript.

The SDK has a `composer.bottom` slot beside the Portal strip, but no dictation-state subscription or strip override. The patch reads **that composer's** committed `activity.partial` through React DOM’s private host-props key; it never intercepts sockets, persists speech, or rewrites a bundle. If the markup or props no longer match, the waveform remains. `PORTAL_PREVIEW_VERSIONS` in `plugin/desktop/plugin.js` is an exact allowlist: check a new renderer with the browser test below before adding its version. The renderer console reports skipped versions at INFO. `?shell=classic` remains a fallback.

**Classic:** The original style moves truncation to the start of the existing pill so the newest words stay visible. With it enabled, set `partial_tail_words: 0` if you want the full hypothesis to reach Classic and let CSS do the trimming. This English/LTR style follows Hermes's markup; a selector mismatch reverts the truncation side without affecting dictation.

## Verify a live round trip

1. Open Desktop or the Webapp connected to the configured gateway. In a browser, use HTTPS or a loopback origin so microphone permission is available.
2. Start dictation, say a full sentence, pause while still recording, and continue. The pill should update **before** you stop and keep the first sentence as the next one appears.
3. Stop mid-flow after a clearly spoken last word. Check the final text, including that word. To exercise the independent file path, send a recorded voice message or turn off `stt.streaming` and dictate again.

### Automated tests

Use a real Hermes source checkout at `aadbd976`, not stubs for its provider classes:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
export PYTHONPATH=/absolute/path/to/hermes-agent
python -m pytest -q -m 'not integration'
```

To exercise the actual Hermes 1.0.0 Webapp bundle, run the following in that venv. The test loads the plugin through the browser's normal loader and drives the real recorder with a fake mic and synthetic partial/final WebSocket frames. It does not contact a gateway or require credentials.

```sh
python -m pip install playwright==1.65.3
python -m playwright install chromium --only-shell
HERMES_WEBAPP_DIST=/absolute/path/to/hermes-agent/apps/desktop/dist-webapp \
  python -m pytest -q tests/test_portal_preview.py
```

For integration tests, run an authenticated disposable Talkies v0.18.0 CPU server with the Sherpa model and a **single** stream slot. For example, with `TALKIES_AUTH_TOKEN` already exported from your local secret store:

```sh
docker run --rm --name talkies-stt-test -p 127.0.0.1:28865:8000 \
  -e TALKIES_AUTH_TOKEN -e TALKIES_DEVICE=cpu \
  -e TALKIES_ENABLED_MODELS=sherpa-zipformer-en-int8-left-64 \
  -e TALKIES_PRELOAD=sherpa-zipformer-en-int8-left-64 \
  -e TALKIES_STREAM_MAX_CONNECTIONS=1 -v talkies-stt-test-data:/data \
  psyb0t/talkies:v0.18.0
```

In the test shell, set `TALKIES_STT_TOKEN` to that same secret without printing it. After `/healthz` reports the enabled model, run `python -m pytest -q -m integration -ra` with the venv and `PYTHONPATH` above. `TALKIES_TEST_URL` defaults to `ws://127.0.0.1:28865`. The integration suite skips when the server isn't listening; a running server with the wrong model, no auth, or missing credentials fails the tests. The tests cover paced growing partials, the padding/no-padding last-word comparison, a pause and resumed speech, idle slot release, authentication failure, and REST file upload. The fast tier covers server-down open, real Hermes plugin registration, byte and control frames over loopback, and both assembly modes.

The bundled `tests/fixtures/speech.wav` is LibriSpeech `test-clean` utterance `1089-134686-0002`, from Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur's LibriSpeech corpus (CC BY 4.0). It was converted from FLAC to mono 16 kHz PCM16 WAV; the decoded PCM was compared byte-for-byte with the official release. `TALKIES_TEST_WAV` can point at another copy of this same utterance.[11]

To check the final pass against a real Speaches server, use the same venv and `PYTHONPATH`. Set `SPEACHES_TEST_TOKEN` in the environment only if the server requires a bearer token:

```sh
SPEACHES_TEST_URL=https://speaches.example.com python -m pytest -q -s tests/test_speaches_integration.py
```

The test checks `/v1/models` before sending audio, verifies casing and punctuation on the original fixture, and prints request timings for the first request, an immediate repeat, and a roughly 60-second repeat of the fixture.

### Troubleshooting

- **No live text or file-only fallback:** Check the serving profile, `hermes plugins list`, `plugins.isolation`, and `stt.streaming`. Ensure the gateway can reach the Talkies host and the reverse proxy passes the WebSocket upgrade and bearer header on `/v1/audio/transcriptions/stream`.
- **Unauthorized:** Check that `token_env` names the correct secret for this profile and that it matches the server's `TALKIES_AUTH_TOKEN`. Don't paste tokens into logs or URLs.
- **Endings are clipped:** Keep the default `tail_padding_ms: 500` or compare a different value on your target model.
- **Sherpa outputs uppercase without punctuation:** That's the tested model's native output. Try Nemotron on a server fast enough for real-time inference if casing and punctuation matter.
- **Model not found or stream won't open:** Check which slug Talkies serves and whether the server can make the model ready before the handshake deadline. Preload it if startup is slow. Abandoned sessions self-cancel; if you still see slot exhaustion, check other clients and the server's stream limit.
- **Live works but voice messages fail:** A WebSocket-only reverse proxy route is not enough. The gateway must also reach authenticated `POST /v1/audio/transcriptions` on the same origin. Files are uploaded as-is; Talkies and its server-side FFmpeg determine codec support and upload limits. No decoder runs in the plugin.[7]

## Protocol and verification notes

- Hermes's ABC requires synchronous 16 kHz mono s16le `push_audio` and result-envelope `finalize`; the adapter polls the latest whole hypothesis, including on its 250 ms idle polls (`transcription_provider.py:19–66`, `streaming.py:429–445`). Its 20 s `finalize` budget and wrapper-only cancel (`streaming.py:135–145`, `audio.py:548–606`) are why the plugin bounds its own finalize and cleans up independently.[4][5][13]
- Talkies waits for `start`, replies `ready`, accepts aligned PCM, then sends `final` and `stats` before close 1000 on `end`. A `cancel` aborts and returns canceled stats (`server.py:516–633`). The plugin waits for both `final` and `stats` on normal completion.[7][12]
- Sherpa snapshots repeat the entire current segment. `endpoint` commits the segment even with `is_final: false`; the model resets, and `final` covers only the remainder (`sherpa.py:205–246`).[8]
- Talkies calls the native JSON feed and finalize methods (`parakeet_cpp.py:428–476, 541–591`; `parakeet_capi.cpp:587–670`).[9][15]
  Its server strips boundary whitespace from the token deltas (`server.py:497–512`), so fragments like `ear` and `ly` cannot safely be joined with spaces.[7]
  The plugin requests `word_timestamps: true` specifically in `delta` mode and uses the append-only `words[].word` entries, not the timestamps. Native finalization drains the last open word (`streaming.cpp:186–233`).[10]
  Snapshot mode uses `word_timestamps: false`.
- Talkies v0.18.0 exposes the same model registry to its multipart ASR route (`server.py:979–1107, 1221–1230`). The plugin uses that route for file fallback.[7]
- The Sherpa tests ran against the pinned Talkies source on CPU. `tests/fixtures/nemotron-partials.json` contains four actual Nemotron WebSocket partials from the same release and CPU native library. The one-core sandbox did not complete the full Nemotron take within the capture window; its endpoint and final-tail tests are source-derived. No production TLS gateway or GPU inference was tested.

## Sources

[1] https://github.com/NousResearch/hermes-agent/blob/aadbd976/website/docs/user-guide/features/tts.md
[2] https://github.com/NousResearch/hermes-agent/blob/aadbd976/hermes_cli/config.py
[3] https://github.com/NousResearch/hermes-agent/blob/aadbd976/hermes_cli/plugins_loader.py
[4] https://github.com/NousResearch/hermes-agent/blob/aadbd976/speech/transcription/streaming.py
[5] https://github.com/NousResearch/hermes-agent/blob/aadbd976/hermes_cli/web_routers/audio.py
[6] https://github.com/NousResearch/hermes-agent/blob/aadbd976/pyproject.toml
[7] https://github.com/psyb0t/docker-talkies/blob/v0.18.0/src/talkies/server.py
[8] https://github.com/psyb0t/docker-talkies/blob/v0.18.0/src/talkies/models/sherpa.py
[9] https://github.com/mudler/parakeet.cpp/blob/e270af73b94c9a5c37ec516230219ed4580e1db6/src/parakeet_capi.cpp
[10] https://github.com/mudler/parakeet.cpp/blob/e270af73b94c9a5c37ec516230219ed4580e1db6/src/streaming.cpp
[11] https://www.openslr.org/12
[12] https://psyb0t.github.io/docker-talkies/streaming
[13] https://github.com/NousResearch/hermes-agent/blob/aadbd976/agent/transcription_provider.py
[14] https://github.com/NousResearch/hermes-agent/blob/aadbd976/hermes_cli/plugins_discovery.py
[15] https://github.com/psyb0t/docker-talkies/blob/v0.18.0/src/talkies/models/parakeet_cpp.py
[16] https://speaches.ai/configuration/#speaches.config.Config.stt_model_ttl
