"""Exercise the shipped Webapp, not a replica of the Portal's markup.

Set HERMES_WEBAPP_DIST to the Hermes 1.0.0 dist-webapp directory. Only static
assets are read from it. All HTTP and WebSocket traffic stays in Playwright.
"""
from __future__ import annotations

import json
import mimetypes
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Route, WebSocketRoute

PLUGIN = Path(__file__).resolve().parents[1] / "plugin/desktop/plugin.js"
ROOT = "/test/desktop-plugins"


def _webapp_routes(dist: Path, version: str) -> Callable[[Route], None]:
    responses = {
        "/api/desktop-plugins/root": {"root": ROOT},
        "/api/desktop-plugins/read": {"text": PLUGIN.read_text(encoding="utf-8"), "truncated": False},
        "/api/health": {"ok": True, "displayVersion": version, "version": version.split("+")[0]},
        "/api/status": {"version": version.split("+")[0], "profile": "default"},
        "/api/audio/voice-config": {
            "ok": True, "stt": {"mode": "relay", "streaming": True}, "tts": {"mode": "relay"},
        },
        "/api/webapp/socket-ticket": {"ticket": "test-only"},
    }

    def serve(route: Route) -> None:
        url = urlsplit(route.request.url)
        path = url.path
        file = dist / (path.lstrip("/") or "index.html")
        if url.hostname == "localhost" and file.is_file() and file.resolve().is_relative_to(dist):
            route.fulfill(path=file, content_type=mimetypes.guess_type(file)[0] or "application/octet-stream")
        elif path == "/api/desktop-plugins/list":
            folder = parse_qs(url.query)["path"][0]
            name = "talkies-stt" if folder == ROOT else "plugin.js"
            route.fulfill(json={"entries": [{"name": name, "path": f"{folder}/{name}", "isDirectory": folder == ROOT}]})
        elif path in responses:
            route.fulfill(json=responses[path])
        else:
            route.fulfill(status=404, json={"detail": "not available in test"})

    return serve


@pytest.mark.parametrize(("version", "shell"), [
    ("1.0.0", "portal"), ("1.0.1", "portal"), ("1.0.0+1", "portal"), ("1.0.0", "classic"),
])
def test_dictation_preview(version: str, shell: str) -> None:
    dist = os.getenv("HERMES_WEBAPP_DIST")
    if not dist:
        pytest.skip("set HERMES_WEBAPP_DIST to test the built Hermes Webapp")
    from playwright.sync_api import expect, sync_playwright

    sockets: list[WebSocketRoute] = []

    def socket(ws: WebSocketRoute) -> None:
        if urlsplit(ws.url).path == "/api/audio/transcribe-stream":
            sockets.append(ws)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
        page = browser.new_page(permissions=["microphone"], service_workers="block")
        logs: list[str] = []
        page.on("console", lambda msg: logs.append(msg.text) if msg.type == "info" else None)
        page.add_init_script("window.__HERMES_AUTH_REQUIRED__ = true; window.__HERMES_UI_SURFACE__ = 'webapp'")
        page.route("**/*", _webapp_routes(Path(dist).resolve(), version))
        page.route_web_socket("**/*", socket)
        page.goto(f"http://localhost/?shell={shell}")
        # The offline gateway has no chat session; drive the composer without
        # dismissing unrelated onboarding / connection chrome.
        if shell == "classic":
            page.locator('style[data-plugin="talkies-stt"]').wait_for(state="attached")
            page.locator('[contenteditable="true"]').first.press("Control+Shift+d")
        else:
            page.get_by_role("button", name="Untitled chat", exact=True).wait_for()
            page.locator(".portal-composer-mic").evaluate("button => button.click()")
        strip = page.locator('[data-slot="portal-dictation-strip"]')
        waveform = strip.locator('[data-slot="portal-dictation-waveform"]')
        if shell == "portal":
            expect(waveform).to_be_visible()
        for _ in range(100):
            if sockets:
                break
            page.wait_for_timeout(50)
        assert len(sockets) == 1, "recorder did not open the live transcription socket"
        ws = sockets[0]
        ws.send(json.dumps({"type": "partial", "text": "first partial"}))
        if shell == "classic":
            classic = page.locator('[role="status"] span[title="first partial"]')
            expect(classic).to_be_visible()
            expect(classic).to_have_css("direction", "rtl")
            expect(strip).to_have_count(0)
            return
        if version != "1.0.0":
            expect(waveform).to_be_visible()
            assert [line for line in logs if "Portal preview patch skipped" in line] == [
                f"[talkies-stt] Portal preview patch skipped for version {version}"]
            expect(strip).not_to_contain_text("first partial")
            return
        expect(strip.get_by_text("first partial", exact=True)).to_be_visible()
        expect(waveform).to_be_hidden()
        old = " ".join(f"old{i}" for i in range(80))
        tail = "three four five six seven eight nine ten eleven twelve <b>last</b> words"
        ws.send(json.dumps({"type": "partial", "text": old + " " + tail}))
        lane = strip.locator(".talkies-portal-partial")
        expect(lane).to_have_text(old + " " + tail)
        expect(strip.locator("b")).to_have_count(0)
        # The lane is full width and clips on the LEFT: the oldest word starts
        # outside the lane, the newest word ends inside it.
        edges = lane.evaluate("""el => {
            const box = el.getBoundingClientRect(), text = el.firstChild.data
            const word = w => { const r = document.createRange(), i = text.indexOf(w)
                r.setStart(el.firstChild, i); r.setEnd(el.firstChild, i + w.length)
                return r.getBoundingClientRect() }
            return {overflow: el.scrollWidth > el.clientWidth, laneLeft: box.left, laneRight: box.right,
                    oldestLeft: word('old0 ').left, newestRight: word('words').right}
        }""")
        assert edges["overflow"], edges
        assert edges["oldestLeft"] < edges["laneLeft"], edges
        assert edges["newestRight"] <= edges["laneRight"] + 1, edges
        ws.send(json.dumps({"type": "partial", "text": ""}))
        expect(waveform).to_be_visible()
        ws.send(json.dumps({"type": "partial", "text": "before stop"}))
        expect(strip).to_contain_text("before stop")
        strip.get_by_role("button", name="Stop dictation", exact=True).dispatch_event("click")
        expect(strip.locator('[data-slot="portal-dictation-processing"]')).to_be_visible()
        expect(strip).not_to_contain_text("before stop")
        ws.send(json.dumps({"type": "final", "transcript": "Full final transcript."}))
        expect(strip).to_have_count(0)
        expect(page.locator('[contenteditable="true"]').first).to_contain_text("Full final transcript.")
