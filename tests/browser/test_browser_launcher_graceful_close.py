"""A browser this process spawned is asked to quit over CDP ``Browser.close`` before any signal.

macOS Google Chrome copies its app bundle to ``$TMPDIR/../X/com.google.Chrome.code_sign_clone/`` at every
launch and removes that copy only on a normal exit: a SIGTERM teardown leaves one behind per launch.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest
from websockets.sync.client import connect
from websockets.sync.server import serve

from agent.proxy_bypass import loopback_connect_kwargs
from browser import launcher


class _Proc:
    """Popen stand-in: ``exits`` says whether ``wait`` sees the browser quit within the grace period."""

    def __init__(self, exits: bool, running: bool = True):
        self.exits, self.running, self.waits = exits, running, []

    def poll(self):
        return None if self.running else 0

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if not self.exits:
            raise subprocess.TimeoutExpired("chromium", timeout)
        self.running = False
        return 0


def _browser(cdp_url: str) -> launcher.LaunchedBrowser:
    return launcher.LaunchedBrowser(key="k", pid=4242, start_time=1, cdp_url=cdp_url, http_url="",
                                    user_data_dir="/nonexistent", owned=True, ephemeral=True, home_key="h")


@pytest.fixture
def cdp_server():
    """A loopback CDP endpoint that records each command and drops the socket on ``Browser.close``."""
    received: list[dict] = []

    def handler(ws):
        for raw in ws:
            msg = json.loads(raw)
            received.append(msg)
            if msg.get("method") == "Browser.close":
                return  # Chromium tears the socket down while it quits

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        yield f"ws://127.0.0.1:{port}/devtools/browser/fake", received
        server.shutdown()
        thread.join(timeout=5)


def test_a_browser_that_quits_on_browser_close_is_never_signalled(cdp_server):
    url, received = cdp_server
    proc = _Proc(exits=True)
    assert launcher._closed_gracefully(_browser(url), proc) is True
    assert [m["method"] for m in received] == ["Browser.close"]
    assert proc.waits == [launcher._CLOSE_GRACE_S]


def test_a_browser_that_ignores_browser_close_falls_back_to_the_signals(cdp_server):
    url, received = cdp_server
    assert launcher._closed_gracefully(_browser(url), _Proc(exits=False)) is False
    assert [m["method"] for m in received] == ["Browser.close"]


def test_a_browser_this_process_did_not_spawn_is_not_sent_browser_close(cdp_server):
    """No ``proc``: an attached or inherited browser keeps the plain signal teardown."""
    url, received = cdp_server
    assert launcher._closed_gracefully(_browser(url), None) is False
    assert received == []


def test_an_already_exited_browser_is_not_sent_browser_close(cdp_server):
    url, received = cdp_server
    assert launcher._closed_gracefully(_browser(url), _Proc(exits=True, running=False)) is False
    assert received == []


def test_an_unreachable_endpoint_is_not_a_graceful_close():
    """Nothing listens on the port: the request fails and the caller signals the browser."""
    with serve(lambda ws: None, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
    proc = _Proc(exits=True)
    assert launcher._closed_gracefully(_browser(f"ws://127.0.0.1:{port}/devtools/browser/x"), proc) is False
    assert proc.waits == []


def test_a_non_websocket_endpoint_is_never_dialled():
    assert launcher._request_close("http://127.0.0.1:9/json/version") is False


def test_stop_browser_skips_the_signals_after_a_graceful_close(monkeypatch):
    browser, proc, signalled = _browser("ws://127.0.0.1:9/devtools/browser/x"), _Proc(exits=True), []
    monkeypatch.setattr(launcher, "_request_close", lambda url: True)
    monkeypatch.setattr(launcher, "_terminate", lambda pid, start_time, p: signalled.append(pid))
    monkeypatch.setitem(launcher._browsers, "k", browser)
    monkeypatch.setitem(launcher._procs, "k", proc)
    launcher.stop_browser("k")
    assert signalled == []
    assert launcher.get_browser("k") is None


def test_stop_browser_signals_a_browser_that_ignored_browser_close(monkeypatch):
    browser, proc, signalled = _browser("ws://127.0.0.1:9/devtools/browser/x"), _Proc(exits=False), []
    monkeypatch.setattr(launcher, "_request_close", lambda url: True)
    monkeypatch.setattr(launcher, "_terminate", lambda pid, start_time, p: signalled.append(pid))
    monkeypatch.setitem(launcher._browsers, "k", browser)
    monkeypatch.setitem(launcher._procs, "k", proc)
    launcher.stop_browser("k")
    assert signalled == [4242]


def _installed_browser() -> str | None:
    """A Chrome or Edge installed on this Windows host; None when there is neither."""
    roots = [os.environ.get(name) for name in ("ProgramFiles", "ProgramFiles(x86)")]
    for root in filter(None, roots):
        for relative in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            if (exe := Path(root, relative)).is_file():
                return str(exe)
    return None


def _cdp(browser: launcher.LaunchedBrowser, method: str, **params) -> dict:
    with connect(browser.cdp_url, open_timeout=10, **loopback_connect_kwargs(browser.cdp_url)) as ws:
        ws.send(json.dumps({"id": 1, "method": method, "params": params}))
        while (reply := json.loads(ws.recv(timeout=10))).get("id") != 1:
            pass
    assert "error" not in reply, reply
    return reply["result"]


@pytest.mark.platforms("windows")
def test_a_cookie_set_just_before_the_stop_survives_a_relaunch(tmp_path):
    """A real browser on a persistent profile (``browser.user_data_dir``). The Windows signal teardown is
    ``taskkill /F``, which drops cookies Chromium has not written out yet; a browser that quits on
    ``Browser.close`` writes them first."""
    executable = _installed_browser()
    if executable is None:
        pytest.skip("neither Chrome nor Edge is installed")

    def launch() -> launcher.LaunchedBrowser:
        browser, err = launcher.launch_chromium(
            "cookie", executable=executable, user_data_dir=str(tmp_path / "profile"), ephemeral=False,
            headed=False, env=dict(os.environ), timeout=60)
        assert err is None
        return browser

    try:
        _cdp(launch(), "Storage.setCookies", cookies=[{
            "name": "mark", "value": "1", "domain": "example.test", "path": "/", "expires": time.time() + 3600}])
        launcher.stop_browser("cookie")
        cookies = _cdp(launch(), "Storage.getCookies")["cookies"]
    finally:
        launcher.stop_browser("cookie")
    assert [c["value"] for c in cookies if c["name"] == "mark"] == ["1"]
