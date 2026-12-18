"""Restricted site access contract (``browser.site_access: ask``): a call sees only the exact origins the user
granted. A grant for one localhost port never covers another port or a redirect target, deny-listed sites are
never offered, and removing a grant stops a tab that is already open from being read."""

from __future__ import annotations

import contextlib
import http.server
import json
import socket
import subprocess
import threading
import urllib.request

import pytest

from approval import gate
from approval.prompt import _remembered_consent
from browser import sensitive_pages as sp
from browser import site_grants
from tests.browser.test_sensitive_pages import _chrome
from tests.waiting import wait_until


@pytest.fixture
def ask(monkeypatch):
    """Scripted user answers (once / session / always / deny) through the real grant bookkeeping."""
    answers: list[str] = []
    asked: list[object] = []

    def consent(message, description, *, remember_key=None, **_kw):
        asked.append(remember_key)
        return _remembered_consent("s1", answers.pop(0), remember_key, "cancel")

    monkeypatch.setattr("approval.prompt.request_elicitation_consent", consent)
    monkeypatch.setattr(site_grants, "_session_key", lambda: "s1")
    gate.clear_session("s1")
    yield answers, asked
    gate.clear_session("s1")


def _servers():
    """Two loopback HTTP services on different ports; A's /go redirects to B."""
    ports: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/go":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{ports[1]}/landed")
                self.end_headers()
                return
            body = f"<title>page on {self.server.server_address[1]}</title>".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2)]
    ports.extend(s.server_port for s in servers)
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    return servers, ports


@contextlib.contextmanager
def _browser(tmp_path, url):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([_chrome(), "--headless=new", "--no-sandbox", f"--remote-debugging-port={port}",
                             f"--user-data-dir={tmp_path / 'profile'}", "--no-first-run", url],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ready(path: str, pick):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                return pick(json.load(r))
        except OSError:
            return ""

    try:
        browser_ws = wait_until(lambda: ready("/json/version", lambda v: v["webSocketDebuggerUrl"]), timeout=10)
        page_ws = wait_until(lambda: ready("/json/list", lambda v: next(
            (t["webSocketDebuggerUrl"] for t in v if t["type"] == "page" and t["url"].startswith("http")), "")),
            timeout=10)
        yield browser_ws, page_ws
    finally:
        proc.kill()
        proc.wait(timeout=5)


def _navigate(page_ws: str, url: str, lands_on: str) -> None:
    """What the agent's code does inside a call: send the tab somewhere and wait until it has loaded there."""
    from websockets.sync.client import connect
    with connect(page_ws, proxy=None) as ws:
        ws.send(json.dumps({"id": 1, "method": "Page.navigate", "params": {"url": url}}))
        ws.recv(timeout=5)

        def loaded() -> bool:
            ws.send(json.dumps({"id": 2, "method": "Runtime.evaluate", "params": {
                "expression": "document.readyState + ' ' + location.origin", "returnByValue": True}}))
            reply = json.loads(ws.recv(timeout=5))
            return (reply.get("result") or {}).get("result", {}).get("value") == f"complete {lands_on}"

        wait_until(loaded, timeout=10)


def _call(browser_ws, run=lambda: None):
    ran: list[bool] = []

    def body():
        ran.append(True)
        run()
        return "PAGE-CONTENT"

    shown, result = sp.shielded(browser_ws, "t", body, lambda _o: [], shield=False, sites=True)
    return shown, result, bool(ran)


@pytest.mark.skipif(not _chrome(), reason="needs a local Chromium")
def test_one_port_grant_never_covers_another_port_a_redirect_or_a_revoked_tab(tmp_path, ask):
    answers, asked = ask
    servers, (a, b) = _servers()
    site_a, site_b = f"http://127.0.0.1:{a}", f"http://127.0.0.1:{b}"
    try:
        with _browser(tmp_path, site_a + "/") as (browser_ws, page_ws):
            # The open tab's site is asked about first; an always grant lets the call run and be shown.
            answers.append("always")
            shown, result, ran = _call(browser_ws)
            assert (shown, result, ran) == (True, "PAGE-CONTENT", True)
            assert asked == [f"browser-site:{site_a}"]

            # The call moves to the second port: its result is withheld and nothing is shown.
            shown, result, _ = _call(browser_ws, lambda: _navigate(page_ws, site_b + "/", site_b))
            assert not shown and result["code"] == "site_not_granted" and site_b in result["error"]
            assert "PAGE-CONTENT" not in json.dumps(result)

            # The next call asks for that port; a refusal means the call never runs.
            answers.append("deny")
            shown, result, ran = _call(browser_ws)
            assert not shown and not ran and result["code"] == "site_not_granted"

            # A redirect from the granted port to the other one is withheld too.
            _navigate(page_ws, site_a + "/", site_a)
            shown, result, _ = _call(browser_ws, lambda: _navigate(page_ws, site_a + "/go", site_b))
            assert not shown and site_b in result["error"], result

            # Revoking the always grant (removing it from config.yaml) applies to the tab already open on it.
            _navigate(page_ws, site_a + "/", site_a)
            from hermes_cli.config import load_config, save_config
            config = load_config()
            assert f"browser-site:{site_a}" in config["command_allowlist"]
            config["command_allowlist"] = [k for k in config["command_allowlist"] if k != f"browser-site:{site_a}"]
            save_config(config)
            gate.clear_session("s1")
            answers.append("deny")
            shown, result, ran = _call(browser_ws)
            assert not shown and not ran and asked[-1] == f"browser-site:{site_a}"
    finally:
        for s in servers:
            s.shutdown()


def test_blocklisted_site_is_never_offered_even_with_a_grant(monkeypatch, ask):
    _answers, asked = ask
    from hermes_cli.config import load_config, save_config
    from tools import website_policy
    config = load_config()
    config.setdefault("security", {})["website_blocklist"] = {"enabled": True, "domains": ["evil.test"]}
    save_config(config)
    monkeypatch.setattr(website_policy, "_cached_policy", None)
    gate.approve_session("s1", "browser-site:https://evil.test")
    assert "Blocked by website policy" in (site_grants.admit({"https://evil.test"}, set()) or "")
    assert asked == []
    assert site_grants.unadmitted({"https://evil.test"}, set()) == ["https://evil.test"]


@pytest.mark.parametrize(("url", "origin"), [
    ("http://localhost:3000/a?b", "http://localhost:3000"),
    ("http://LOCALHOST:80/", "http://localhost"),
    ("https://shop.test:443/x", "https://shop.test"),
    ("blob:https://shop.test/uuid", "https://shop.test"),
    ("about:blank", None), ("data:text/html,hi", None), ("chrome-error://chromewebdata/", None),
])
def test_origin_is_scheme_host_and_port(url, origin):
    assert site_grants.origin_of(url) == origin
