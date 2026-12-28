"""A Webapp sign-in that cannot work says why, and one that can through an SSH tunnel does.

- The launch link ``hermes webapp`` hands out may be spent by the login that asked for it (its SSH tunnel
  carries the browser after ``su``), by the server's own user, and by nobody else; a refusal is named.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

ORIGIN = "http://127.0.0.1:9120"


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """A gateway serving the loopback Webapp: ``launch(params)`` asks its control socket for a link as
    ``hermes webapp`` does, ``spend(link, uid)`` opens it over a connection *uid* owns."""
    from gateway.control_socket import GatewayControlServer
    from gateway.webapp_listener import register_control_verbs
    from hermes_cli import web_server as server
    from hermes_cli.web_routers import webapp

    for key, value in (("ui_surface", "webapp"), ("auth_required", False), ("bound_host", "127.0.0.1"),
                       ("webapp_window_tickets", {})):
        monkeypatch.setattr(server.app.state, key, value, raising=False)
    monkeypatch.setattr(server, "_SESSION_TOKEN", "a" * 43)
    monkeypatch.setattr("hermes_constants.is_wsl", lambda: False)
    runner = SimpleNamespace(session_control_server=GatewayControlServer(tmp_path),
                             webapp_status={"state": "serving", "url": ORIGIN, "reason": None},
                             session_api=SimpleNamespace(app=SimpleNamespace(web=server)))
    register_control_verbs(runner, tmp_path)
    client = TestClient(server.app, base_url=ORIGIN)

    def launch(**params):
        raw = json.dumps({"protocol": 1, "verb": "webapp-launch", "id": 1, "params": params}).encode()
        return json.loads(runner.session_control_server.handle_request_line(raw, "same-user"))["result"]["url"]

    def spend(link, uid):
        monkeypatch.setattr(webapp, "loopback_peer_uid", lambda _client, _server: uid)
        ticket = parse_qs(urlsplit(link).fragment)["ticket"][0]
        return client.post("/webapp/window-session", headers={"Origin": ORIGIN, "X-Hermes-Window-Ticket": ticket})

    return SimpleNamespace(launch=launch, spend=spend, client=client)


@pytest.mark.platforms("linux")
def test_the_login_that_asked_for_the_link_may_spend_it_and_no_other_user(gateway):
    """SSH in as one user with ``-L 9120``, ``su`` to the user that runs Hermes, run ``hermes webapp``:
    the tunnel's connection belongs to the SSH login. A third user holding the link is refused, told so
    apart from "expired", and does not burn it. An older ``hermes webapp`` names no login."""
    me = os.getuid()  # windows-footgun: ok — platforms("linux") test
    login, stranger = me + 1, me + 2
    link = gateway.launch(login_uid=login)
    for uid in (stranger, None):
        refused = gateway.spend(link, uid)
        assert (refused.status_code, refused.json().get("reason")) == (403, "other_user")
        assert "a" * 43 not in refused.text
    assert gateway.spend(link, login).json() == {"token": "a" * 43}
    assert "reason" not in gateway.spend(link, login).json()  # used: that is what the page says
    assert gateway.spend(gateway.launch(login_uid=login), me).status_code == 200
    for unnamed in ({}, {"login_uid": "1001"}, {"login_uid": True}, {"login_uid": -1}):
        assert gateway.spend(gateway.launch(**unnamed), login).status_code == 403


# Runs the launch page's own script against one answer of /webapp/window-session (null: no connection).
_RUN_LAUNCH_SCRIPT = r"""
const [html, answer] = [process.argv[1], JSON.parse(process.argv[2])];
const script = html.match(/<script nonce="[^"]+">([\s\S]*?)<\/script>/)[1];
let status = '';
require('node:vm').runInNewContext(script, {
  URL, URLSearchParams, history: { replaceState() {} }, sessionStorage: { setItem() {} },
  location: { origin: 'http://127.0.0.1:9120', pathname: '/webapp/launch', hash: '#ticket=' + 'x'.repeat(43) },
  fetch: async () => { if (!answer) throw new TypeError('Failed to fetch'); return { ok: false, json: async () => answer }; },
  document: { getElementById() { return { set textContent(value) { status = value; } }; } },
});
setTimeout(() => console.log(status), 50);
"""


@pytest.mark.parametrize(("answer", "says"), [
    ({"reason": "other_user"}, "does not belong to the user that runs Hermes"),
    ({"detail": "expired"}, "already used or has expired"),
    (None, "could not reach Hermes"),
])
def test_the_launch_page_names_the_reason_a_link_did_not_open(gateway, answer, says):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    page = gateway.client.get("/webapp/launch").text
    ran = subprocess.run([node, "-e", _RUN_LAUNCH_SCRIPT, page, json.dumps(answer)], capture_output=True,
                         encoding="utf-8", timeout=30, check=True)
    assert says in ran.stdout and "hermes webapp" in ran.stdout
