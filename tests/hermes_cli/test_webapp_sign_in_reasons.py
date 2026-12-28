"""A Webapp sign-in that cannot work says why, and one that can through an SSH tunnel does.

- The launch link ``hermes webapp`` hands out may be spent by the login that asked for it (its SSH tunnel
  carries the browser after ``su``), by the server's own user, and by nobody else; a refusal is named.
- Nous sign-in registered for a LAN address this machine no longer has is reported, never guessed at.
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


@pytest.fixture
def registered(monkeypatch, tmp_path):
    """``registered(callback)``: a home whose Nous sign-in was registered at *callback*, on a machine now
    at 192.168.1.77 and holding no other address."""
    from hermes_cli import webapp_access

    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.168.1.77")
    monkeypatch.setattr(webapp_access, "_holds_address", lambda address: address == "192.168.1.77", raising=False)

    def home(callback):
        record = tmp_path / "webapp" / "sign-in-registration.json"
        record.parent.mkdir(mode=0o700, exist_ok=True)
        record.write_text(json.dumps({"own_client": True, "portal": "https://portal.example.test",
                                      "client_id": "agent:webapp", "callback": callback}), encoding="utf-8")
        return tmp_path

    return home


def test_a_lost_lan_address_is_named_with_the_command_that_registers_the_new_one(registered, monkeypatch, caplog):
    from hermes_cli import webapp_access

    home = registered("http://192.168.1.50:9120/auth/callback")
    address, note = webapp_access.sign_in_address(home, "0.0.0.0", 9120, "")
    assert address is None and note is not None
    for part in ("http://192.168.1.50:9120", "192.168.1.77", "webapp register --lan"):
        assert part in note
    monkeypatch.setattr(webapp_access, "_WARNED_LOST_ADDRESSES", set())
    for _ in range(2):  # the start and every sign-in ask; one change of address is one warning
        webapp_access.warn_lost_lan_address(home, "0.0.0.0", "")
    assert [record.getMessage() for record in caplog.records] == [note]


@pytest.mark.parametrize(("callback", "bound", "public_url"), [
    ("http://192.168.1.77:9120/auth/callback", "0.0.0.0", ""),  # still this machine's
    ("http://hermes.lan:9120/auth/callback", "0.0.0.0", ""),  # a name follows the machine
    ("http://8.8.8.8:9120/auth/callback", "0.0.0.0", ""),  # a router may forward a public address
    ("https://hermes.example.com/auth/callback", "0.0.0.0", ""),
    ("http://192.168.1.50:9120/auth/callback", "127.0.0.1", ""),  # local only: no LAN sign-in
    ("http://192.168.1.50:9120/auth/callback", "0.0.0.0", "https://hermes.example.com"),
])
def test_an_address_that_may_still_work_draws_no_warning(registered, callback, bound, public_url):
    from hermes_cli import webapp_access

    assert webapp_access.lost_lan_note(registered(callback), bound, public_url) is None
