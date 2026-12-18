"""Continue a chat on another device: a short-lived link to one chat on the Webapp.

Native Desktop asks the gateway serving the Webapp for a link to one chat (``webapp-handoff`` on its
private control socket, ``POST /api/webapp-access/handoff`` for the pane). The link names the chat
and nothing else: opening it goes through the Webapp's normal sign-in, so a browser that is not
signed in in as the owner lands on the sign-in page, a refused sign-in opens nothing, and only a
signed-in browser is sent on to the chat. It stops working after its lifetime. A Webapp other
devices cannot reach (a loopback bind, no sign-in gate) gets no link, only the reason.
"""
import json
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from tests.hermes_cli import test_webapp_gated_sign_out as gated_sign_out
from tests.hermes_cli.test_webapp_gated_sign_out import PASSWORD, USER, WEBAPP
from tests.hermes_cli.test_webapp_socket_tickets import _TOKEN, serve_webapp

#: The gated Webapp fixture (a password and an OAuth provider behind the sign-in gate), shared.
gated = gated_sign_out.gated

SESSION = "20261214_101500_ab12cd"


def _ask(tmp_path, web, url=WEBAPP):
    """A gateway serving *web* at *url*, asked over its control socket: ``ask(verb, params)``."""
    from gateway.control_socket import GatewayControlServer
    from gateway.webapp_listener import register_control_verbs

    home = tmp_path / ".hermes"
    runner = SimpleNamespace(
        session_control_server=GatewayControlServer(home),
        webapp_status={"state": "serving", "url": url, "reason": None},
        session_api=SimpleNamespace(app=SimpleNamespace(web=web)))
    register_control_verbs(runner, home)

    def ask(verb, params=None):
        raw = json.dumps({"protocol": 1, "verb": verb, "id": 1, "params": params or {}}).encode()
        return json.loads(runner.session_control_server.handle_request_line(raw, "same-user"))
    return ask


def _verb(tmp_path, web, params, url=WEBAPP):
    """Ask the gateway serving *web* for ``webapp-handoff`` over its control socket."""
    return _ask(tmp_path, web, url)("webapp-handoff", params)


def test_a_handoff_link_opens_the_chat_only_after_sign_in_and_only_until_it_expires(
        gated, tmp_path, monkeypatch):
    from hermes_cli.web_routers import webapp as webapp_routes

    answer = _verb(tmp_path, gated.server, {"session_id": SESSION, "profile": "work"})
    assert answer["ok"], answer
    link = answer["result"]
    assert link["available"] is True
    assert link["expires_in_seconds"] == webapp_routes.HANDOFF_TTL_SECONDS
    path = link["url"].removeprefix(WEBAPP)
    assert path.startswith("/webapp/continue/") and link["url"] != path
    # The link is a locator, not a credential: no session token, and not the chat id itself.
    assert _TOKEN not in link["url"] and SESSION not in link["url"]

    browser = gated.browser()
    signed_out = browser.get(path, follow_redirects=False)
    assert signed_out.status_code == 302
    assert signed_out.headers["location"] == f"/login?next={quote(path, safe='')}"

    # Another account is refused at sign-in, and the link still opens nothing.
    refused = browser.post("/auth/password-login",
                           json={"provider": "basic", "username": "someone-else", "password": PASSWORD})
    assert refused.status_code == 401
    assert browser.get(path, follow_redirects=False).status_code == 302

    assert browser.post("/auth/password-login",
                        json={"provider": "basic", "username": USER, "password": PASSWORD}).status_code == 200
    opened = browser.get(path, follow_redirects=False)
    assert opened.status_code == 303
    assert opened.headers["location"] == f"/#/{SESSION}?profile=work"

    later = webapp_routes.time.monotonic() + webapp_routes.HANDOFF_TTL_SECONDS + 1
    monkeypatch.setattr(webapp_routes.time, "monotonic", lambda: later)
    expired = browser.get(path, follow_redirects=False)
    assert expired.status_code == 410
    assert "location" not in expired.headers
    assert SESSION not in expired.text


@pytest.mark.parametrize(("webapp", "reason"), [
    ({"enabled": False}, "off"),
    ({"enabled": True}, "unavailable"),
])
def test_with_no_gateway_answering_desktop_is_told_why(monkeypatch, webapp, reason):
    """The pane's request when no gateway answers: the saved config only tells "off" from "not
    serving right now"."""
    from hermes_cli.config import load_config, save_config
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    client = native_desktop_client(monkeypatch)
    save_config({**load_config(), "webapp": webapp})

    answer = client.post("/api/webapp-access/handoff", json={"session_id": SESSION})
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"available": False, "reason": reason}


def test_the_running_webapp_decides_even_when_the_saved_config_says_off(gated, tmp_path, monkeypatch):
    """``gateway run --listen`` serves the Webapp with ``webapp.enabled: false`` saved: the running
    listener, not the config, decides whether there is a link."""
    from hermes_cli import webapp_access, webapp_launcher
    from hermes_cli.config import load_config, save_config

    save_config({**load_config(), "webapp": {"enabled": False, "host": "127.0.0.1"}})
    ask = _ask(tmp_path, gated.server)
    monkeypatch.setattr(webapp_launcher, "_control", lambda _home, verb, params=None: ask(verb, params))

    answer = webapp_access.session_handoff(SESSION, None)
    assert answer["available"] is True, answer
    assert answer["url"].startswith(f"{WEBAPP}/webapp/continue/")


def test_a_password_webapp_on_every_interface_links_to_this_machines_lan_address(gated, tmp_path, monkeypatch):
    """Bound to 0.0.0.0 with no Nous registration, password sign-in needs no callback address: the
    link names this machine's LAN address, which a phone reaches, not the loopback one."""
    from hermes_cli import webapp_access

    monkeypatch.setattr(gated.server.app.state, "bound_host", "0.0.0.0")
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.0.2.20")

    answer = _verb(tmp_path, gated.server, {"session_id": SESSION}, url="http://127.0.0.1:9120")
    assert answer["ok"], answer
    assert answer["result"]["available"] is True
    assert answer["result"]["url"].startswith("http://192.0.2.20:9120/webapp/continue/")


def test_an_oauth_only_webapp_on_every_interface_without_a_registration_stays_local(gated, tmp_path, monkeypatch):
    """OAuth sign-in returns only to the address it was set up for: with no LAN registration, a LAN
    address would send the phone through a sign-in that cannot finish."""
    from hermes_cli import webapp_access
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(gated.server.app.state, "bound_host", "0.0.0.0")
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.0.2.20")

    answer = _verb(tmp_path, gated.server, {"session_id": SESSION}, url="http://127.0.0.1:9120")
    assert answer["result"] == {"available": False, "reason": "local_only"}


def test_no_link_while_the_webapp_bundle_is_missing(gated, tmp_path, monkeypatch):
    """A listener still marked serving without its built page would send the phone through sign-in
    to a 404: Desktop is told the Webapp is unavailable instead, as ``webapp-launch`` refuses."""
    empty = tmp_path / "no-bundle"
    empty.mkdir()
    monkeypatch.setattr(gated.server.app.state, "web_dist", empty, raising=False)
    minted = dict(getattr(gated.server.app.state, "webapp_handoffs", {}))

    answer = _verb(tmp_path, gated.server, {"session_id": SESSION})
    assert answer["ok"], answer
    assert answer["result"]["available"] is False and answer["result"]["reason"] == "unavailable"
    assert getattr(gated.server.app.state, "webapp_handoffs", {}) == minted  # no link minted


def test_signing_out_ends_every_handoff_link_even_after_signing_in_again(gated, tmp_path):
    from tests.hermes_cli.test_webapp_gated_sign_out import _sign_in_with_password

    ask = _ask(tmp_path, gated.server)
    paths = []
    for _ in range(2):
        answer = ask("webapp-handoff", {"session_id": SESSION})
        assert answer["ok"], answer
        paths.append(answer["result"]["url"].removeprefix(WEBAPP))

    browser = gated.browser()
    _sign_in_with_password(browser)
    assert browser.get(paths[0], follow_redirects=False).status_code == 303

    assert ask("webapp-sign-out")["ok"]
    # Signed in again, so the gate lets the browser through and the link itself is what refuses.
    _sign_in_with_password(browser)
    for path in paths:
        old = browser.get(path, follow_redirects=False)
        assert old.status_code == 410
        assert "location" not in old.headers and SESSION not in old.text


def test_a_webapp_other_devices_cannot_reach_gets_the_reason_instead_of_a_link(tmp_path, monkeypatch):
    webapp = serve_webapp(tmp_path, monkeypatch)  # loopback bind, no sign-in gate

    answer = _verb(tmp_path, webapp.server, {"session_id": SESSION})
    assert answer["ok"], answer
    assert answer["result"] == {"available": False, "reason": "local_only"}
    # Nothing at the continue path either: on a private Webapp it would skip sign-in.
    assert webapp.client.get("/webapp/continue/anything", follow_redirects=False).status_code == 404
