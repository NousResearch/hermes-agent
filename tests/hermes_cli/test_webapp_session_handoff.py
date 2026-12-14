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


def _verb(tmp_path, web, params):
    """Ask the gateway serving *web* for ``webapp-handoff`` over its control socket."""
    from gateway.control_socket import GatewayControlServer
    from gateway.webapp_listener import register_control_verbs

    home = tmp_path / ".hermes"
    runner = SimpleNamespace(
        session_control_server=GatewayControlServer(home),
        webapp_status={"state": "serving", "url": WEBAPP, "reason": None},
        session_api=SimpleNamespace(app=SimpleNamespace(web=web)))
    register_control_verbs(runner, home)
    raw = json.dumps({"protocol": 1, "verb": "webapp-handoff", "id": 1, "params": params}).encode()
    return json.loads(runner.session_control_server.handle_request_line(raw, "same-user"))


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
    ({"enabled": True}, "local_only"),
])
def test_desktop_is_told_why_a_chat_cannot_be_opened_elsewhere(monkeypatch, webapp, reason):
    """The pane's request: with the Webapp off, or served to this computer only, Desktop gets the
    reason it explains, read from the config, without asking a gateway."""
    from hermes_cli.config import load_config, save_config
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    client = native_desktop_client(monkeypatch)
    save_config({**load_config(), "webapp": webapp})

    answer = client.post("/api/webapp-access/handoff", json={"session_id": SESSION})
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"available": False, "reason": reason}


def test_a_webapp_other_devices_cannot_reach_gets_the_reason_instead_of_a_link(tmp_path, monkeypatch):
    webapp = serve_webapp(tmp_path, monkeypatch)  # loopback bind, no sign-in gate

    answer = _verb(tmp_path, webapp.server, {"session_id": SESSION})
    assert answer["ok"], answer
    assert answer["result"] == {"available": False, "reason": "local_only"}
    # Nothing at the continue path either: on a private Webapp it would skip sign-in.
    assert webapp.client.get("/webapp/continue/anything", follow_redirects=False).status_code == 404
