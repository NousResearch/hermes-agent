"""No page the dashboard or ``hermes serve`` answers without a credential carries the session token.

Any process that can open the loopback port can fetch ``GET /``: another OS account on the host, or a
networked container on Docker Desktop, whose connections reach host loopback through a VM proxy running
as the owner's own user. The browser instead receives the token through the one-use launch link
``hermes dashboard`` prints (``/webapp/launch``), the same handoff the Webapp uses.
"""
import io
import os
import re
from contextlib import redirect_stdout
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_routers import webapp

ORIGIN = "http://127.0.0.1:9119"


@pytest.fixture
def dashboard(monkeypatch, tmp_path):
    """The standalone loopback dashboard's app state, its token, and a built SPA."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><head></head><body>spa</body></html>", encoding="utf-8")
    monkeypatch.setattr(web_server, "WEB_DIST", dist)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    state = web_server.app.state
    for key, value in (("ui_surface", None), ("gateway_runner", None), ("auth_required", False),
                       ("bound_host", "127.0.0.1"), ("webapp_window_tickets", {}),
                       ("withhold_session_token", False)):
        monkeypatch.setattr(state, key, value, raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "t" * 43)
    return state


def _spa(headless: bool, monkeypatch) -> TestClient:
    if headless:
        monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    spa = FastAPI()
    web_server.mount_spa(spa)
    return TestClient(spa, base_url=ORIGIN)


@pytest.mark.parametrize("headless", [False, True], ids=["dashboard", "serve"])
@pytest.mark.parametrize("peer_uid", ["other-account", "owner-via-proxy"])
def test_an_unauthenticated_loopback_request_gets_no_session_token(dashboard, monkeypatch, headless, peer_uid):
    """Neither another account's connection nor one proxied in as the owner's uid (Docker Desktop)
    reads the token from any entry document."""
    uid = os.getuid() if peer_uid == "owner-via-proxy" else os.getuid() + 1  # windows-footgun: ok — test-only value
    monkeypatch.setattr(webapp, "_loopback_peer_uid", lambda client, server: uid)
    client = _spa(headless, monkeypatch)
    for path in ("/", "/index.html", "/sessions"):
        page = client.get(path, headers={"accept": "text/html"})
        assert web_server._SESSION_TOKEN not in page.text, path
        assert "__HERMES_SESSION_TOKEN__" not in page.text, path


def test_serve_with_a_provisioned_token_serves_no_token_page(dashboard, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", web_server._SESSION_TOKEN)
    page = _spa(True, monkeypatch).get("/")
    assert page.status_code == 404
    assert web_server._SESSION_TOKEN not in page.text


def _ticket(link: str) -> str:
    return parse_qs(urlsplit(link).fragment)["ticket"][0]


def _spend(client: TestClient, ticket: str):
    return client.post("/webapp/window-session", headers={"Origin": ORIGIN, "X-Hermes-Window-Ticket": ticket})


def _printed_link(state) -> str:
    from hermes_cli.web_server_lifecycle import _announce_launch_link

    out = io.StringIO()
    with redirect_stdout(out):
        _announce_launch_link(state, "127.0.0.1", 9119, False, "")
    links = re.findall(r"http://\S+/webapp/launch#\S+", out.getvalue())
    assert len(links) == 1, out.getvalue()
    return links[0]


def test_the_printed_launch_link_signs_one_tab_in_once(dashboard, monkeypatch):
    monkeypatch.setattr("gateway.webapp_listener._one_use_links_work", lambda: True)
    monkeypatch.setattr(webapp, "_peer_is_server_user", lambda request: True)
    link = _printed_link(dashboard)
    client = TestClient(web_server.app, base_url=ORIGIN)

    launch = client.get(urlsplit(link).path)
    assert launch.status_code == 200 and web_server._SESSION_TOKEN not in launch.text
    assert "hermes dashboard" in launch.text

    spent = _spend(client, _ticket(link))
    assert spent.status_code == 200, spent.text
    token = spent.json()["token"]
    assert client.get("/api/config", headers={"X-Hermes-Session-Token": token}).status_code == 200
    assert _spend(client, _ticket(link)).status_code == 403  # one use


def test_another_accounts_connection_cannot_spend_the_launch_link(dashboard, monkeypatch):
    monkeypatch.setattr("gateway.webapp_listener._one_use_links_work", lambda: True)
    owner = {"is": False}
    monkeypatch.setattr(webapp, "_peer_is_server_user", lambda request: owner["is"])
    link = _printed_link(dashboard)
    client = TestClient(web_server.app, base_url=ORIGIN)

    assert _spend(client, _ticket(link)).status_code == 403
    owner["is"] = True
    assert _spend(client, _ticket(link)).status_code == 200  # the refusal did not burn it


def test_a_second_hermes_dashboard_hands_out_a_link_to_the_running_one(dashboard, monkeypatch, capsys):
    """``hermes dashboard`` against a running dashboard mints the link with the token the owner wrote
    user-only beside its host record."""
    import httpx
    from types import SimpleNamespace

    from gateway import host_rendezvous as hr
    from hermes_cli.main_dashboard import _open_attached_dashboard

    client = TestClient(web_server.app, base_url=ORIGIN)
    monkeypatch.setattr(hr, "read_token", lambda role: web_server._SESSION_TOKEN)
    monkeypatch.setattr(httpx, "post", lambda url, headers, **_: client.post(urlsplit(url).path, headers=headers))

    _open_attached_dashboard(SimpleNamespace(role="serve"), ORIGIN, f"{ORIGIN}/?profile=default", "default",
                             no_open=True)

    link = re.search(r"http://\S+/webapp/launch#\S+", capsys.readouterr().out).group(0)
    spent = _spend(client, _ticket(link))
    assert spent.status_code == 200 and spent.json()["token"] == web_server._SESSION_TOKEN
