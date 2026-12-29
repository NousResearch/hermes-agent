"""``hermes mcp login`` lists the scopes it requests when only the server's metadata chose them."""

from __future__ import annotations

import argparse
import json
import threading
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, reset_mcp_state
from tests.waiting import wait_until

pytest.importorskip("mcp.client.auth.oauth2")
from tools.mcp.auth import flows, force_interactive_oauth
from tools.mcp.manager import register_mcp_servers

NOTE = "every scope it publishes is requested"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def servers(hermes_home):
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth:
        oauth.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        yield hermes_home.path, mcp_srv, oauth


def _approve(url: str) -> None:
    def answered() -> bool:
        try:
            httpx.get(url, follow_redirects=True, timeout=10.0)
        except httpx.ConnectError:  # the callback listener is not up yet
            return False
        return True

    wait_until(answered, timeout=15.0, what="the callback listener")


@pytest.fixture
def browser(monkeypatch, capsys):
    """Approves each sign-in; records the scope in its URL and what the terminal showed before it opened."""
    seen: list[tuple[str, str]] = []

    def open_url(url: str) -> bool:
        seen.append((parse_qs(urlsplit(url).query)["scope"][0], capsys.readouterr().err))
        threading.Thread(target=_approve, args=(url,), daemon=True).start()
        return True

    monkeypatch.setattr(flows, "_can_open_browser", lambda: True)
    monkeypatch.setattr(flows.webbrowser, "open", open_url)
    return seen


def _login(home, mcp_srv, browser, **oauth_config) -> tuple[str, str]:
    from hermes_cli.mcp_config import mcp_command

    (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"srv": {
        "url": mcp_srv.url, "auth": "oauth", "oauth": {"cimd": False, **oauth_config}}}}), encoding="utf-8")
    browser.clear()
    assert mcp_command(argparse.Namespace(mcp_action="login", name="srv", flow=None, all=False)) == 0
    assert len(browser) == 1
    return browser[0]


def test_published_scopes_are_listed_before_the_browser_opens(servers, browser) -> None:
    home, mcp_srv, oauth = servers
    oauth.config.scopes_supported = ["mcp:read", "mcp:\x1b[2Jwrite\u202e\u0443"]
    requested, shown = _login(home, mcp_srv, browser)
    assert requested.split() == oauth.config.scopes_supported
    assert NOTE in shown and "    mcp:read\n    mcp:?[2Jwrite??\n" in shown, shown
    assert "`oauth.scope` for 'srv'" in shown
    assert "\x1b[2J" not in shown.split("Open this URL")[0]


def test_scopes_chosen_by_the_config_or_the_server_are_not_listed(servers, browser) -> None:
    home, mcp_srv, _oauth = servers
    requested, shown = _login(home, mcp_srv, browser, scope="mcp:read")
    assert requested == "mcp:read" and NOTE not in shown

    mcp_srv.faults.sign_in_challenge = ', scope="mcp:write"'
    requested, shown = _login(home, mcp_srv, browser)
    assert requested == "mcp:write" and NOTE not in shown


def test_a_connection_outside_the_login_command_prints_only_the_url(servers, browser) -> None:
    _home, mcp_srv, _oauth = servers
    with force_interactive_oauth():
        assert register_mcp_servers({"srv": {"url": mcp_srv.url, "auth": "oauth", "oauth": {"cimd": False}}})
    assert [NOTE in shown for _scope, shown in browser] == [False]


def test_a_sign_in_without_a_terminal_prints_nothing(servers, capfd) -> None:
    """Desktop and the dashboard hand the URL to a client; the note would only reach the gateway's log."""
    from tui_gateway.mcp_oauth_sessions import poll_flow, start_flow

    home, mcp_srv, _oauth = servers
    started = start_flow(str(home), "srv", {"url": mcp_srv.url, "auth": "oauth"}, url_timeout=15.0)
    _approve(started["auth_url"])
    wait_until(lambda: poll_flow(started["session_id"], "srv")["status"] == "approved", timeout=15.0, what="the sign-in")
    assert NOTE not in capfd.readouterr().err
