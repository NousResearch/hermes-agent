"""A tool call refused with 403 ``insufficient_scope`` against a real HTTP MCP server."""

from __future__ import annotations

import asyncio
import threading
import urllib.request
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, RunningFakeOAuthServer, call_mcp_tool, get_server_entry, reset_mcp_state, scoped_home)
from tests.waiting import wait_until
from tools.mcp.auth import HermesTokenStorage, flows, force_interactive_oauth, suppress_interactive_oauth
from tools.mcp.auth.coordinator import get_manager
from tools.mcp.manager import register_mcp_servers

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _signed_in(home, scope: str | None = "files:read") -> HermesTokenStorage:
    storage = HermesTokenStorage("files", hermes_home=home)
    asyncio.run(storage.set_tokens(OAuthToken(
        access_token="tok", token_type="Bearer", expires_in=3600, scope=scope)))
    return storage


def _approve(url: str) -> None:
    """Approve on the consent page, again until Hermes' callback listener is up: the page opens before it."""
    def answered() -> bool:
        try:
            urllib.request.urlopen(url, timeout=10).close()
        except OSError:  # the callback listener is not up yet
            return False
        return True
    wait_until(answered, timeout=15.0, what="the callback listener")


def test_missing_scope_names_the_scope_and_keeps_the_sign_in_and_session(hermes_home) -> None:
    storage = _signed_in(hermes_home.path)
    with RunningFakeHttpMcpServer() as srv, suppress_interactive_oauth():
        assert register_mcp_servers({
            "files": {"url": srv.url, "auth": "oauth", "trust": "full"},
            "keyed": {"url": srv.url, "headers": {"Authorization": "Bearer key"}, "trust": "full"},
        })
        session = get_server_entry("files")[1].session
        srv.faults.write_item_needs_scope = "files:write"

        refused = call_mcp_tool("mcp__files__write_item", {"item_id": "a"})

        assert refused.get("insufficient_scope") is True, refused
        assert "outcome_uncertain" not in refused and "needs_reauth" not in refused, refused
        assert 'hermes config set mcp_servers.files.oauth.scope "files:read files:write"' in refused["error"]
        assert "hermes mcp login files" in refused["error"]
        assert asyncio.run(storage.get_tokens()).access_token == "tok"
        assert get_server_entry("files")[1].session is session
        assert "result" in call_mcp_tool("mcp__files__read_item", {"item_id": "a"})

        # Without a usable scope name there is nothing to run, and text a shell would run is never shown.
        for unusable in ("", "x$(touch pwned)"):
            srv.faults.write_item_needs_scope = unusable
            error = call_mcp_tool("mcp__files__write_item", {"item_id": "a"})["error"]
            assert "did NOT run" in error and "documentation or its admin" in error, error
            assert "`" not in error and "touch pwned" not in error, error
        # A server that uses an API key has no sign-in to widen.
        assert "mcp login" not in call_mcp_tool("mcp__keyed__write_item", {"item_id": "a"})["error"]


def test_commands_name_the_calling_profile_and_keep_every_configured_scope(hermes_home) -> None:
    work = hermes_home.path / "profiles" / "work"
    work.mkdir(parents=True)
    _signed_in(work)
    with RunningFakeHttpMcpServer() as srv, suppress_interactive_oauth(), scoped_home(work):
        assert register_mcp_servers({"files": {
            "url": srv.url, "auth": "oauth", "trust": "full", "oauth": {"scope": "offline_access files:read"}}})
        srv.faults.write_item_needs_scope = "files:write"
        error = call_mcp_tool("mcp__files__write_item", {"item_id": "a"})["error"]
    assert ('`hermes -p work config set mcp_servers.files.oauth.scope "offline_access files:read files:write"`'
            in error), error
    assert "`hermes -p work mcp login files`" in error, error


@pytest.mark.parametrize("late_approval", [False, True])
def test_write_that_runs_after_approval_is_not_reported_as_never_run(hermes_home, monkeypatch, late_approval) -> None:
    """The tool timeout passes while the approved write runs, or (on the older MCP protocol, where the refused
    request stays open) before the user approves it."""
    approved = threading.Event()

    def browser(url: str) -> bool:
        def approve() -> None:
            approved.wait(30.0)
            _approve(url)
        threading.Thread(target=approve, daemon=True).start()
        return True

    monkeypatch.setattr(flows, "_can_open_browser", lambda: True)
    monkeypatch.setattr(flows.webbrowser, "open", browser)
    _signed_in(hermes_home.path)
    with RunningFakeHttpMcpServer() as srv, RunningFakeOAuthServer() as oauth, force_interactive_oauth():
        oauth.config.resource_url = srv.url
        assert register_mcp_servers({"files": {
            "url": srv.url, "auth": "oauth", "trust": "full", "timeout": 3 if late_approval else 6,
            "protocol": "legacy" if late_approval else "auto"}})
        srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        srv.faults.write_item_needs_scope, srv.faults.write_item_scoped_token = "files:write", oauth.config.access_token
        srv.faults.hold_write_item_reply = threading.Event()
        try:
            if not late_approval:
                approved.set()
            result = call_mcp_tool("mcp__files__write_item", {"item_id": "a"})
            approved.set()
            wait_until(lambda: srv.faults.call_counts == {"write_item": 1}, timeout=10.0, what="the approved write")
        finally:
            approved.set()
            srv.faults.hold_write_item_reply.set()
        assert result.get("outcome_uncertain") is True and "did NOT run" not in result["error"], result


@pytest.fixture
def oauth():
    with RunningFakeOAuthServer() as server:
        yield server


@pytest.fixture
def user_present(hermes_home, monkeypatch, oauth):
    """A server that refuses ``write_item`` whatever the sign-in carries, and a user who approves every consent
    page; yields the home, the server and the scopes each page asked for."""
    pages: list[str] = []

    def browser(url: str) -> bool:
        pages.append(parse_qs(urlsplit(url).query)["scope"][0])
        threading.Thread(target=_approve, args=(url,), daemon=True).start()
        return True

    monkeypatch.setattr(flows, "_can_open_browser", lambda: True)
    monkeypatch.setattr(flows.webbrowser, "open", browser)
    with RunningFakeHttpMcpServer() as srv, force_interactive_oauth():
        oauth.config.resource_url = srv.url
        srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        yield hermes_home.path, srv, pages


def _refused_write(srv, scope_param: str) -> None:
    """One refused call; *scope_param* follows the error in the server's challenge."""
    srv.faults.write_item_needs_scope, srv.faults.write_item_scope_param = "", scope_param
    refused = call_mcp_tool("mcp__files__write_item", {"item_id": "a"})
    assert refused.get("insufficient_scope") is True and "did NOT run" in refused["error"], refused


def _register(srv, **oauth) -> None:
    # Without a client metadata document the callback port is a free one, not one of five fixed ones.
    assert register_mcp_servers({"files": {
        "url": srv.url, "auth": "oauth", "trust": "full", "oauth": {"cimd": False, **oauth}}})


@pytest.mark.parametrize("granted, needs", [
    ("files:read", ""), ("files:read", ', scope=""'), ("files:read", ', scope="files:read"'), (None, ""),
    ("files:read,files:list", ', scope="files:list"'), ("files:read", ', error_description="no scope=files:write"'),
], ids=["no-scope", "empty-scope", "granted-scope", "grant-not-recorded", "comma-separated-grant", "description"])
@pytest.mark.parametrize("configured", [{}, {"scope": "files:read"}], ids=["default", "configured"])
def test_refusal_that_names_nothing_new_opens_no_consent_page(user_present, configured, granted, needs) -> None:
    """Regression for #163259: the same consent page opened again on every such call."""
    home, srv, pages = user_present
    storage = _signed_in(home, granted)
    _register(srv, **configured)
    session = get_server_entry("files")[1].session
    for _ in range(2):
        _refused_write(srv, needs)
    assert pages == []
    assert asyncio.run(storage.get_tokens()).access_token == "tok"
    assert get_server_entry("files")[1].session is session


def test_refusal_that_names_a_missing_scope_asks_once(user_present) -> None:
    home, srv, pages = user_present
    storage = _signed_in(home)
    _register(srv)
    _refused_write(srv, ', scope="files:read files:write"')
    assert [set(page.split()) for page in pages] == [{"files:read", "files:write"}]
    assert storage.load_oauth_metadata() is not None  # a refresh after a restart needs it

    _refused_write(srv, ', scope="files:write"')  # approved above, and still refused: the account lacks it
    assert len(pages) == 1
    _refused_write(srv, ', scope="files:delete"')
    assert len(pages) == 2


@pytest.mark.parametrize("signed_in, needs", [(True, ', scope="files:write"'), (False, "")],
                         ids=["grant-not-recorded", "not-signed-in"])
def test_consent_page_opens_when_the_grant_is_unknown_or_absent(user_present, signed_in, needs) -> None:
    home, srv, pages = user_present
    if signed_in:
        _signed_in(home, None)
    _register(srv)
    _refused_write(srv, needs)
    assert len(pages) == 1


def test_scope_parameter_in_another_case_still_asks(user_present) -> None:
    """Parameter names ignore case (RFC 9110 section 11.2)."""
    home, srv, pages = user_present
    _signed_in(home)
    _register(srv, scope="files:read files:write")
    _refused_write(srv, ', Scope = "files:write"')
    assert pages == ["files:read files:write"]


@pytest.mark.parametrize("needs", [', Scope="files:write"', ', error_description="set scope=all", scope="files:write"'],
                         ids=["other-case", "description"])
def test_consent_page_asks_for_the_scope_the_refusal_names(user_present, needs) -> None:
    """Without ``oauth.scope`` the page's scopes come from the refusal, so it must be read the same way there."""
    home, srv, pages = user_present
    _signed_in(home)
    _register(srv)
    for _ in range(2):
        _refused_write(srv, needs)
    assert pages == ["files:read files:write"]


def test_scope_the_provider_did_not_grant_is_asked_for_once_per_sign_in(user_present, oauth) -> None:
    """RFC 6749 section 5.1: the approval may grant less than was requested."""
    home, srv, pages = user_present
    storage = _signed_in(home)
    _register(srv)
    oauth.config.granted_scope, oauth.config.expires_in = "files:read", 2
    _refused_write(srv, ', scope="files:write"')
    assert asyncio.run(storage.get_tokens()).scope == "files:read"
    _refused_write(srv, ', scope="files:write"')
    assert len(pages) == 1

    context = get_manager().get_or_build_provider("files", srv.url, {"cimd": False}).context
    wait_until(lambda: not context.is_token_valid(), timeout=10.0, what="the access token to expire")
    oauth.config.expires_in = 3600
    _refused_write(srv, ', scope="files:write"')
    assert context.current_tokens.access_token == oauth.config.refreshed_token
    assert len(pages) == 1  # a refresh is the same sign-in

    _signed_in(home)  # as `hermes mcp login` in another terminal does
    _refused_write(srv, ', scope="files:write"')
    assert len(pages) == 2
