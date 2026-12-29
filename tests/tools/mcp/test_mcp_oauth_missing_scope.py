"""A tool call refused with 403 ``insufficient_scope`` against a real HTTP MCP server."""

from __future__ import annotations

import asyncio
import threading
import urllib.request

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, RunningFakeOAuthServer, call_mcp_tool, get_server_entry, reset_mcp_state, scoped_home)
from tests.waiting import wait_until
from tools.mcp.auth import HermesTokenStorage, flows, force_interactive_oauth, suppress_interactive_oauth
from tools.mcp.manager import register_mcp_servers

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _signed_in(home) -> HermesTokenStorage:
    storage = HermesTokenStorage("files", hermes_home=home)
    asyncio.run(storage.set_tokens(OAuthToken(
        access_token="tok", token_type="Bearer", expires_in=3600, scope="files:read")))
    return storage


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
            urllib.request.urlopen(url, timeout=10).close()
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
