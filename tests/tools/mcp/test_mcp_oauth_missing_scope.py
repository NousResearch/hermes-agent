"""A tool call refused with 403 ``insufficient_scope`` against a real HTTP MCP server, with nobody there to approve."""

from __future__ import annotations

import asyncio

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, get_server_entry, reset_mcp_state
from tools.mcp.auth import HermesTokenStorage, suppress_interactive_oauth
from tools.mcp.manager import register_mcp_servers

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_missing_scope_names_the_scope_and_keeps_the_sign_in_and_session(hermes_home) -> None:
    storage = HermesTokenStorage("files", hermes_home=hermes_home.path)
    asyncio.run(storage.set_tokens(OAuthToken(
        access_token="tok", token_type="Bearer", expires_in=3600, scope="files:read")))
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

        # Scope names come from the server: text a shell would run never reaches the suggested command.
        srv.faults.write_item_needs_scope = "x$(touch pwned)"
        assert "touch pwned" not in call_mcp_tool("mcp__files__write_item", {"item_id": "a"})["error"]
        # A server that uses an API key has no sign-in to widen.
        assert "mcp login" not in call_mcp_tool("mcp__keyed__write_item", {"item_id": "a"})["error"]
