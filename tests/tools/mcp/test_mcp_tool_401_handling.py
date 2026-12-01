"""Tests for MCP tool-handler auth-failure detection.

When a tool call raises UnauthorizedError / OAuthNonInteractiveError /
httpx.HTTPStatusError(401), the handler should:
  1. Ask MCPOAuthManager.handle_401 if recovery is viable.
  2. If yes, trigger MCPServerTask._reconnect_event and retry once.
  3. If no, return a structured needs_reauth error so the model stops
     hallucinating manual refresh attempts.
"""
import asyncio
import json
from unittest.mock import MagicMock

import pytest


pytest.importorskip("mcp.client.auth.oauth2")
from tools.mcp import loop as _mcp_loop


def test_is_auth_error_detects_oauth_flow_error():
    from tools.mcp.errors import _is_auth_error
    from mcp.client.auth import OAuthFlowError

    assert _is_auth_error(OAuthFlowError("expired")) is True


def test_call_tool_handler_returns_needs_reauth_on_unrecoverable_401(monkeypatch, tmp_path):
    """When session.call_tool raises 401 and handle_401 returns False,
    handler returns a structured needs_reauth error (not a generic failure)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.oauth_manager import get_manager, reset_manager_for_tests
    from mcp.client.auth import OAuthFlowError

    reset_manager_for_tests()

    # Stub server
    server = MagicMock()
    server.name = "srv"
    session = MagicMock()

    async def _call_tool_raises(*a, **kw):
        raise OAuthFlowError("token expired")

    session.call_tool = _call_tool_raises
    server.session = session
    server._reconnect_event = MagicMock()
    server._ready = MagicMock()
    server._ready.is_set.return_value = True

    from tools.mcp import client as mcp_tool
    mcp_tool._servers["srv"] = server
    mcp_tool._server_trust_levels["srv"] = "full"  # registration records one for every server
    mcp_tool._server_error_counts.pop("srv", None)

    # Ensure the MCP loop exists (run_on_mcp_loop needs it)
    _mcp_loop._ensure_mcp_loop()

    # Force handle_401 to return False (no recovery available)
    mgr = get_manager()

    async def _h401(name, token=None):
        return False

    monkeypatch.setattr(mgr, "handle_401", _h401)

    try:
        handler = _make_tool_handler("srv", "tool1", 10.0)
        result = handler({"arg": "v"})
        parsed = json.loads(result)
        assert parsed.get("needs_reauth") is True, f"expected needs_reauth, got: {parsed}"
        assert parsed.get("server") == "srv"
        assert "re-auth" in parsed.get("error", "").lower() or "reauth" in parsed.get("error", "").lower()
    finally:
        mcp_tool._servers.pop("srv", None)
        mcp_tool._server_trust_levels.pop("srv", None)
        mcp_tool._server_error_counts.pop("srv", None)


def test_call_tool_handler_non_auth_error_still_generic(monkeypatch, tmp_path):
    """Non-auth exceptions still surface via the generic error path, not needs_reauth."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp.handlers import _make_tool_handler

    server = MagicMock()
    server.name = "srv"
    session = MagicMock()

    async def _raises(*a, **kw):
        raise RuntimeError("unrelated")

    session.call_tool = _raises
    server.session = session

    from tools.mcp import client as mcp_tool
    from tools.mcp import loop as _mcp_loop
    mcp_tool._servers["srv"] = server
    mcp_tool._server_trust_levels["srv"] = "full"  # registration records one for every server
    mcp_tool._server_error_counts.pop("srv", None)
    _mcp_loop._ensure_mcp_loop()

    try:
        handler = _make_tool_handler("srv", "tool1", 10.0)
        result = handler({"arg": "v"})
        parsed = json.loads(result)
        assert "needs_reauth" not in parsed
        assert parsed.get("error")
    finally:
        mcp_tool._servers.pop("srv", None)
        mcp_tool._server_trust_levels.pop("srv", None)
        mcp_tool._server_error_counts.pop("srv", None)


def test_folded_tools_call_401_asks_only_its_own_call_for_sign_in(monkeypatch, tmp_path):
    """mcp >= 2.0 folds a 401 on tools/call into a generic INTERNAL_ERROR MCPError (#121285). The owned
    client's response hook sees the status; only the call whose own request was refused gets the sign-in
    error. A concurrent call of another tool that fails for another reason, and a 401 on the background
    GET stream, stay generic failures."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR
    from tools.mcp import client as mcp_tool
    from tools.mcp.common import _core
    from tools.mcp.errors import _make_http_rejection_recorder
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.oauth_manager import get_manager, reset_manager_for_tests

    reset_manager_for_tests()
    httpx = _core.sdk_httpx()
    server = MagicMock()
    server.name = "anon"
    server._config = {"url": "https://hyper3d.example/mcp"}
    server._auth_type = ""
    server._http_rejection = {}
    statuses = {"locked": 401, "broken": 500}

    async def _wire(method, tool=None):  # one request through a real client carrying the production hook
        transport = httpx.MockTransport(lambda req: httpx.Response(statuses.get(tool, 401), request=req))
        async with httpx.AsyncClient(transport=transport, event_hooks={
                "response": [_make_http_rejection_recorder(server._http_rejection)]}) as client:
            if method == "GET":
                await client.get("https://hyper3d.example/mcp")
            else:
                await client.post("https://hyper3d.example/mcp", json={
                    "jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": tool, "arguments": {}}})

    async def _call_tool(name, arguments=None, **kw):
        if name == "broken":  # a concurrent 401 for another tool and a GET-stream 401 land while this call fails
            await _wire("POST", "locked")
            await _wire("GET")
        await _wire("POST", name)
        raise MCPError(INTERNAL_ERROR, "Server returned an error response")

    server.session = MagicMock()
    server.session.call_tool = _call_tool
    server._reconnect_event = MagicMock()
    server._ready = MagicMock()
    server._ready.is_set.return_value = True
    mcp_tool._servers["anon"] = server
    mcp_tool._server_trust_levels["anon"] = "full"
    mcp_tool._server_error_counts.pop("anon", None)
    _mcp_loop._ensure_mcp_loop()

    async def _h401(name, token=None):
        return False
    monkeypatch.setattr(get_manager(), "handle_401", _h401)
    try:
        broken = json.loads(_make_tool_handler("anon", "broken", 10.0)({}))
        assert "needs_reauth" not in broken and "Server returned an error response" in broken["error"], broken
        locked = json.loads(_make_tool_handler("anon", "locked", 10.0)({}))
        assert locked.get("needs_reauth") is True, locked
        assert "anonymously" in locked["error"] and "hermes mcp login anon" in locked["error"], locked
    finally:
        mcp_tool._servers.pop("anon", None)
        mcp_tool._server_trust_levels.pop("anon", None)
        mcp_tool._server_error_counts.pop("anon", None)
