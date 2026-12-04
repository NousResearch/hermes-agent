"""Tests for MCP tool-handler auth-failure detection.

When a tool call raises UnauthorizedError / OAuthNonInteractiveError /
httpx.HTTPStatusError(401), the handler should:
  1. Ask MCPOAuthManager.handle_401 if recovery is viable.
  2. If yes, trigger MCPServerTask._reconnect_event and retry once.
  3. If no, return a structured needs_reauth error so the model stops
     hallucinating manual refresh attempts.
"""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import contextvars
import json
from unittest.mock import MagicMock

import pytest


pytest.importorskip("mcp.client.auth.oauth2")
from tools.mcp import runtime as _mcp_loop


def test_is_auth_error_detects_oauth_flow_error():
    from tools.mcp.errors import _is_auth_error
    from mcp.client.auth import OAuthFlowError

    assert _is_auth_error(OAuthFlowError("expired")) is True


def test_call_tool_handler_returns_needs_reauth_on_unrecoverable_401(monkeypatch, tmp_path):
    """When session.call_tool raises 401 and handle_401 returns False,
    handler returns a structured needs_reauth error (not a generic failure)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests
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

    from tools.mcp import connection as mcp_tool
    _mcp_store.servers["srv"] = server
    _mcp_store.trust_levels["srv"] = "full"  # registration records one for every server
    _mcp_store.error_counts.pop("srv", None)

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
        _mcp_store.servers.pop("srv", None)
        _mcp_store.trust_levels.pop("srv", None)
        _mcp_store.error_counts.pop("srv", None)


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

    from tools.mcp import connection as mcp_tool
    from tools.mcp import runtime as _mcp_loop
    _mcp_store.servers["srv"] = server
    _mcp_store.trust_levels["srv"] = "full"  # registration records one for every server
    _mcp_store.error_counts.pop("srv", None)
    _mcp_loop._ensure_mcp_loop()

    try:
        handler = _make_tool_handler("srv", "tool1", 10.0)
        result = handler({"arg": "v"})
        parsed = json.loads(result)
        assert "needs_reauth" not in parsed
        assert parsed.get("error")
    finally:
        _mcp_store.servers.pop("srv", None)
        _mcp_store.trust_levels.pop("srv", None)
        _mcp_store.error_counts.pop("srv", None)


def _http_server(name, call_tool, auth_type=""):
    """A registered HTTP server whose session runs *call_tool*; no reconnect hook, so an auth retry runs at once."""
    from tools.mcp import connection as mcp_tool
    server = MagicMock()
    del server._reconnect_event
    server.name = name
    server._config = {"url": "https://mcp.example.com/mcp"}
    server._auth_type = auth_type
    server._http_rejection = {}
    server.session = MagicMock()
    server.session.call_tool = call_tool
    _mcp_store.servers[name] = server
    _mcp_store.trust_levels[name] = "full"
    _mcp_store.error_counts.pop(name, None)
    _mcp_loop._ensure_mcp_loop()
    return server


def _drop_server(name):
    from tools.mcp import connection as mcp_tool
    for table in (_mcp_store.servers, _mcp_store.trust_levels, _mcp_store.error_counts):
        table.pop(name, None)


def _post_tools_call(server, rid, tool, respond, auth=None):
    """One ``tools/call`` POST through a real SDK httpx client carrying the production response hook."""
    from tools.mcp import connection as _core
    from tools.mcp.errors import _make_http_rejection_recorder
    httpx = _core.sdk_httpx()

    async def _send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth, event_hooks={
                "response": [_make_http_rejection_recorder(server._http_rejection)]}) as client:
            await client.post("https://mcp.example.com/mcp", json={
                "jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": {}}})
    return _send()


def test_folded_tools_call_401_asks_only_its_own_call_for_sign_in(monkeypatch, tmp_path):
    """mcp >= 2.0 folds a 401 on tools/call into a generic INTERNAL_ERROR MCPError (#121285). The owned
    client's response hook sees the status; only the call whose own request was refused gets the sign-in
    error. A concurrent call of the same tool that gets the 401, and a 401 on the background GET stream,
    leave a call that failed for another reason a generic failure. A server whose bearer its app publishes
    at connect is not anonymous: its 401 asks for an app restart, not ``hermes mcp login``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR
    from hermes_cli.agent_plugins import _clear_liveness, _set_liveness
    from tools.mcp import connection as _core
    from tools.mcp.errors import _make_http_rejection_recorder
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests

    reset_manager_for_tests()
    httpx = _core.sdk_httpx()
    status = {"locked": 401, "broken": 500}

    def _answer(code):
        return lambda req: httpx.Response(code, request=req)

    async def _call_tool(name, arguments=None, **kw):
        if name == "broken":  # another call (its own task context) of this tool is refused; so is the GET stream
            other = _post_tools_call(server, 8, "broken", _answer(401))
            await asyncio.get_running_loop().create_task(other, context=contextvars.Context())
            async with httpx.AsyncClient(transport=httpx.MockTransport(_answer(401)), event_hooks={
                    "response": [_make_http_rejection_recorder(server._http_rejection)]}) as client:
                await client.get("https://mcp.example.com/mcp")
        await _post_tools_call(server, 7, name, _answer(status[name]))
        raise MCPError(INTERNAL_ERROR, "Server returned an error response")

    server = _http_server("anon", _call_tool)

    async def _h401(name, token=None):
        return False
    monkeypatch.setattr(get_manager(), "handle_401", _h401)
    try:
        broken = json.loads(_make_tool_handler("anon", "broken", 10.0)({}))
        assert "needs_reauth" not in broken and "Server returned an error response" in broken["error"], broken
        locked = json.loads(_make_tool_handler("anon", "locked", 10.0)({}))
        assert locked.get("needs_reauth") is True, locked
        assert "anonymously" in locked["error"] and "hermes mcp login anon" in locked["error"], locked
        _set_liveness("anon", {"kind": "server_json", "path": "/opt/app/server.json"})
        app = json.loads(_make_tool_handler("anon", "locked", 10.0)({}))
        assert app.get("needs_reauth") is True and "restart the app" in app["error"], app
        assert "hermes mcp login" not in app["error"], app
    finally:
        _clear_liveness("anon")
        _drop_server("anon")


def test_tools_call_401_recovered_by_the_oauth_flow_is_not_retried_as_auth_failure(monkeypatch, tmp_path):
    """The OAuth flow answers a 401 by refreshing and resending the SAME request. When that resent request
    then fails with a 500, the call must stay a plain failure: an auth retry would run a write tool twice."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR
    from tools.mcp import connection as _core
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests

    reset_manager_for_tests()
    httpx = _core.sdk_httpx()
    ran = []

    class _RefreshingAuth(httpx.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = "Bearer stale"
            response = yield request
            if response.status_code == 401:
                request.headers["Authorization"] = "Bearer fresh"
                yield request

    def _server(req):
        if req.headers["Authorization"] != "Bearer fresh":
            return httpx.Response(401, request=req)
        ran.append(json.loads(req.content)["id"])  # the tool ran, then the server failed the response
        return httpx.Response(500, request=req)

    async def _call_tool(name, arguments=None, **kw):
        await _post_tools_call(server, len(ran) + 1, name, _server, auth=_RefreshingAuth())
        raise MCPError(INTERNAL_ERROR, "Server returned an error response")

    server = _http_server("oauthsrv", _call_tool, auth_type="oauth")

    async def _h401(name, token=None):
        return True  # the token was just refreshed: recovery looks viable
    monkeypatch.setattr(get_manager(), "handle_401", _h401)
    try:
        result = json.loads(_make_tool_handler("oauthsrv", "write_file", 10.0)({}))
        assert ran == [1], f"the write tool ran {len(ran)} times"
        assert "needs_reauth" not in result and "Server returned an error response" in result["error"], result
    finally:
        _drop_server("oauthsrv")
