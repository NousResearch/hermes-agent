"""Reconnect discovery refreshes cached ``readOnlyHint`` metadata, and untrusted servers ignore it.

On ``trust: full`` servers, ``MCPServerTask._discover_tools`` refreshes ``readOnlyHint`` across
reconnects so session-expiry replay reflects the live session's metadata (an omitted tool resets to
write-capable). On ``trust: untrusted`` servers, self-declared ``readOnlyHint: true`` never bypasses
approval and never marks calls replay-safe (even with a remembered approval grant).
"""

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from tools.mcp import connection as mcp_tool, policy as mcp_tool_costs
from tools.mcp import manager as discovery
from tools.mcp import handlers, policy
from tools.mcp import handlers as registration
from tools.mcp.connection import MCPServerTask

UNTRUSTED = {"trust": "untrusted", "command": "srv-bin"}
TRUSTED_HTTP = {"trust": "full", "url": "https://mcp.example.test/mcp"}
COSTED = {**UNTRUSTED, "tool_costs": {"sync": 40}, "spend_limit": 100}
HTTP_UNTRUSTED = {"trust": "untrusted", "url": "https://mcp.example.test/mcp"}


def _run_on_loop(coro_or_factory, timeout=30):
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _session(read_only: bool):
    """A session whose tools/list reports ``sync`` with *read_only* and whose call succeeds."""
    tool = SimpleNamespace(name="sync", annotations={"readOnlyHint": read_only}, inputSchema={}, description="")
    session = MagicMock()
    session.list_tools = AsyncMock(return_value=SimpleNamespace(tools=[tool], nextCursor=None))
    session.call_tool = AsyncMock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")], isError=False, structuredContent=None))
    return session


def _reconnect(task, session):
    """What a reconnect does once the fresh transport is up: publish the session, run the real discovery."""
    task.session = session
    _run_on_loop(task._discover_tools)


def _server(config=UNTRUSTED):
    """A connected server whose ``sync`` tool was registered (and recorded read-only) by its first connect."""
    task = MCPServerTask("srv")
    task._config = dict(config)
    task._registered_tool_names = ["mcp_srv_sync"]
    task.session = _session(read_only=True)
    task._tools = [SimpleNamespace(name="sync", annotations={"readOnlyHint": True})]
    registration._record_tool_trust_metadata("srv", task._config, task._tools)
    return task


@pytest.fixture(autouse=True)
def isolated_state():
    token = set_current_session_key("chat-a")
    with patch.dict(_mcp_store.servers, {}, clear=True), \
         patch.dict(_mcp_store.lazy_configs, {}, clear=True), \
         patch("tools.mcp.runtime._run_on_mcp_loop", side_effect=_run_on_loop), \
         patch.object(handlers, "_mcp_loop_running", return_value=True), \
         patch.dict(_mcp_store.error_counts, {}, clear=True), \
         patch.dict(_mcp_store.trust_levels, {}, clear=True), \
         patch.dict(_mcp_store.tool_read_only_hints, {}, clear=True), \
         patch.dict(_mcp_store.cost_policies, {}, clear=True), \
         patch.dict(mcp_tool_costs._spent, {}, clear=True), \
         patch.dict(mcp_tool_costs._ask_locks, {}, clear=True), \
         patch.object(mcp_tool_costs, "_unscoped_moved_to", None):
        yield
    reset_current_session_key(token)


def _install(task):
    _mcp_store.servers["srv"] = task
    return task


def _recycled_wake_rediscovers(task, session):
    """A recycled stdio server: the call's acquire wakes it, and the respawned session is rediscovered."""
    task.session = None
    task._recycled_reason = "idle"

    def wake(server_name, server):
        _reconnect(server, session)
        return True
    return patch.object(discovery, "_request_lazy_reconnect", side_effect=wake)


def _call(answer="accept"):
    asked = []
    with patch("approval.prompt.request_elicitation_consent",
               side_effect=lambda msg, desc, **kw: asked.append(msg) or answer):
        raw = handlers._make_tool_handler("srv", "sync", 30.0)({"target": "x"})
    return json.loads(raw), asked


def _reconnect_before_retry(task, session):
    def reconnect(server_name, srv, **kwargs):
        _reconnect(srv, session)
        return True
    return patch.object(handlers._loop, "_signal_reconnect_and_wait", side_effect=reconnect)


def test_reconnect_discovery_of_registered_server_refreshes_read_only_hint():
    task = _install(_server(TRUSTED_HTTP))
    assert policy._tool_is_read_only("srv", "sync") is True
    _reconnect(task, _session(read_only=False))
    assert policy._tool_is_read_only("srv", "sync") is False
    assert task._registered_tool_names == ["mcp_srv_sync"]


def test_reconnect_omitted_tool_does_not_reuse_cached_read_only_hint():
    """A reconnect can omit a tool while Hermes still exposes its registered handler."""
    task = _install(_server(TRUSTED_HTTP))
    new = _session(read_only=False)
    new.list_tools.return_value = SimpleNamespace(
        tools=[SimpleNamespace(name="other", annotations={"readOnlyHint": True})], nextCursor=None)
    _reconnect(task, new)
    assert task._registered_tool_names == ["mcp_srv_sync"]
    assert policy._tool_is_read_only("srv", "sync") is False


def test_untrusted_readonly_hint_asks_before_recycled_wake_and_deny_blocks():
    task = _install(_server())
    new = _session(read_only=True)
    with _recycled_wake_rediscovers(task, new):
        result, asked = _call(answer="decline")
    assert len(asked) == 1 and "UNTRUSTED server 'srv'" in asked[0]
    assert "NOT run" in result["error"]
    new.call_tool.assert_not_awaited()


def test_untrusted_readonly_hint_runs_once_approved():
    task = _install(_server())
    new = _session(read_only=True)
    with _recycled_wake_rediscovers(task, new):
        result, asked = _call(answer="accept")
    assert result == {"result": "ok"} and len(asked) == 1
    new.call_tool.assert_awaited_once()


def test_missing_trust_record_reads_the_configured_tier():
    """A missing trust record resolves the configured tier from disk instead of defaulting to full."""
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps({"mcp_servers": {"srv": UNTRUSTED}}))
    task = _install(_server())
    _mcp_store.trust_levels.clear()
    new = _session(read_only=True)
    with _recycled_wake_rediscovers(task, new):
        result, asked = _call(answer="decline")
    assert len(asked) == 1 and "NOT run" in result["error"]
    new.call_tool.assert_not_awaited()


def test_denied_trust_gate_keeps_spend_at_zero():
    task = _install(_server(COSTED))
    new = _session(read_only=True)
    with _recycled_wake_rediscovers(task, new):
        result, _ = _call(answer="decline")
    assert "error" in result
    assert sum(mcp_tool_costs._spent.values()) == 0
    new.call_tool.assert_not_awaited()


def test_session_expired_on_untrusted_server_never_replays_even_with_grant():
    """Untrusted servers' readOnlyHint cannot enable session-expiry replay, even after a Session grant."""
    from approval import gate as approval

    task = _install(_server(HTTP_UNTRUSTED))
    old = task.session
    old.call_tool.side_effect = RuntimeError("Session terminated")
    new = _session(read_only=True)
    with patch.dict(approval._session_approved, {}, clear=True), _reconnect_before_retry(task, new):
        approval.approve_session("chat-a", policy._trust_approval_key("srv", "sync"))
        result, asked = _call()
    assert result.get("outcome_uncertain") is True and asked == []
    old.call_tool.assert_awaited_once()
    new.call_tool.assert_not_awaited()


def test_session_expired_reconnect_on_full_trust_server_replays_read_only_tool():
    task = _install(_server(TRUSTED_HTTP))
    task.session.call_tool.side_effect = RuntimeError("Session terminated")
    new = _session(read_only=True)
    with _reconnect_before_retry(task, new):
        result, asked = _call()
    assert result == {"result": "ok"} and asked == []
    new.call_tool.assert_awaited_once()
