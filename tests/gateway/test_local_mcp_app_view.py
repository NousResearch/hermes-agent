"""MCP Apps on the Desktop's canonical (gateway-owned) chat: a real executor call through the MCP
handler inside a gateway turn puts the view on ``tool.complete``, and the session authority serves
``mcp.app.*`` for that session only.

The Desktop's local chat is a ``Platform.LOCAL`` gateway turn (``TurnRunner``): its ``tool.complete``
comes from ``combined_tool_complete_callback`` and its ``mcp.app.*`` requests reach
``AuthorityConnection.dispatch``, not the legacy ``tui_gateway`` session table."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from approval import gate
from gateway.config import Platform, StreamingConfig
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_context import session_is_messaging_surface
from gateway.session_events import SessionEvents
from gateway.session_llm_oneshot import DeferredReply
from gateway.session_local import LocalSessionAdapter
from gateway.session_mcp_apps import McpAppRefusal
from gateway.session_mutations import retire_live_sessions
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_local_closed_retirement import _close, _create, _owner
from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tests.tools.mcp.test_mcp_app_host import _open
from tests.waiting import async_wait_until
from tools.mcp import app_host
from tools.mcp.manager import discover_mcp_tools
from tui_gateway.contracts.events import McpAppViewRef

ROUTE = "agent:main:local:dm:local-mcp-app"
TOOL = "mcp__fake__show_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _authority(live):
    authority = object.__new__(SessionAuthority)
    authority.epoch = 1
    authority.profile_id = "p"
    authority.sessions = {"sid": live}
    authority.executing = {}
    authority.adopt_agent = lambda *a, **k: None
    authority._publish_pending = lambda ref: None
    authority._api_observers = {}
    authority.authorize = lambda actor, ref, capability: authority.__dict__.setdefault("caps", []).append(capability)
    return authority


def _run_turn_calling_the_ui_tool():
    """One local gateway turn whose agent dispatches the UI tool through ``tools.calls`` (the
    registry path ``agent.tool_executor`` takes), exactly as a model's tool call does."""
    frames: list[tuple[str, dict]] = []

    class _UiToolAgent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            from tools import calls

            self.tool_start_callback("call_1", TOOL, {"item_id": "abc"})
            result = calls.handle_function_call(TOOL, {"item_id": "abc"}, "task-1", tool_call_id="call_1",
                                                session_id="sid")
            self.tool_complete_callback("call_1", TOOL, {"item_id": "abc"}, result)
            return {"final_response": "shown", "messages": [], "api_calls": 2, "completed": True}

    stream = SessionEvents()
    stream.observers.add(lambda frame: frames.append((frame["params"]["type"], frame["params"]["payload"])))
    source = SessionSource(platform=Platform.LOCAL, chat_id="sid", user_id="u", chat_type="dm")
    live = LiveSession(source, ROUTE)
    live.event_stream = stream
    live.tool_progress_mode = None
    authority = _authority(live)
    row = {"admission_id": "adm-1", "request_id": "req-1", "generation": 1, "payload": {"text": "show it"}}
    authority._stamp_claim(SimpleNamespace(session_id="sid"), live, row)
    runner = _gateway_runner()
    runner.config = SimpleNamespace(streaming=StreamingConfig(enabled=False))
    local_adapter = LocalSessionAdapter(authority)
    runner._delivery_adapter_for = lambda _src: local_adapter
    runner._build_stream_consumer_config = lambda *_a, **_k: (SimpleNamespace(enabled=False), None)
    ctx = TurnContext(source=source, message="show it", history=[], session_id="sid", session_key=ROUTE,
                      user_config={}, AIAgent=_UiToolAgent, resolve_display_setting=lambda *_a, **_k: False,
                      _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    token = execution_result.set({})
    try:
        turn = TurnRunner(runner, ctx)
        turn._approval_owner = (authority, "sid", 1)
        turn._schedule = lambda coro, _msg: coro.close()
        turn.run_sync()
    finally:
        execution_result.reset(token)
    return frames, authority


def _connection(authority):
    return SimpleNamespace(authority=authority, actor=SimpleNamespace(profile_id="p"))


def _call(authority, method, session_id, params):
    from gateway.session_mcp_apps import handlers

    ref = SimpleNamespace(profile_id="p", session_id=session_id)
    result = asyncio.run(handlers(_connection(authority))[method](ref, {"session_id": session_id, **params}))
    return result.work() if isinstance(result, DeferredReply) else result


def test_gateway_turn_tool_complete_carries_the_view_and_the_authority_serves_it(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"fake": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        frames, authority = _run_turn_calling_the_ui_tool()

        complete = [p for kind, p in frames if kind == "tool.complete"]
        assert len(complete) == 1 and srv.faults.call_counts.get("show_item") == 1
        ref = complete[0].get("mcp_app")
        assert ref is not None, "the gateway turn's tool.complete must carry the call's MCP App view"
        assert ref["resource_uri"] == "ui://fake/item.html" and len(ref["view_token"]) >= 40
        McpAppViewRef.model_validate(ref)  # the declared tool.complete field the Desktop reads

        view = _call(authority, "mcp.app.view", "sid", {"view_token": ref["view_token"]})
        assert view["status"] == "result" and "fake item view" in view["html"]
        assert view["arguments"] == {"item_id": "abc"} and "abc" in json.dumps(view["result"])
        assert "session:read" in authority.caps

        # The token is the capability: a forged one, or the right one on another session, reaches nothing.
        with pytest.raises(AuthorityRefusal):
            _call(authority, "mcp.app.view", "sid", {"view_token": "x" * 43})
        other = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id="sid2", user_id="u", chat_type="dm"),
                            "agent:main:local:dm:other")
        authority.sessions["sid2"] = other
        with pytest.raises(AuthorityRefusal):
            _call(authority, "mcp.app.view", "sid2", {"view_token": ref["view_token"]})
        # Only ui:// resources of the call's own server.
        with pytest.raises(AuthorityRefusal):
            _call(authority, "mcp.app.read_resource", "sid", {"view_token": ref["view_token"], "uri": "doc://status"})


def test_app_write_asks_only_the_owning_gateway_session(hermes_home, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    stdin = Mock(return_value="deny")
    monkeypatch.setattr("builtins.input", stdin)
    prompts = []

    def approve(prompt):
        prompts.append((prompt["command"], session_is_messaging_surface()))
        gate.resolve_gateway_approval(ROUTE, "once", request_id=prompt["request_id"])

    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"fake": {"url": srv.url, "trust": "untrusted"}}})
        discover_mcp_tools()
        gate.approve_session(ROUTE, "mcp:fake/show_item")
        try:
            frames, authority = _run_turn_calling_the_ui_tool()
        finally:
            gate.clear_session(ROUTE)
        view = next(p["mcp_app"] for kind, p in frames if kind == "tool.complete")
        params = {"view_token": view["view_token"], "name": "write_item", "arguments": {"item_id": "abc"}}

        # Without a turn nobody can answer, even if the daemon has a terminal.
        with pytest.raises(McpAppRefusal) as denied:
            _call(authority, "mcp.app.call_tool", "sid", params)
        assert denied.value.wire_code == 5034
        stdin.assert_not_called()
        assert srv.faults.call_counts.get("write_item", 0) == 0

        gate.register_gateway_notify(ROUTE, approve)
        try:
            _call(authority, "mcp.app.call_tool", "sid", params)
            assert len(prompts) == 1 and "write_item" in prompts[0][0] and not prompts[0][1]
            # Even a registered callback cannot answer for an unattended platform.
            authority.sessions["sid"].source = SessionSource(platform=Platform.WEBHOOK, chat_id="sid")
            with pytest.raises(McpAppRefusal):
                _call(authority, "mcp.app.call_tool", "sid", params)
        finally:
            gate.unregister_gateway_notify(ROUTE)
        assert len(prompts) == 1 and srv.faults.call_counts["write_item"] == 1
        stdin.assert_not_called()


def test_app_view_follows_its_conversation_when_the_route_is_reassigned(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"fake": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        frames, authority = _run_turn_calling_the_ui_tool()
        ref = next(p["mcp_app"] for kind, p in frames if kind == "tool.complete")
        params = {"view_token": ref["view_token"]}
        authority.runner = SimpleNamespace(adapters={})
        source = authority.sessions["sid"].source
        authority.sessions["next"] = LiveSession(source, ROUTE)
        authority.name_lane(ROUTE, "next", source)
        assert authority.sessions["sid"].detached
        assert _call(authority, "mcp.app.view", "sid", params)["arguments"] == {"item_id": "abc"}
        read = _call(authority, "mcp.app.read_resource", "sid", {**params, "uri": ref["resource_uri"]})
        assert "fake item view" in read["contents"][0]["text"]
        _call(authority, "mcp.app.call_tool", "sid", {**params, "name": "write_item", "arguments": {"item_id": "abc"}})
        assert srv.faults.call_counts["write_item"] == 1
        with pytest.raises(McpAppRefusal) as unknown:
            _call(authority, "mcp.app.view", "next", params)
        assert unknown.value.wire_code == 4064


@pytest.mark.asyncio
async def test_retiring_and_deleting_sessions_release_only_their_own_views(tmp_path, monkeypatch):
    _, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        closed, deleted = _create(authority, "closed"), _create(authority, "deleted")
        keys = [authority.sessions[ref.session_id].mcp_view_key for ref in (closed, deleted)]
        server = SimpleNamespace(_tools=[SimpleNamespace(name="show", meta={"ui": {"resourceUri": "ui://srv/show"}})])
        first, second = [_open(key, "call", server) for key in keys]
        for view in (first, second):
            app_host.settle_view(view, {"content": []})
        await _close(authority, closed)
        await async_wait_until(lambda: closed.session_id not in authority.sessions, timeout=10, what="retirement")
        assert app_host.get_view(keys[0], first["token"]) is None
        assert app_host.get_view(keys[1], second["token"]) is second
        retire_live_sessions(authority, [deleted.session_id])
        assert app_host.get_view(keys[1], second["token"]) is None
    finally:
        db.close()
