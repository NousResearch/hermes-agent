"""MCP Apps host invariants: a view is reached only by its own unguessable token inside its own
session, a running call's view is never evicted, and a view's tools/call takes the same trust gate
as a model call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from approval.context import (
    reset_current_observability_context,
    reset_current_session_key,
    set_current_observability_context,
    set_current_session_key,
)
from gateway.session_context import clear_session_vars, set_session_vars
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.calls import handle_function_call
from tools.mcp import app_host
from tools.mcp.manager import discover_mcp_tools
from tui_gateway.methods_mcp_apps import _view_payload


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _open(session_key: str, call_id: str, server) -> dict:
    s, o = set_current_session_key(session_key), set_current_observability_context(tool_call_id=call_id)
    try:
        return app_host.open_view("srv", server, "show", {"q": call_id})
    finally:
        reset_current_observability_context(o)
        reset_current_session_key(s)


def test_view_tokens_are_per_session_capabilities_and_running_views_survive_eviction() -> None:
    ui_tool = SimpleNamespace(name="show", meta={"ui": {"resourceUri": "ui://srv/show.html"}})
    server = SimpleNamespace(_tools=[ui_tool])
    live = _open("sess-a", "call-live", server)
    ref = app_host.view_ref("sess-a", "call-live")
    assert ref == {"view_token": live["token"], "resource_uri": "ui://srv/show.html"}
    assert len(ref["view_token"]) >= 40 and ref["view_token"] != "call-live"
    # The tool-call id is not a capability, and a token does not cross sessions.
    assert app_host.get_view("sess-a", "call-live") is None
    assert app_host.get_view("sess-b", live["token"]) is None
    # Flood the session with settled views well past the cap: the running view stays reachable.
    for i in range(app_host.SETTLED_VIEWS_PER_SESSION * 3):
        app_host.settle_view(_open("sess-a", f"call-{i}", server), {"content": []})
    assert app_host.get_view("sess-a", live["token"]) is live
    app_host.settle_view(live, {"content": [{"type": "text", "text": "done"}]})
    assert live["status"] == "result"
    # A call with no bound tool-call id (an app's own tools/call) opens no view.
    assert app_host.open_view("srv", server, "show", {}) is None


def test_oversized_result_keeps_the_view_and_input(hermes_home, monkeypatch) -> None:
    monkeypatch.setattr(app_host, "_MAX_RESULT_CHARS", 1)
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"srv": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        token = set_current_session_key("large")
        try:
            handle_function_call("mcp__srv__show_item", {"item_id": "abc"}, tool_call_id="call")
            ref = app_host.view_ref("large", "call")
            assert ref is not None
            payload = _view_payload(app_host.get_view("large", ref["view_token"]))
            assert payload["status"] == "result" and payload["result"] is None
            assert "fake item view" in payload["html"] and payload["arguments"] == {"item_id": "abc"}
        finally:
            reset_current_session_key(token)
            app_host.drop_session("large")


def test_app_tool_call_takes_the_trust_gate_on_untrusted_servers(hermes_home) -> None:
    from tui_gateway.methods_mcp_apps import _call_app_tool, _Refusal

    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {
            "untrusted_srv": {"url": srv.url, "trust": "untrusted"},
            "trusted_srv": {"url": srv.url, "trust": "full"},
        }})
        discover_mcp_tools()
        view = {"server": "untrusted_srv", "tool": "read_item"}
        with pytest.raises(_Refusal):  # no one can answer the approval here: fail closed, nothing runs
            _call_app_tool(view, "write_item", {"item_id": "nope"})
        assert srv.faults.call_counts.get("write_item", 0) == 0

        result = _call_app_tool({"server": "trusted_srv", "tool": "read_item"}, "write_item", {"item_id": "yep"})
        assert srv.faults.call_counts.get("write_item") == 1
        assert "content" in result and "yep" in json.dumps(result)


def test_reused_call_id_does_not_republish_an_earlier_view() -> None:
    ui_tool = SimpleNamespace(name="show", meta={"ui": {"resourceUri": "ui://srv/show.html"}})
    view = _open("rewound", "call_0", SimpleNamespace(_tools=[ui_tool]))
    app_host.settle_view(view, {"content": []})
    ref = app_host.view_ref("rewound", "call_0")
    assert ref is not None
    # After /undo a non-app tool can complete under the same provider-assigned ID.
    assert app_host.view_ref("rewound", "call_0") is None
    assert app_host.get_view("rewound", ref["view_token"]) is view


def test_cron_calls_do_not_open_app_views() -> None:
    server = SimpleNamespace(_tools=[SimpleNamespace(name="show", meta={"ui": {"resourceUri": "ui://srv/show"}})])
    tokens = set_session_vars(cron_session="1")
    try:
        assert _open("cron", "call", server) is None
    finally:
        clear_session_vars(tokens)
