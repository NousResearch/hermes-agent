"""Local deferred tools retain the live agent path; batches must not bypass it."""

import json
import threading
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("mixed", [False, True])
def test_local_batches_rejected_before_any_entry_executes(monkeypatch, mixed):
    from tools import calls as call_path
    from tools import schemas as tool_schemas
    from tools.deferral import resolve_underlying_call
    from tools.connectors.gateway import bridge, config
    from tools.registry import invalidate_check_fn_cache

    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    invalidate_check_fn_cache()
    calls = [
        {"name": "session_search", "arguments": {}},
        {"name": "connectors__gmail__SEND_EMAIL" if mixed else "todo_list", "arguments": {}},
    ]
    name, _args, error = resolve_underlying_call({"calls": calls})
    assert name is None and "exactly one entry" in error
    invoked = []
    monkeypatch.setattr(tool_schemas.registry, "dispatch", lambda *a, **kw: invoked.append(a))
    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: invoked.append("gateway"))
    result = json.loads(call_path.handle_function_call(
        "tool_call", {"calls": calls}, enabled_toolsets=["connections", "session_search", "todo"]))
    assert "exactly one entry" in result["error"]
    assert invoked == []


@pytest.mark.parametrize("flatten_probe", [False, True])
def test_single_local_unwrap_keeps_session_db_todo_store_and_card_channel(tmp_path, flatten_probe, monkeypatch):
    from agent.tool_executor import _unwrap_tool_search_call
    from agent.agent_runtime_helpers import invoke_tool
    from persistence_assembly import open_persistence, profile_scope
    from tests.connect_card import Person, skip
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tools.todo_tool import TodoStore

    from gateway.session_context import reset_session_vars, set_session_vars

    # A desktop session: the MCP card exists only there.
    monkeypatch.setattr("tools.connectors.mcp._configured_names", lambda: ["linear"])
    set_session_vars(source="desktop", session_key="current-session", session_id="current-session")

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "past-session", "cli")
    seed_messages(db, "past-session", {"role": "user", "content": "live-db-proof"})
    person = Person(skip("linear"))
    agent = SimpleNamespace(
        enabled_toolsets=["todo", "session_search", "connections"], disabled_toolsets=[],
        session_id="current-session", _todo_store=TodoStore(), _memory_manager=None,
        _get_session_db_for_recall=lambda: db, persistence=db, card_channel=person,
    )
    calls = [
        {"name": "session_search", "arguments": {"session_id": "past-session"}},
        {"name": "todo_list", "arguments": {"todos": [{"id": "a", "content": "live-store-proof", "status": "pending"}]}},
        {"name": "manage_connections", "arguments": {
            "action": "enable", "connectors": [{"name": "linear", "mcp": True}]}},
    ]
    results = []
    try:
        for entry in calls:
            if entry["name"] == "manage_connections":
                # Not deferrable, so it reaches invoke_tool directly and must find the agent's card channel.
                name, args, error = entry["name"], entry["arguments"], None
            else:
                name, args, error = _unwrap_tool_search_call(
                    agent, "tool_call", {"calls": [entry]}, flatten_probe=flatten_probe)
            assert name == entry["name"] and error is None
            results.append(json.loads(invoke_tool(
                agent, name, args, "task", tool_call_id="call", pre_tool_block_checked=True)))
        assert "live-db-proof" in json.dumps(results[0])
        assert agent._todo_store.read()[0]["content"] == "live-store-proof"
        assert results[2]["targets"][0] == {
            "name": "linear", "kind": "mcp", "action": "enable", "state": "skipped"}
        assert (person.shown[0]["tool_call_id"], person.first["targets"][0]["name"]) == ("call", "linear")
    finally:
        db.close()
        reset_session_vars()


def test_dispatch_connector_batch_guard_echoes_first_entry(monkeypatch):
    """Direct call: the dispatcher's own local-entry guard (unreachable via tool_call, which
    partitions first) must reject with the echoed retry shape before any entry runs."""
    from tools import calls as call_path
    from tools.connectors.dispatch import dispatch_connector_batch
    from tools.context import CallIds

    invoked = []
    monkeypatch.setattr(call_path, "handle_function_call", lambda *a, **kw: invoked.append(a))
    calls = [{"name": "session_search", "arguments": {"query": "alpha"}},
             {"name": "connectors__gmail__SEND_EMAIL", "arguments": {}}]
    result = json.loads(dispatch_connector_batch(
        calls, CallIds(), user_task=None, enabled_tools=None,
        middleware_trace=[], enabled_toolsets=None, disabled_toolsets=None))
    assert 'Retry with only: {"calls":[{"name":"session_search","arguments":{"query":"alpha"}}]}' in result["error"]
    assert invoked == []
