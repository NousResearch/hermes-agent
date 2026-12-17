"""Calls an execute_code script makes through the sandbox RPC reach the "where it ran" receipt of the
session that owns the cell, marked ``nested`` so they never stand in for a top-level transcript tool row."""

import json

import pytest

from tools import code_execution_rpc
from tools.code_kernel import CellAuthority


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def fake_handle(tool_name, tool_args, task_id=None, **identity):
        return json.dumps({"tool": tool_name, "ok": True})  # offline: no real web call

    def record(session_id, tool_name, backend=None, *, nested=False):
        calls.append((session_id, tool_name, backend, nested))

    from tools import calls as tool_calls
    monkeypatch.setattr(tool_calls, "handle_function_call", fake_handle)
    monkeypatch.setattr("agent.where_ran.note_tool_call", record)
    return calls


def test_per_call_rpc_web_tools_land_on_owning_session_as_nested(recorded):
    dispatch = code_execution_rpc._default_dispatch("task-1", session_id="sess-A", turn_id="turn-1")
    dispatch("web_search", {"query": "x"})
    dispatch("web_extract", {"urls": ["https://example.invalid"]})
    assert recorded == [("sess-A", "web_search", None, True), ("sess-A", "web_extract", None, True)]


def test_persistent_kernel_cells_record_under_their_own_session(recorded):
    cell_a = CellAuthority("task-1", session_id="sess-A", turn_id="turn-A")
    cell_b = CellAuthority("task-1", session_id="sess-B", turn_id="turn-B")
    cell_a.dispatch("web_search", {"query": "a"})
    cell_b.dispatch("web_extract", {"urls": ["https://example.invalid"]})
    cell_a.retire()
    cell_a.dispatch("web_search", {"query": "late"})  # refused: a retired cell runs and records nothing
    assert recorded == [("sess-A", "web_search", None, True), ("sess-B", "web_extract", None, True)]
