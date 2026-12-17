"""Calls an execute_code script makes through the sandbox RPC reach the "where it ran" receipt of the
session that owns the cell, marked ``nested`` so they never stand in for a top-level transcript tool row."""

import json
import uuid

import pytest

from agent.where_ran import Verdict, receipt
from tools import code_execution_rpc
from tools.code_kernel import CellAuthority


@pytest.fixture
def sessions(monkeypatch):

    def fake_handle(tool_name, tool_args, task_id=None, **identity):
        return json.dumps({"tool": tool_name, "ok": True})  # offline: no real web call

    from tools import calls as tool_calls
    monkeypatch.setattr(tool_calls, "handle_function_call", fake_handle)
    return uuid.uuid4().hex, uuid.uuid4().hex


def test_per_call_rpc_web_tools_land_on_owning_session_as_nested(sessions):
    dispatch = code_execution_rpc._default_dispatch("task-1", session_id=sessions[0], turn_id="turn-1")
    dispatch("web_search", {"query": "x"})
    dispatch("web_extract", {"urls": ["https://example.invalid"]})
    result = receipt(sessions[0], transcript_tool_calls=1)
    assert result.verdict is Verdict.CLOUD
    assert [step.name for step in result.steps] == ["web_search", "web_extract"]
    assert result.unrecorded_tool_calls == 1  # nested calls cannot account for the outer invocation


def test_persistent_kernel_cells_record_under_their_own_session(sessions):
    cell_a = CellAuthority("task-1", session_id=sessions[0], turn_id="turn-A")
    cell_b = CellAuthority("task-1", session_id=sessions[1], turn_id="turn-B")
    cell_a.dispatch("web_search", {"query": "a"})
    cell_b.dispatch("web_extract", {"urls": ["https://example.invalid"]})
    cell_a.retire()
    cell_a.dispatch("web_search", {"query": "late"})  # refused: a retired cell runs and records nothing
    for sid, name in zip(sessions, ("web_search", "web_extract")):
        assert [(step.name, step.calls) for step in receipt(sid).steps] == [(name, 1)]
