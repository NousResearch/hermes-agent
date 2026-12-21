"""Per-turn todo activity counters (agent/todo_activity.py)."""

import json
import logging
from types import SimpleNamespace

from agent.todo_activity import (
    TodoTurnActivity,
    get_activity,
    is_todo_write,
    log_turn_summary,
    open_items,
    record_tool_result,
)
from tools.todo_tool import TodoStore, todo_tool


def _agent_with_store(items=None):
    store = TodoStore()
    if items:
        store.write(items)
    return SimpleNamespace(_todo_store=store, session_id="s1")


def test_state_changes_since_todo_resets_on_a_todo_write():
    activity = TodoTurnActivity()
    for _ in range(3):
        activity.record("terminal", {"command": "make"}, is_error=False)
    activity.record("patch", {"path": "a.py"}, is_error=False)
    assert activity.state_changes == activity.state_changes_since_todo == 4

    activity.record("todo_list", {"todos": [{"id": "1", "content": "x", "status": "completed"}], "merge": True}, False)
    assert activity.state_changes_since_todo == 0
    # The turn total keeps counting across todo writes.
    assert activity.state_changes == 4
    assert activity.todo_writes == 1


def test_a_todo_read_does_not_reset_the_runway():
    activity = TodoTurnActivity()
    activity.record("write_file", {"path": "a"}, is_error=False)
    activity.record("todo_list", {}, is_error=False)
    assert activity.todo_calls == 1
    assert activity.todo_writes == 0
    assert activity.state_changes_since_todo == 1


def test_errors_and_read_only_tools_are_not_state_changes():
    activity = TodoTurnActivity()
    activity.record("terminal", {"command": "false"}, is_error=True)
    activity.record("read_file", {"path": "a"}, is_error=False)
    activity.record("web_search", {"query": "x"}, is_error=False)
    assert activity.state_changes == 0
    # ...but any non-todo call is tool progress for the reminder guard.
    assert activity.tool_progress_since_reminder is True


def test_is_todo_write_matches_the_tool_contract():
    assert is_todo_write({"todos": []}) is True  # clearing the list is a write
    assert is_todo_write({}) is False
    assert is_todo_write(None) is False
    assert is_todo_write({"op": "view"}) is False
    assert is_todo_write({"op": "done", "task": "x"}) is True


def test_record_tool_result_treats_an_error_payload_as_an_error():
    agent = _agent_with_store()
    store = agent._todo_store
    bad = todo_tool(todos="not json", store=store)
    record_tool_result(agent, "todo_list", {"todos": "not json"}, bad, is_error=False)
    assert get_activity(agent).todo_calls == 1
    assert get_activity(agent).todo_writes == 0


def test_open_items_lists_pending_and_in_progress_in_order():
    agent = _agent_with_store([
        {"id": "1", "content": "a", "status": "completed"},
        {"id": "2", "content": "b", "status": "in_progress"},
        {"id": "3", "content": "c", "status": "pending"},
        {"id": "4", "content": "d", "status": "cancelled"},
    ])
    assert [i["id"] for i in open_items(agent._todo_store)] == ["2", "3"]
    assert open_items(None) == []


def test_turn_summary_is_silent_for_turns_without_a_list(caplog):
    agent = _agent_with_store()
    with caplog.at_level(logging.INFO, logger="agent.todo_activity"):
        log_turn_summary(agent)
    assert "Todo turn summary" not in caplog.text


def test_turn_summary_reports_open_items_and_counts(caplog):
    agent = _agent_with_store([{"id": "1", "content": "a", "status": "pending"}])
    result = todo_tool(store=agent._todo_store)
    record_tool_result(agent, "todo_list", {}, result, is_error=False)
    record_tool_result(agent, "terminal", {"command": "ls"}, json.dumps({"output": ""}), is_error=False)
    with caplog.at_level(logging.INFO, logger="agent.todo_activity"):
        log_turn_summary(agent)
    assert "open=1 todo_calls=1 todo_writes=0 state_changes=1" in caplog.text
