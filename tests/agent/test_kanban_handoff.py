"""A Kanban worker finishes on its own accepted handoff, never on printed tool syntax."""

import json
from unittest.mock import patch

import pytest

from agent.kanban_stop import build_kanban_stop_nudge
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc
from hermes_cli.turn_exit import turn_exit_code
from tests.agent import test_run_agent as harness
from tools import kanban_tools

agent = harness.agent
_mock_plugin_discovery = harness._mock_plugin_discovery


@pytest.fixture
def board(tmp_path, monkeypatch):
    path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(path))
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)
    with kbc.connect_closing(path) as db:
        yield db


def _claim(board, monkeypatch, review=False):
    tid = kb.create_task(board, title="Count stock", assignee="builder")
    task = kb.claim_task(board, tid)
    if review:
        assert kb.request_review(board, tid, summary="18", reviewer="checker", expected_run_id=task.current_run_id)
        task = kb.claim_review_task(board, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock)
    return task


def _call(name, args, call_id):
    call = harness._mock_tool_call(name, json.dumps(args), call_id)
    return harness._mock_response(content="", finish_reason="tool_calls", tool_calls=[call])


def _turn(agent, name, replies, limit, *, handler=None):
    agent._cached_system_prompt = "You are a worker."
    agent._use_prompt_caching = agent.compression_enabled = agent.save_trajectories = False
    agent.max_iterations = limit
    agent.valid_tool_names.add(name)
    agent.tools = harness._make_tool_defs(name)
    agent.client.chat.completions.create.side_effect = replies + [harness._mock_response(content="Extra turn.")]

    def dispatch(tool, args, *rest, **kwargs):
        return getattr(kanban_tools, "_handle_" + tool.removeprefix("kanban_"))(args)

    with (
        patch("tools.calls.handle_function_call", side_effect=handler or dispatch) as dispatched,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("Check the count.")
    return result, dispatched


@pytest.mark.parametrize("name,args,review,status,limit", [
    ("kanban_complete", {"summary": "18"}, False, "done", 5),
    ("kanban_complete", {"result": "Approved, 18."}, True, "done", 1),
    ("kanban_request_review", {"summary": "Check 18."}, False, "review", 1),
    ("kanban_request_changes", {"reason": "Missing evidence."}, True, "ready", 1),
    ("kanban_block", {"reason": "No access."}, False, "blocked", 1),
    ("kanban_schedule", {}, False, "scheduled", 1),
])
def test_native_handoff_ends_turn_even_on_last_call(agent, board, monkeypatch, name, args, review, status, limit):
    task = _claim(board, monkeypatch, review)
    result, dispatched = _turn(agent, name, [_call(name, args, "c1")], limit)
    assert dispatched.call_count == 1
    assert kb.get_task(board, task.id).status == status
    assert kb.get_run(board, task.current_run_id).ended_at is not None
    assert not any(e.kind in {"timed_out", "gave_up"} for e in kb.list_events(board, task.id))
    assert agent.client.chat.completions.create.call_count == 1
    assert result["completed"] and turn_exit_code(result, kanban_worker=True) == 0
    assert result["messages"][-2]["tool_call_id"] == "c1"
    assert result["messages"][-1]["content"] == result["final_response"]
    if args:
        assert result["final_response"] == kb.get_run(board, task.current_run_id).summary


def test_worker_sees_every_handoff_tool_directly(monkeypatch):
    """A deferred handoff is recorded as ``tool_call``, which cannot confirm itself and end the turn."""
    from agent.kanban_stop import _TERMINAL_KANBAN_TOOLS
    from tools.schemas import get_tool_definitions

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_count")
    names = {tool["function"]["name"] for tool in get_tool_definitions(["kanban"])}
    assert set(_TERMINAL_KANBAN_TOOLS) <= names


def test_mixed_batch_keeps_the_follow_up_turn(agent, board, monkeypatch):
    task = _claim(board, monkeypatch)
    batch = [harness._mock_tool_call(name, json.dumps(args), call_id) for name, args, call_id in (
        ("kanban_heartbeat", {}, "c1"), ("kanban_complete", {"summary": "18"}, "c2"))]
    agent.valid_tool_names.add("kanban_heartbeat")
    reply = harness._mock_response(content="", finish_reason="tool_calls", tool_calls=batch)
    result, dispatched = _turn(agent, "kanban_complete", [reply], 5)
    assert dispatched.call_count == 2 and kb.get_task(board, task.id).status == "done"
    assert result["final_response"] == "Extra turn."


def test_pre_dispatch_veto_then_printed_text_requires_a_fresh_native_call(agent, board, monkeypatch):
    task = _claim(board, monkeypatch)
    name = "kanban_complete"
    printed = 'kanban_complete(summary="39")'
    replies = [
        _call(name, {"summary": "216"}, "c1"),
        harness._mock_response(content=printed),
        _call(name, {"summary": "18"}, "c2"),
    ]
    with patch("agent.tool_executor._pre_tool_block", side_effect=[("Invalid count", {}), (None, {"summary": "18"})]):
        result, dispatched = _turn(agent, name, replies, 5)
    assert dispatched.call_count == 1 and dispatched.call_args.args[1] == {"summary": "18"}
    assert kb.get_run(board, task.current_run_id).summary == "18"
    assert agent.client.chat.completions.create.call_count == 3
    assert result["completed"] and result["messages"][-2]["tool_call_id"] == "c2"
    assert printed not in str(result["messages"])
    assert build_kanban_stop_nudge(messages=result["messages"][:3], attempts=2) is None


@pytest.mark.parametrize("content", [
    None, "unknown", '{"error":"timeout"}', '{"ok":false}', '{"ok":true}',
    '{"kanban_dispatch":"vetoed","error":"no proof it did not run"}',
])
def test_no_repetition_after_an_ambiguous_dispatch(monkeypatch, content):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_count")
    name = "kanban_complete"
    call = {"id": "c1", "function": {"name": name, "arguments": "{}"}}
    messages = [{"role": "assistant", "tool_calls": [call]}]
    if content is not None:
        messages.append({"role": "tool", "name": name, "tool_call_id": "c1", "content": content})
    assert build_kanban_stop_nudge(messages=messages) is None


@pytest.mark.parametrize("case", ["open", "wrong_task", "wrong_run", "wrong_lock", "wrong_outcome", "goal"])
def test_a_receipt_alone_cannot_short_circuit_the_turn(agent, board, monkeypatch, case):
    task = _claim(board, monkeypatch)
    name = "kanban_complete"
    if case == "goal":
        monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")
    if case == "wrong_lock":
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "different")

    def dispatch(*args, **kwargs):
        with kbc.connect_closing() as conn:
            if case == "wrong_outcome":
                assert kb.block_task(conn, task.id, reason="Missing input", expected_run_id=task.current_run_id)
            elif case != "open":
                assert kb.complete_task(conn, task.id, summary="18", expected_run_id=task.current_run_id)
        return json.dumps({
            "ok": True,
            "task_id": "other" if case == "wrong_task" else task.id,
            "run_id": 99 if case == "wrong_run" else task.current_run_id,
        })

    result, dispatched = _turn(agent, name, [_call(name, {"summary": "18"}, "c1")], 5, handler=dispatch)
    assert dispatched.call_count == 1
    assert agent.client.chat.completions.create.call_count == 2
    assert result["final_response"] == "Extra turn."
    assert json.loads(result["messages"][-2]["content"])["ok"] is True
    expected = {"wrong_outcome": "blocked", "open": "running"}.get(case, "done")
    assert kb.get_task(board, task.id).status == expected


def test_only_a_matching_pre_dispatch_veto_allows_bounded_correction(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_count")
    name = "kanban_complete"
    call = {"id": "c1", "function": {"name": name, "arguments": "{}"}}
    request = {"role": "assistant", "tool_calls": [call]}
    reply = {"role": "tool", "name": name, "tool_call_id": "c1", "effect_disposition": "none",
             "content": '{"kanban_dispatch":"vetoed","error":"incorrect count"}'}
    assert build_kanban_stop_nudge(messages=[request, reply], attempts=1)
    assert build_kanban_stop_nudge(messages=[request, reply], attempts=2) is None
    assert build_kanban_stop_nudge(messages=[request, dict(reply, tool_call_id="other")]) is None
    assert build_kanban_stop_nudge(messages=[request, dict(reply, effect_disposition="unknown")]) is None
    assert build_kanban_stop_nudge(messages=[dict(request, tool_calls=[call, call]), reply]) is None


@pytest.mark.parametrize("review", [False, True])
def test_successor_claim_before_receipt_cannot_relabel_the_handoff(agent, board, monkeypatch, review):
    task = _claim(board, monkeypatch, review)
    if review:
        action, args, claim = "request_changes", {"reason": "Include the count"}, kb.claim_task
        owner = "builder"
    else:
        action, args, claim = "request_review", {"summary": "18", "reviewer": "checker"}, kb.claim_review_task
        owner = "checker"
        monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda profile: profile == owner)
    original = getattr(kb, action)

    def handoff_and_reclaim(*a, **kw):
        response = original(*a, **kw)
        assert claim(a[0], task.id)
        return response

    monkeypatch.setattr(kb, action, handoff_and_reclaim)
    name = "kanban_" + action
    result, dispatched = _turn(agent, name, [_call(name, args, "c1")], 1)
    successor = kb.get_task(board, task.id)
    assert successor.status == "running" and successor.assignee == owner
    assert successor.current_run_id != task.current_run_id
    assert kb.get_run(board, successor.current_run_id).ended_at is None
    assert not any(e.kind in {"timed_out", "gave_up"} for e in kb.list_events(board, task.id))
    assert result["completed"] and turn_exit_code(result, kanban_worker=True) == 0
    assert dispatched.call_count == agent.client.chat.completions.create.call_count == 1
    assert json.loads(result["messages"][-2]["content"].split("\n\n")[0])["run_id"] == task.current_run_id


def test_unreadable_receipt_at_limit_cannot_charge_a_new_reviewer(agent, board, monkeypatch):
    task = _claim(board, monkeypatch)

    def dispatch(*args, **kwargs):
        with kbc.connect_closing() as conn:
            assert kb.request_review(conn, task.id, summary="18", reviewer="checker",
                                     expected_run_id=task.current_run_id)
            assert kb.claim_review_task(conn, task.id, claimer=task.claim_lock)
        return "unreadable receipt"

    name = "kanban_request_review"
    _, dispatched = _turn(agent, name, [_call(name, {"summary": "18"}, "c1")], 1, handler=dispatch)
    assert dispatched.call_count == 1
    successor = kb.get_task(board, task.id)
    assert successor.status == "running" and successor.assignee == "checker"
    assert successor.current_run_id != task.current_run_id
    assert kb.get_run(board, successor.current_run_id).ended_at is None
    assert not any(e.kind in {"timed_out", "gave_up"} for e in kb.list_events(board, task.id))
