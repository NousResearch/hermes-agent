"""Stop-time todo reminder through the real conversation loop."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from run_agent import AIAgent
from tools.todo_tool import TODO_SCHEMA
import itertools


def _tool_call(call_id, name, args):
    call = SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )
    message = SimpleNamespace(content="", tool_calls=[call])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        model="test/model", usage=None,
    )


def _final(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model", usage=None,
    )


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[{"type": "function", "function": TODO_SCHEMA}]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="todo-reminder-test",
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test/model",
            max_iterations=10,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_db = None
    instance._session_json_enabled = False
    instance.save_trajectories = False
    instance.compression_enabled = False
    instance._cleanup_task_resources = lambda *_a, **_kw: None
    instance._save_trajectory = lambda *_a, **_kw: None
    return instance


PLAN = {"todos": [
    {"id": "1", "content": "Patch parser", "status": "in_progress"},
    {"id": "2", "content": "Run tests", "status": "pending"},
]}


def _run(agent, responses, prompt="fix the parser"):
    seen = []

    def model_call(api_kwargs):
        seen.append([dict(m) for m in api_kwargs.get("messages", [])])
        return next(responses)

    agent._interruptible_api_call = model_call
    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        result = agent.run_conversation(prompt)
    return result, seen


def test_open_items_hold_the_turn_once_then_it_finishes(agent):
    responses = iter([
        _tool_call("c1", "todo_list", PLAN),
        _final("Patched the parser."),  # stops with 2 open items
        _tool_call("c2", "todo_list", {"op": "done", "task": ["1", "2"]}),
        _final("Patched the parser and the tests pass."),
    ])
    result, seen = _run(agent, responses)

    assert result["final_response"] == "Patched the parser and the tests pass."
    # The model saw the reminder on its third call...
    third_call = seen[2]
    assert third_call[-1]["role"] == "user"
    assert "2 open item(s)" in third_call[-1]["content"]
    # ...but the reminder is scaffolding: it never reaches the transcript.
    assert not any(m.get("_todo_reminder_synthetic") for m in result["messages"])
    assert all("open item(s) on your todo list" not in str(m.get("content")) for m in result["messages"])
    # The held reply is real and stays.
    assert any(m.get("content") == "Patched the parser." for m in result["messages"])


def test_the_next_turn_replays_a_clean_alternating_history(agent):
    responses = iter([
        _tool_call("c1", "todo_list", PLAN),
        _final("Patched the parser."),
        _tool_call("c2", "todo_list", {"op": "done", "task": ["1", "2"]}),
        _final("All done."),
        _final("You're welcome."),
    ])
    result, _ = _run(agent, responses)
    replay = []

    def model_call(api_kwargs):
        replay.append(api_kwargs["messages"])
        return next(responses)

    agent._interruptible_api_call = model_call
    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        agent.run_conversation("thanks", conversation_history=result["messages"])

    sent = replay[0]
    roles = [m["role"] for m in sent]
    assert all(a != b or a == "tool" for a, b in itertools.pairwise(roles)), roles
    assert all("open item(s)" not in str(m.get("content")) for m in sent)


def test_a_question_to_the_user_ends_the_turn(agent):
    responses = iter([
        _tool_call("c1", "todo_list", PLAN),
        _final("Two ways to fix it. Which one do you want?"),
    ])
    result, seen = _run(agent, responses)
    assert result["final_response"] == "Two ways to fix it. Which one do you want?"
    assert len(seen) == 2


def test_disabled_in_config(agent):
    from agent.todo_reminders import TodoReminderSettings

    agent._todo_reminder_settings = TodoReminderSettings(reminders=False)
    responses = iter([_tool_call("c1", "todo_list", PLAN), _final("Patched.")])
    result, seen = _run(agent, responses)
    assert result["final_response"] == "Patched."
    assert len(seen) == 2


def test_budget_exhaustion_keeps_the_held_reply(agent):
    agent.max_iterations = 2
    agent.iteration_budget.max_total = 2
    responses = iter([_tool_call("c1", "todo_list", PLAN), _final("Patched the parser.")])
    result, _ = _run(agent, responses)
    assert result["final_response"] == "Patched the parser."


def test_mid_run_nudge_reaches_the_model_on_a_tool_result(agent, monkeypatch):
    """Twelve state-changing calls without a list update add one line to a tool result."""
    import agent.todo_reminders as tr

    monkeypatch.setattr(tr, "MID_RUN_NUDGE_THRESHOLD", 2)
    from tools.registry import registry

    calls = []
    real = registry.dispatch

    def fake_dispatch(name, args, **kw):
        if name == "terminal":
            calls.append(args)
            return json.dumps({"output": "ok", "exit_code": 0})
        return real(name, args, **kw)

    monkeypatch.setattr(registry, "dispatch", fake_dispatch)
    agent.valid_tool_names = set(agent.valid_tool_names) | {"terminal"}
    responses = iter([
        _tool_call("c1", "todo_list", PLAN),
        _tool_call("c2", "terminal", {"command": "make a"}),
        _tool_call("c3", "terminal", {"command": "make b"}),
        _tool_call("c4", "todo_list", {"op": "done", "task": ["1", "2"]}),
        _final("Done."),
    ])
    _result, seen = _run(agent, responses)
    nudged = [m for m in seen[3] if m.get("role") == "tool" and "[Todo:" in str(m.get("content"))]
    assert len(calls) == 2
    assert len(nudged) == 1
    assert "2 items are still open" in nudged[0]["content"]


def test_eager_note_rides_the_api_copy_of_the_first_message_only(agent):
    from agent.todo_reminders import EAGER_PLAN_NOTE, TodoReminderSettings

    agent._todo_reminder_settings = TodoReminderSettings(eager="suggest")
    responses = iter([_final("On it. Should I start with the parser?"), _final("ok")])
    result, seen = _run(agent, responses, prompt="Refactor the parser and add tests")
    first_user = [m for m in seen[0] if m["role"] == "user"][-1]
    assert EAGER_PLAN_NOTE in first_user["content"]
    stored_user = next(m for m in result["messages"] if m["role"] == "user")
    assert EAGER_PLAN_NOTE not in stored_user["content"]

    # Second turn: no new note; the first message replays its exact bytes.
    replay = []

    def model_call(kw):
        replay.append(kw["messages"])
        return next(responses)

    agent._interruptible_api_call = model_call
    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        agent.run_conversation("yes", conversation_history=result["messages"])
    users = [m for m in replay[0] if m["role"] == "user"]
    assert users[0]["content"] == first_user["content"]
    assert EAGER_PLAN_NOTE not in users[-1]["content"]
