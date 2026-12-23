"""Todo activity is recorded through the real tool-executor path."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from run_agent import AIAgent
from tools.todo_tool import TODO_SCHEMA


def _tool_call_response(call_id, name, args):
    call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )
    message = SimpleNamespace(content="", tool_calls=[call])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        model="test/model",
        usage=None,
    )


def _final_response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model",
        usage=None,
    )


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    tool_defs = [{"type": "function", "function": TODO_SCHEMA}]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="todo-activity-test",
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test/model",
            max_iterations=6,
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


def test_todo_calls_are_counted_and_logged_at_turn_end(agent, caplog):
    plan = {"todos": [
        {"id": "1", "content": "Read config", "status": "completed"},
        {"id": "2", "content": "Patch parser", "status": "in_progress"},
    ]}
    responses = iter([
        _tool_call_response("c1", "todo_list", plan),
        _final_response("Read the config. Should I patch the parser now?"),
    ])
    agent._interruptible_api_call = lambda _kw: next(responses)

    with (
        patch("hermes_cli.plugins.invoke_hook", return_value=[]),
        caplog.at_level(logging.INFO, logger="agent.todo_activity"),
    ):
        agent.run_conversation("fix the parser")

    activity = agent._todo_activity
    assert activity.todo_calls == 1
    assert activity.todo_writes == 1
    assert "Todo turn summary: open=1 todo_calls=1 todo_writes=1" in caplog.text


def test_a_new_turn_starts_from_zero(agent):
    responses = iter([
        _tool_call_response("c1", "todo_list", {"todos": [{"id": "1", "content": "x", "status": "pending"}]}),
        _final_response("Planned. Do you want me to start?"),
        _final_response("hello"),
    ])
    agent._interruptible_api_call = lambda _kw: next(responses)
    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        agent.run_conversation("plan it")
        assert agent._todo_activity.todo_calls == 1
        agent.run_conversation("hi")
    assert agent._todo_activity.todo_calls == 0
