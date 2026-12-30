"""A tool result the agent loop builds from an exception shows its text without the credentials it quotes.

``tests/test_sanitize_tool_error.py`` covers exceptions the tool registry catches itself.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.turn_loop_errors import handle_outer_loop_error
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call

agent = _base.agent

KEY = "sk-proj-" + "Zx9Yw8Vu" * 5
ERROR = RuntimeError(f"401 for Authorization: Bearer {KEY}, see the billing page")


@pytest.fixture(autouse=True)
def _redaction_preference_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


def _calls(name, count):
    return _mock_assistant_msg(content="", tool_calls=[
        _mock_tool_call(name=name, arguments=json.dumps({"q": str(i)}), call_id=f"call-{i}") for i in range(count)])


def _assert_masked(messages, count):
    assert [m["role"] for m in messages] == ["tool"] * count
    for message in messages:
        assert "see the billing page" in message["content"]
        assert KEY[:16] not in message["content"]


@pytest.mark.parametrize("run, count", [("_execute_tool_calls_sequential", 1), ("_execute_tool_calls_concurrent", 2)])
def test_a_registry_tool_that_raises(agent, run, count):
    messages = []
    with patch("tools.calls.handle_function_call", side_effect=ERROR):
        getattr(agent, run)(_calls("web_search", count), messages, "task-1")
    _assert_masked(messages, count)


class _RaisingProvider(MemoryProvider):
    name = "raising"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return [{"name": "recall_notes", "description": "", "parameters": {"type": "object", "properties": {}}}]

    def handle_tool_call(self, tool_name, args, **kwargs):
        raise ERROR


def test_a_memory_provider_that_raises():
    manager = MemoryManager()
    manager.add_provider(_RaisingProvider())
    _assert_masked([{"role": "tool", "content": manager.handle_tool_call("recall_notes", {})}], 1)


def test_a_memory_call_that_raises_outside_the_provider(agent):
    agent._memory_manager = MagicMock()
    agent._memory_provider_tool_names = {"recall_notes"}
    agent._memory_manager.has_tool.side_effect = lambda name: name == "recall_notes"
    agent._memory_manager.handle_tool_call.side_effect = ERROR
    messages = []
    agent._execute_tool_calls_sequential(_calls("recall_notes", 1), messages, "task-1")
    _assert_masked(messages, 1)
    assert "Memory tool" in messages[0]["content"]


@pytest.mark.parametrize("run", ["_execute_tool_calls_sequential", "_execute_tool_calls_concurrent"])
def test_a_failing_redactor_still_gives_every_call_a_result(agent, monkeypatch, run):
    def broken(*_args, **_kwargs):
        raise ValueError("broken pattern")

    monkeypatch.setattr("agent.redact.redact_sensitive_text", broken)
    messages = []
    with patch("tools.calls.handle_function_call", side_effect=ERROR):
        getattr(agent, run)(_calls("web_search", 2), messages, "task-1")
    assert [m["role"] for m in messages] == ["tool"] * 2
    assert all("[redaction-unavailable]" in m["content"] for m in messages)


def test_an_error_that_leaves_tool_calls_unanswered():
    call = {"id": "call-0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    messages = [{"role": "assistant", "content": "", "tool_calls": [call]}]
    handle_outer_loop_error(
        SimpleNamespace(suppress_status_output=True, max_iterations=9), e=ERROR, _outer_error_count=0, api_call_count=1,
        messages=messages, conversation_history=None, _turn_exit_reason="unknown", failed=False, final_response=None)
    _assert_masked(messages[1:], 1)
