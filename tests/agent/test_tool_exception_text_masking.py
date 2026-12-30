"""What the agent loop builds from an exception shows its text without the credentials it quotes.

``tests/test_sanitize_tool_error.py`` covers exceptions the tool registry catches itself.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.turn_failure_copy import exit_reason_failure, short_detail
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


def _outer_error(error, *, messages=None, max_iterations=9):
    printed = []
    agent = SimpleNamespace(
        suppress_status_output=False, max_iterations=max_iterations, session_id="s1",
        _safe_print=lambda text, **_kw: printed.append(text), _persist_session=lambda *_a: None)
    verdict = handle_outer_loop_error(
        agent, e=error, _outer_error_count=0, api_call_count=1, messages=[] if messages is None else messages,
        conversation_history=None, _turn_exit_reason="unknown", failed=False, final_response=None)
    return verdict, printed


def test_an_error_that_leaves_tool_calls_unanswered():
    call = {"id": "call-0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    messages = [{"role": "assistant", "content": "", "tool_calls": [call]}]
    _outer_error(ERROR, messages=messages)
    _assert_masked(messages[1:], 1)


def _local_error(text):
    """An error whose traceback runs through a local processing module."""
    scope = {"__name__": "session_rules.turns"}
    exec("def fail(text):\n    raise RuntimeError(text)", scope)
    try:
        scope["fail"](text)
    except RuntimeError as exc:
        return exc


@pytest.mark.parametrize("error, options, exit_reason", [
    (RuntimeError(str(ERROR)), {"max_iterations": 1}, "repeated_outer_errors("),
    (RuntimeError(str(ERROR)), {"max_iterations": 2}, "error_near_max_iterations("),
    (_local_error(str(ERROR)), {}, "local_processing_error("),
])
def test_an_error_that_ends_the_turn(error, options, exit_reason):
    verdict, printed = _outer_error(error, **options)
    assert verdict.action == "break"
    assert verdict._turn_exit_reason.startswith(exit_reason)
    assert exit_reason_failure(verdict._turn_exit_reason).reason == "loop_error"
    assert "see the billing page" in verdict.final_response
    assert "see the billing page" in printed[0]
    for text in (verdict.final_response, verdict._turn_exit_reason, *printed):
        assert KEY[:9] not in text


def test_the_exit_reason_does_not_keep_the_start_of_a_key():
    verdict, _ = _outer_error(RuntimeError("x" * 30 + " " + KEY), max_iterations=1)
    assert KEY[:9] not in verdict._turn_exit_reason


def test_an_error_while_the_interpreter_shuts_down():
    verdict, printed = _outer_error(RuntimeError(f"cannot schedule new futures after interpreter shutdown: {ERROR}"))
    assert verdict._turn_exit_reason == "interpreter_shutdown"
    assert "see the billing page" in printed[0]
    assert KEY[:9] not in printed[0]


def test_the_details_line_of_a_failed_turn():
    assert short_detail(RuntimeError("")) == "RuntimeError"
    assert "see the billing page" in short_detail(ERROR)
    for pad in range(150, 200, 7):
        assert KEY[:9] not in short_detail(RuntimeError("x" * pad + " " + KEY))
