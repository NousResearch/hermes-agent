"""Tool-call doom-loop breaker: the Nth consecutive identical (tool, args, result) call is refused,
and repeating the refused call ends the turn (``agent.tool_doom_loop_threshold``)."""

import json
from unittest.mock import patch

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController
from tests.agent.test_tool_call_guardrail_runtime import _make_agent, _mock_response, _mock_tool_call

_LS = {"command": "ls /nonexistent-dir"}
_LS_RESULT = json.dumps({"output": "ls: /nonexistent-dir: No such file or directory", "exit_code": 1})


def _run(controller, tool, args, result):
    """One model call: returns the before-call decision; the tool 'runs' only when allowed."""
    decision = controller.before_call(tool, args)
    if decision.allows_execution:
        controller.after_call(tool, args, result)
    return decision


def _poll_result(uptime: int, output: str = "") -> str:
    return json.dumps({"session_id": "proc_1", "status": "running", "pid": 7,
                       "uptime_seconds": uptime, "output_preview": output})


def test_third_identical_terminal_call_is_refused_and_a_fourth_halts():
    c = ToolCallGuardrailController()
    assert [_run(c, "terminal", _LS, _LS_RESULT).action for _ in range(2)] == ["allow", "allow"]
    third = _run(c, "terminal", _LS, _LS_RESULT)
    assert (third.action, third.code, third.count) == ("steer", "tool_doom_loop_steer", 3)
    assert "3rd consecutive identical terminal call" in third.message and "ends the turn" in third.message
    assert c.halt_decision is None
    fourth = _run(c, "terminal", _LS, _LS_RESULT)
    assert (fourth.action, fourth.code) == ("halt", "tool_doom_loop_halt")
    assert c.halt_decision is fourth


def test_unchanged_poll_is_a_loop_even_though_its_clock_moves():
    c = ToolCallGuardrailController()
    args = {"action": "poll", "session_id": "proc_1"}
    assert _run(c, "process_manage", args, _poll_result(1)).allows_execution
    assert _run(c, "process_manage", args, _poll_result(4)).allows_execution
    third = _run(c, "process_manage", args, _poll_result(9))
    assert third.code == "tool_doom_loop_steer" and 'action="wait"' in third.message
    assert _run(c, "process_manage", args, _poll_result(12)).code == "tool_doom_loop_halt"


def test_poll_with_new_output_is_progress():
    c = ToolCallGuardrailController()
    args = {"action": "poll", "session_id": "proc_1"}
    for i in range(6):
        assert _run(c, "process_manage", args, _poll_result(i, output=f"line {i}")).allows_execution


@pytest.mark.parametrize("action", ["wait", "submit", "write"])
def test_blocking_wait_and_stdin_actions_are_exempt(action):
    c = ToolCallGuardrailController()
    args = {"action": action, "session_id": "proc_1", "data": "y"}
    for _ in range(6):
        assert _run(c, "process_manage", args, json.dumps({"status": "timeout"})).allows_execution


def test_distinct_edits_to_the_same_file_never_trip_it():
    c = ToolCallGuardrailController()
    for line in range(8):
        args = {"path": "src/app.py", "old_string": f"x{line}", "new_string": f"y{line}"}
        assert _run(c, "patch", args, json.dumps({"success": True, "diff": "..."})).allows_execution


def test_same_args_with_a_changing_result_or_an_edit_between_reset_the_run():
    c = ToolCallGuardrailController()
    for i in range(5):
        assert _run(c, "terminal", {"command": "date"}, json.dumps({"output": str(i), "exit_code": 0})).allows_execution
    pytest_args = {"command": "pytest -q"}
    red = json.dumps({"output": "1 failed", "exit_code": 1})
    for i in range(6):
        assert _run(c, "terminal", pytest_args, red).allows_execution
        # edit -> re-run is the normal fix loop
        _run(c, "patch", {"path": "a.py", "old_string": "a", "new_string": f"b{i}"}, '{"success": true}')


def test_a_different_call_after_the_refusal_clears_it():
    c = ToolCallGuardrailController()
    for _ in range(3):
        _run(c, "terminal", _LS, _LS_RESULT)
    assert _run(c, "read_file", {"path": "README.md"}, "hello").allows_execution
    for _ in range(2):
        assert _run(c, "terminal", _LS, _LS_RESULT).allows_execution
    assert _run(c, "terminal", _LS, _LS_RESULT).action == "steer"


def test_a_different_call_inside_a_parallel_batch_breaks_the_run():
    """A batch is checked call by call before any of its results is recorded: after two identical
    reads, a batch of [A, B, A] refuses the first A (the 3rd in a row) and runs B and the second A,
    which B made non-consecutive. It never halts on a refusal the model has not seen. (The agent loop
    drops a repeated call inside one response, so this order reaches the controller only from other
    callers; the rule is the issue order either way.)"""
    c = ToolCallGuardrailController()
    a, b = {"path": "a.py"}, {"path": "b.py"}
    for _ in range(2):
        _run(c, "read_file", a, "same")
    decisions = [c.before_call("read_file", args) for args in (a, b, a)]
    assert [d.action for d in decisions] == ["steer", "allow", "allow"]
    for args in (b, a):  # results land after every check, in any order
        c.after_call("read_file", args, "same")
    assert c.halt_decision is None


def test_threshold_zero_disables_and_config_parsing():
    off = ToolCallGuardrailController(ToolCallGuardrailConfig(doom_loop_threshold=0))
    for _ in range(4):
        assert _run(off, "terminal", _LS, _LS_RESULT).allows_execution
    parse = ToolCallGuardrailConfig.from_mapping
    assert parse({}).doom_loop_threshold == 3
    assert parse({}, doom_loop_threshold="junk").doom_loop_threshold == 3
    assert parse({}, doom_loop_threshold=0).doom_loop_threshold == 0
    assert parse({}, doom_loop_threshold=1).doom_loop_threshold == 2
    assert parse({}, doom_loop_threshold=5).doom_loop_threshold == 5


def test_run_conversation_refuses_then_halts_a_repeating_model_without_hanging():
    """A model that re-issues the same failing terminal call forever: two calls run, the third is
    refused with the change-strategy result, the fourth ends the turn with a typed reason."""
    agent = _make_agent("terminal", max_iterations=50, doom_loop_threshold=3)
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="tool_calls",
                       tool_calls=[_mock_tool_call("terminal", json.dumps(_LS), f"c{i}")])
        for i in range(40)
    ]
    with (
        patch("tools.calls.handle_function_call", return_value=_LS_RESULT) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("list it")
    assert dispatch.call_count == 2
    assert result["turn_exit_reason"] == "guardrail_halt"
    assert result["guardrail"]["code"] == "tool_doom_loop_halt"
    assert agent.client.chat.completions.create.call_count == 4
    tool_rows = [m["content"] for m in result["messages"] if m.get("role") == "tool"]
    assert "tool_doom_loop_steer" in tool_rows[2]


@pytest.mark.parametrize("saved, expected", [("0", 0), ("5", 5), ("1", 2)])
def test_saved_threshold_reaches_the_running_breaker(tmp_path, monkeypatch, saved, expected):
    """Through the real config loader: ``agent.tool_doom_loop_threshold`` in config.yaml."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(f"agent:\n  tool_doom_loop_threshold: {saved}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with patch("agent.process_bootstrap.OpenAI"):
        from run_agent import AIAgent
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    assert agent._tool_guardrails.config.doom_loop_threshold == expected
