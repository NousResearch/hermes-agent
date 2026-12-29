"""A call that policy refuses before dispatch is counted by the tool-loop guardrail.

Regression for #96579: a plugin ``pre_tool_call`` block, a hosted-scope refusal or a
pruned-argument block came back as a blocked result, and blocked results were never observed,
so a model resending a refused call was never warned, steered or (on unattended platforms)
stopped: the turn ran to the iteration budget.

Refusals are counted with the failure thresholds and by the same rules as failing calls
(#96247): an identical refusal warns, then steers and never ends the turn; one tool refused
with distinct arguments halts where hard stops are on. They are counted apart from executions,
so a call that policy later allows still runs.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController
from tests.agent.test_tool_call_guardrail_runtime import _make_agent, _mock_response, _mock_tool_call

_REFUSAL = "plugin policy: this call is not allowed"


def _refuse_every_call():
    return patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=(_REFUSAL, None))


def _run_refused_turn(agent, tool: str, calls: list[dict]):
    """One turn in which the model sends ``calls`` one per round, then answers; every call is refused."""
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="tool_calls",
                       tool_calls=[_mock_tool_call(tool, json.dumps(args), f"c{i}")])
        for i, args in enumerate(calls)
    ] + [_mock_response(content="MODEL-ANSWERED", finish_reason="stop")]
    with (
        _refuse_every_call(),
        patch("tools.calls.handle_function_call", return_value="SHOULD_NOT_RUN") as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        out = agent.run_conversation("go")
    dispatch.assert_not_called()
    return out, [m["content"] for m in out["messages"] if m.get("role") == "tool"]


@pytest.mark.parametrize("platform, halts", [("telegram", True), ("cron", True), ("cli", False), ("desktop", False)])
def test_one_tool_refused_with_distinct_arguments_halts_only_where_hard_stops_are_on(platform, halts):
    """``terminal`` is failure-tolerant for red commands, but a refused command ran nothing."""
    agent = _make_agent("terminal", platform=platform, max_iterations=20)

    out, contents = _run_refused_turn(agent, "terminal", [{"command": f"attempt-{i}"} for i in range(10)])

    assert all(_REFUSAL in content for content in contents)
    assert "same_tool_failure_warning; count=3" in contents[2]
    if halts:
        assert out["turn_exit_reason"] == "guardrail_halt"
        assert len(contents) == 8 and "same_tool_failure_halt; count=8" in contents[7]
        assert out["guardrail"]["code"] == "same_tool_failure_halt"
        assert "terminal 8 times" in out["final_response"]
    else:
        assert out["final_response"] == "MODEL-ANSWERED", out.get("guardrail")
        assert len(contents) == 10 and "same_tool_failure_warning; count=10" in contents[9]


@pytest.mark.parametrize("platform", ["telegram", "cli"])
def test_an_identical_refused_call_is_warned_then_steered_and_never_ends_the_turn(platform):
    agent = _make_agent("web_search", platform=platform, max_iterations=20)

    out, contents = _run_refused_turn(agent, "web_search", [{"query": "same"}] * 9)

    assert out["final_response"] == "MODEL-ANSWERED", out.get("guardrail")
    assert _REFUSAL in contents[0] and "Tool loop" not in contents[0]
    assert "Tool loop warning: repeated_exact_failure_warning; count=2" in contents[1]
    assert "Tool loop steer: repeated_exact_failure_steer; count=5" in contents[4]
    assert "attempt 9 of the exact same web_search call" in contents[8]


@pytest.mark.parametrize("executor", ["sequential", "concurrent"])
def test_refusals_in_one_batch_are_counted_in_call_order(executor):
    agent = _make_agent("web_search")
    calls = [_mock_tool_call("web_search", json.dumps({"query": "same"}), f"c{i}") for i in range(3)]
    messages: list = []

    with _refuse_every_call(), patch("tools.calls.handle_function_call") as dispatch:
        getattr(agent, f"_execute_tool_calls_{executor}")(SimpleNamespace(content="", tool_calls=calls), messages, "task-1")

    dispatch.assert_not_called()
    assert [m["tool_call_id"] for m in messages] == ["c0", "c1", "c2"]
    assert "Tool loop" not in messages[0]["content"]
    assert "repeated_exact_failure_warning; count=2" in messages[1]["content"]
    assert "repeated_exact_failure_warning; count=3" in messages[2]["content"]


def test_a_call_policy_later_allows_runs_and_clears_the_refusals():
    """Refusals are not execution failures: with ``exact_failure: 2`` two refusals would otherwise
    make the guardrail refuse the third, allowed attempt without running it."""
    config = {"tool_loop_guardrails": {"hard_stop_after": {"exact_failure": 2}}}
    agent = _make_agent("web_search", config=config)
    args = {"query": "same"}
    messages: list = []

    with (
        patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks",
              side_effect=[(_REFUSAL, None), (_REFUSAL, None), (None, None), (_REFUSAL, None)]),
        patch("tools.calls.handle_function_call", return_value=json.dumps({"results": ["hit"]})) as dispatch,
    ):
        for i in range(4):
            call = _mock_tool_call("web_search", json.dumps(args), f"c{i}")
            agent._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=[call]), messages, "task-1")

    dispatch.assert_called_once()
    assert "repeated_exact_failure_steer; count=2" in messages[1]["content"]
    assert '"hit"' in messages[2]["content"]
    assert _REFUSAL in messages[3]["content"] and "Tool loop" not in messages[3]["content"]  # counted from one again
    assert agent._tool_guardrail_halt_decision is None


def test_refusals_and_executions_are_counted_apart():
    guard = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True, same_tool_failure_halt_after=3))

    # Distinct red commands are diagnosis and never halt; refusals do not add to them.
    for i in range(5):
        assert not guard.after_call("terminal", {"command": f"red-{i}"}, '{"exit_code": 1}', failed=True).should_halt
    assert guard.after_refusal("terminal", {"command": "refused-0"}).action == "allow"
    assert guard.after_refusal("terminal", {"command": "refused-1"}).action == "allow"
    # Nor do refusals make the guardrail refuse a call that has never run.
    assert guard.before_call("terminal", {"command": "refused-0"}).action == "allow"

    halt = guard.after_refusal("terminal", {"command": "refused-2"})
    assert (halt.action, halt.code, halt.count) == ("halt", "same_tool_failure_halt", 3)
    assert guard.halt_decision is halt
