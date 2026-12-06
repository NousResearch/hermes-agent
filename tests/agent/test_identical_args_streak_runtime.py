"""End-to-end (run_conversation with a scripted model) for the identical-ARGS streak (#67889).

A scripted model repeats one `terminal` command whose output changes every call (the field shape). The steer must
reach the model inside the 8th tool result without stopping the turn; at the 16th the turn must halt through the
existing guardrail-halt path. Fewer than 8 repeats (#137170's "changing command output is observation") must stay
untouched.
"""

import json
from unittest.mock import patch

from tests.agent.test_tool_call_guardrail_runtime import _make_agent, _mock_response, _mock_tool_call

CMD = {"command": "python -c \"import numpy as np; print(np.random.randint(-127, 127, 32))\""}


def _run(n_calls: int, max_iterations: int = 40):
    agent = _make_agent("terminal", max_iterations=max_iterations)
    agent._disable_streaming = True
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="tool_calls",
                       tool_calls=[_mock_tool_call("terminal", json.dumps(CMD), f"c{i}")])
        for i in range(n_calls)
    ] + [_mock_response(content="MODEL-ANSWERED", finish_reason="stop")]
    outputs = [json.dumps({"output": f"[{i} {i * 7 % 13} {i * 11 % 17}]", "exit_code": 0}) for i in range(n_calls)]
    with (
        patch("tools.calls.handle_function_call", side_effect=outputs) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("make the kernel fast")
    tool_contents = [m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
                     for m in result["messages"] if m.get("role") == "tool"]
    return result, tool_contents, dispatch.call_count


def test_seven_changing_repeats_stay_untouched():
    result, contents, dispatched = _run(7)
    assert dispatched == 7
    assert not any("identical_args_streak" in c for c in contents)
    assert result["final_response"] == "MODEL-ANSWERED" and "guardrail" not in result


def test_eighth_repeat_carries_the_steer_and_the_turn_goes_on():
    result, contents, dispatched = _run(10)
    assert dispatched == 10  # a steer never refuses the call
    assert ["identical_args_streak_steer" in c for c in contents] == [False] * 7 + [True] * 3
    assert "gather yourself" in contents[7]
    assert result["final_response"] == "MODEL-ANSWERED" and "guardrail" not in result


def test_sixteenth_repeat_halts_the_turn_with_a_controlled_response():
    result, contents, dispatched = _run(20)
    assert dispatched == 16  # the halt lands after the 16th call's round; nothing more is dispatched
    assert len(contents) == 16 and "identical_args_streak_halt" in contents[-1]
    assert result["turn_exit_reason"] == "guardrail_halt"
    assert result["guardrail"]["code"] == "identical_args_streak_halt"
    assert result["final_response"] and result["final_response"] != "MODEL-ANSWERED"
