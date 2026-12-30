"""A turn whose request turned tools off (``tool_choice: "none"``) ends: a model that ignores the refusal is
stopped, and no guard asks for the tool call that would be refused. Real turn loop, only the model is faked."""
from unittest.mock import MagicMock, patch

import pytest

from tests.agent.test_run_agent import _make_tool_defs, _mock_response, _mock_tool_call


@pytest.fixture
def agent():
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = agent.compression_enabled = agent.save_trajectories = False
    agent.tool_delay = 0
    return agent


def _run(agent, replies, **kwargs):
    """-> ``(result, model calls, tools that ran)``. *replies* past its end is a test failure."""
    create = agent.client.chat.completions.create
    create.reset_mock()
    create.side_effect = replies
    with (
        patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("tools.calls.handle_function_call", return_value='{"ok": true}') as ran,
    ):
        result = agent.run_conversation("review the codebase in /app", **kwargs)
    return result, create.call_count, ran.call_count


def _calls(round_no, size=1):
    return _mock_response(content="", finish_reason="tool_calls", tool_calls=[
        _mock_tool_call(name="web_search", arguments=f'{{"query": "{round_no}-{i}"}}', call_id=f"c{round_no}-{i}")
        for i in range(size)])


@pytest.mark.parametrize("size", [1, 3])  # the sequential and the concurrent executor
def test_a_model_that_ignores_the_refusal_is_stopped(agent, size):
    result, model_calls, ran = _run(agent, [_calls(n, size) for n in range(8)], tools_disabled=True)
    assert (model_calls, ran) == (3, 0)
    assert result["turn_exit_reason"] == "guardrail_halt" and result["guardrail"]["code"] == "tools_disabled"
    assert "tools are turned off for this request" in result["final_response"]
    # The count is the turn's own: the next restricted turn gets its rounds again, and an open one has no such limit.
    result, model_calls, _ = _run(
        agent, [_calls(8), _calls(9), _mock_response(content="Here is the answer.")], tools_disabled=True)
    assert model_calls == 3 and result["final_response"] == "Here is the answer."
    result, model_calls, ran = _run(agent, [*(_calls(n) for n in range(10, 15)), _mock_response(content="Done.")])
    assert (model_calls, ran, result["final_response"]) == (6, 5, "Done.")


@pytest.mark.parametrize("text, finish_reason, settings", [
    ("Let me now check the files.", "stop", {}),  # an announced next action
    ("I will inspect the repository files first.", "stop", {"_intent_ack_continuation": True, "_stall_guards": False}),
    ("The review needs a search.", "tool_calls", {}),  # a signalled call that never came
])
def test_no_guard_asks_a_restricted_turn_for_a_tool_call(agent, text, finish_reason, settings):
    vars(agent).update(settings)
    reply = _mock_response(content=text, finish_reason=finish_reason)
    result, model_calls, _ = _run(agent, [reply], tools_disabled=True)
    assert (model_calls, result["final_response"]) == (1, text)
    # The same reply in an ordinary turn is still asked to go on.
    result, model_calls, _ = _run(agent, [reply, _mock_response(content="The code is fine.")])
    assert (model_calls, result["final_response"]) == (2, "The code is fine.")
