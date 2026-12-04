"""Iteration checkpoints preserve the transcript and the hard budget."""
from copy import deepcopy

import pytest

from tests.fixtures.storage_read import transcript_rows


def _agent(tmp_path, monkeypatch, ratio):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"agent:\n  budget_warning_ratio: {ratio}\n", encoding="utf-8"
    )
    from run_agent import AIAgent
    from persistence_assembly import open_persistence, profile_scope
    from tools.schemas import _clear_tool_defs_cache
    from tools.registry import invalidate_check_fn_cache

    # Cases model separate worker processes; their availability caches must not
    # survive a change from ordinary to dispatcher-owned construction.
    invalidate_check_fn_cache()
    _clear_tool_defs_cache()
    return AIAgent(persistence=open_persistence(profile_scope(home=tmp_path)),
                   model="test-model", provider="openai-compat", api_key="test",
                   base_url="http://127.0.0.1:1/v1", max_iterations=4,
                   quiet_mode=True, skip_context_files=True, skip_memory=True)


@pytest.mark.parametrize("content", ["result", [{"type": "text", "text": "result"}]])
@pytest.mark.parametrize("interrupted", [False, True])
def test_checkpoint_rearms_per_turn_without_changing_budget_or_durable_rows(
    tmp_path, monkeypatch, content, interrupted
):
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import prepare_iteration
    from agent.tool_executor import _flush_session_db_after_tool_progress

    agent = _agent(tmp_path, monkeypatch, "0.75")
    try:
        for turn in range(2):
            _reset_per_turn_agent_state(agent)
            agent._interrupt_requested = interrupted
            for _ in range(3):
                agent.iteration_budget.consume()
            messages = [{"role": "user", "content": f"work {turn}"},
                        {"role": "assistant", "tool_calls": [{"id": f"t{turn}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": f"t{turn}", "content": deepcopy(content)}]
            assert _flush_session_db_after_tool_progress(agent, messages, stage="checkpoint")
            persisted = transcript_rows(agent._session_db, agent.session_id)
            notices = sum("iteration budget checkpoint" in str(row["content"]) for row in persisted)
            assert notices == (0 if interrupted else turn + 1)
            assert ("3 of 4" in str(messages[-1]["content"])) is not interrupted
            snapshot = deepcopy(messages)
            # A durable result is never rewritten, even after interruption clears
            # and a new turn has rearmed the notice latch.
            agent._interrupt_requested = False
            prepare_iteration(agent, messages=messages, api_call_count=3)
            assert messages == snapshot
            assert agent.iteration_budget.consume()
            assert not agent.iteration_budget.consume()
    finally:
        agent._session_db.close()


def test_execute_code_rounds_reach_the_checkpoint_before_the_hard_stop(monkeypatch):
    """The loop stops on the API-call count, so the budget the checkpoint reads must count
    every call too: an execute_code-only turn is warned before the limit ends it."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import model_tools
    from run_agent import AIAgent
    from tests.agent.test_run_agent import _mock_response

    schema = {"name": "execute_code", "description": "run code",
              "parameters": {"type": "object", "properties": {}, "required": []}}
    with (
        patch("model_tools.get_tool_definitions", return_value=[{"type": "function", "function": schema}]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        model="test/model", max_iterations=4, quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.budget_warning_ratio = 0.5
    monkeypatch.setattr(model_tools, "handle_function_call", lambda *a, **k: "ran")

    requests = []

    def call(kw):
        requests.append(deepcopy(kw["messages"]))  # as sent: later in-place edits don't count
        if len(requests) > agent.max_iterations:
            return _mock_response(content="summary")
        tool_call = SimpleNamespace(id=f"c{len(requests)}", type="function",
                                    function=SimpleNamespace(name="execute_code", arguments="{}"))
        return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tool_call])

    agent._interruptible_api_call = call
    result = agent.run_conversation("batch the work in code")

    assert result["api_calls"] == agent.max_iterations  # the hard stop is unchanged
    assert any(
        "iteration budget checkpoint" in str(m.get("content"))
        for request in requests[: agent.max_iterations] for m in request
    )
