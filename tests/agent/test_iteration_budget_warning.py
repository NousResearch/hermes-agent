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


def test_kanban_worker_checkpoints_at_70_and_90(monkeypatch):
    """Kanban workers get a handoff stage at 70% and a final stage at 90%.

    The single 90% notice said "continue" and arrived with ~9 rounds left; nine audited cards
    Nine audited budget-exhausted runs spent those rounds on more evidence instead of landing the verdict.
    """
    from types import SimpleNamespace

    from agent import delegation_context
    from agent.iteration_budget import IterationBudget
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setattr(delegation_context, "is_dispatcher_owned_worker_context", lambda: True)
    budget = IterationBudget(100)
    agent = SimpleNamespace(
        iteration_budget=budget,
        budget_warning_ratio=None,
        valid_tool_names=("kanban_complete", "kanban_comment", "terminal"),
        _interrupt_requested=False,
    )
    messages = [{"role": "tool", "content": "result"}]

    for _ in range(69):
        budget.consume()
    assert not _maybe_inject_iteration_budget_warning(agent, messages)

    budget.consume()  # 70/100 — handoff stage
    assert _maybe_inject_iteration_budget_warning(agent, messages)
    assert "iteration budget checkpoint" in messages[-1]["content"]
    assert "Before starting any new check" in messages[-1]["content"]

    # Nothing repeats between the two stages.
    messages = [{"role": "tool", "content": "result"}]
    for _ in range(19):
        budget.consume()
    assert not _maybe_inject_iteration_budget_warning(agent, messages)

    budget.consume()  # 90/100 — final stage
    assert _maybe_inject_iteration_budget_warning(agent, messages)
    text = messages[-1]["content"]
    assert "iteration budget final checkpoint" in text
    assert "NEXT tool call" in text

    messages = [{"role": "tool", "content": "result"}]
    for _ in range(9):
        budget.consume()
    assert not _maybe_inject_iteration_budget_warning(agent, messages)
