"""Regression for #170166: post-turn judge routing belongs to the session."""

import functools
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, sentinel

import pytest

from agent import auxiliary_client as aux
from gateway.run_goals import GatewayGoalsMixin
from hermes_cli import goals
from persistence.core.errors import AuthorityRefusal


@pytest.fixture
def goal_session(monkeypatch):
    monkeypatch.setattr(goals, "gather_background_processes", lambda **kwargs: [])
    monkeypatch.setattr(goals, "count_active_delegations", lambda session_id: 0)

    manager = Mock(superseded=False)
    manager.judges_after_turn.return_value = True
    manager.unless_replaced.return_value = nullcontext()
    manager.evaluate_after_turn.return_value = {}

    # Run in the same context so a missing reset is visible to the test.
    async def run_inline(func):
        return func()

    runner = Mock()
    runner._post_turn_manager = AsyncMock(return_value=manager)
    runner._run_in_executor_with_context = run_inline
    runner._goal_judge_runtime = functools.partial(GatewayGoalsMixin._goal_judge_runtime, runner)
    entry = SimpleNamespace(session_id="goal-session", session_key="goal-key")

    async def evaluate():
        await GatewayGoalsMixin._post_turn_goal_continuation(
            runner, session_entry=entry, source=sentinel.source, final_response="Working",
        )

    return runner, manager, evaluate


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", [False, True])
async def test_auto_judge_isolates_session_runtime(goal_session, monkeypatch, unavailable, caplog):
    runner, manager, evaluate = goal_session
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {"provider": "auto"})
    if unavailable:
        runner._resolve_session_agent_runtime.side_effect = RuntimeError("No main provider")
    else:
        runner._resolve_session_agent_runtime.return_value = (
            "session-model", {"provider": "session-provider"},
        )

    observed = []

    def record_runtime(*args, **kwargs):
        observed.append(aux._normalize_main_runtime(None))
        return {}

    manager.evaluate_after_turn.side_effect = record_runtime
    previous = {"provider": "other-provider", "model": "other-model"}
    with aux.scoped_runtime_main(previous):
        await evaluate()
        assert aux._normalize_main_runtime(None) == previous

    runner._resolve_session_agent_runtime.assert_called_once_with(
        source=sentinel.source, session_key="goal-key", record_notice=False,
    )
    if unavailable:
        assert any(
            record.levelname == "WARNING" and "falling back to configured defaults" in record.getMessage()
            for record in caplog.records
        )
    expected = {} if unavailable else {"provider": "session-provider", "model": "session-model"}
    assert observed == [expected]


@pytest.mark.asyncio
async def test_explicit_judge_skips_main_runtime(goal_session, monkeypatch):
    runner, manager, evaluate = goal_session
    monkeypatch.setattr(
        aux, "_get_auxiliary_task_config", lambda task: {"provider": "openrouter", "model": "pinned-model"},
    )

    await evaluate()

    runner._resolve_session_agent_runtime.assert_not_called()
    manager.evaluate_after_turn.assert_called_once()


@pytest.mark.asyncio
async def test_auto_judge_respects_authority_refusal(goal_session, monkeypatch, caplog):
    runner, manager, evaluate = goal_session
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {"provider": "auto"})
    runner._resolve_session_agent_runtime.side_effect = AuthorityRefusal("launch_credentials_unavailable")

    with pytest.raises(AuthorityRefusal, match="launch_credentials_unavailable"):
        await evaluate()

    manager.evaluate_after_turn.assert_not_called()
    assert any(
        record.levelname == "WARNING" and "launch_credentials_unavailable" in record.getMessage()
        for record in caplog.records
    )
