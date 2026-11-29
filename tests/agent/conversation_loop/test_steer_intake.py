"""``run_conversation`` keeps steer intake open only while its turn can read it.

Every exit closes it, early returns and exceptions included, and nothing is drained for the host: text a steer
left buffered stays where the host's next turn (or the TUI gateway's follow-up queue) reads it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent
from tui_gateway.prompt_turn import _take_turn_leftover_steer


def _agent():
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="dummy", base_url="https://openrouter.ai/api/v1", model="test/primary",
                        provider="openrouter", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        max_iterations=2)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent.save_trajectories = False
    agent._session_db = None
    return agent


def test_every_exit_closes_steer_intake_and_leaves_buffered_text_to_the_host():
    agent = _agent()

    def early_return(live, *_args, **_kwargs):
        assert live.steer_active_turn("arrived during the turn"), "open while the turn runs"
        return {"final_response": "done", "messages": [], "completed": True}

    with patch("agent.conversation_loop._run_conversation_turn", side_effect=early_return):
        result = agent.run_conversation("hello")
    assert "pending_steer" not in result, "a host that ignores pending_steer would drop it"
    assert agent.steer_active_turn("after the turn") is False
    assert agent._drain_leftover_steer() == "arrived during the turn", "still buffered for the host"

    def failing(live, *_args, **_kwargs):
        assert live.steer_active_turn("during a failing turn")
        raise RuntimeError("provider exploded")

    with patch("agent.conversation_loop._run_conversation_turn", side_effect=failing), pytest.raises(RuntimeError):
        agent.run_conversation("again")
    assert agent.steer_active_turn("after the failure") is False
    # steer() itself keeps accepting for the hosts that call it between turns (kanban notes, the CLI).
    assert agent.steer("an operator note")


def test_a_users_stop_closes_intake_in_the_same_step_that_drops_the_steer():
    agent = _agent()
    agent._open_turn_steering()
    assert agent.steer_active_turn("before the stop")
    agent.hard_interrupt()

    assert agent._settle_turn_end_steer() == (None, True)
    # Sent after the Stop: refused here, so the person's road sends it as the next turn's message.
    assert agent.steer_active_turn("after the stop") is False
    assert agent._drain_leftover_steer() is None


def test_an_early_exit_after_the_users_stop_hands_nothing_back():
    agent = _agent()

    def stopped_early(live, *_args, **_kwargs):
        assert live.steer_active_turn("then the person pressed Stop")
        live.hard_interrupt()
        return {"final_response": "", "messages": [], "completed": False, "interrupted": True}

    with patch("agent.conversation_loop._run_conversation_turn", side_effect=stopped_early):
        result = agent.run_conversation("hello")
    assert _take_turn_leftover_steer(SimpleNamespace(result=result, agent=agent)) is None, "no restart of a stopped turn"
    agent.clear_interrupt()
    assert _take_turn_leftover_steer(SimpleNamespace(result={}, agent=agent)) == "then the person pressed Stop"
