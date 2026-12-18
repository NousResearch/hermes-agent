"""An interrupted error-recovery exit keeps a /steer unless the user pressed Stop.

``abort_turn_on_interrupt`` ends a turn when an interrupt lands while an API error is being
handled or during the retry backoff. It used to clear the interrupt as a hard cancel every time,
so an acknowledged steer vanished even when the interrupt was soft (an incoming message) or came
from a system issuer (the turn-liveness watchdog). Only the user's own Stop may drop it: otherwise
a ticketless steer is handed back as ``pending_steer`` and a ticketed transfer stays buffered so
its owner can withdraw it.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from hermes_state import SessionDB
from run_agent import AIAgent

SESSION = "steer-soft-interrupt"
PLAIN = "PLAIN_STEER_TEXT"
TRANSFER = "TRANSFERRED_PROMPT_TEXT"


def _agent(db: SessionDB) -> AIAgent:
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, session_db=db, session_id=SESSION,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


INTERRUPTS = {
    "incoming-message": lambda a: a.interrupt("the user's next message"),
    "liveness-watchdog": lambda a: a.interrupt(
        "turn stalled", hard_cancel=True, tool_reason="turn liveness watchdog"),
    "user-stop": lambda a: a.hard_interrupt(),
}


def _run_error_turn_interrupted(tmp_path, kind):
    """Both steers are accepted during the request; the interrupt lands before the provider
    error is handled, so the error handler takes the abort exit."""
    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)

    def call(_api_kwargs):
        assert agent.steer(PLAIN) is True
        assert agent.steer(TRANSFER, ticket="transfer-1") is True
        INTERRUPTS[kind](agent)
        raise RuntimeError("upstream connection reset")

    agent._interruptible_api_call = call
    try:
        return agent, agent.run_conversation("do the task")
    finally:
        db.close()


@pytest.mark.parametrize("kind", ["incoming-message", "liveness-watchdog"])
def test_soft_or_system_interrupt_keeps_the_steer(tmp_path, kind):
    agent, result = _run_error_turn_interrupted(tmp_path, kind)
    assert result["interrupted"] is True and result["completed"] is False
    # The ticketless steer comes back to the host exactly once...
    assert result.get("pending_steer") == PLAIN
    # ...and the ticketed transfer is still buffered, unread, for its owner to withdraw.
    assert agent._pending_steer == TRANSFER
    assert agent.withdraw_steer("transfer-1") is True
    assert agent._pending_steer is None
    # The interrupt itself is cleared so the cached agent can run the next turn.
    assert agent._interrupt_requested is False


def test_user_stop_still_drops_the_steer(tmp_path):
    agent, result = _run_error_turn_interrupted(tmp_path, "user-stop")
    assert result["interrupted"] is True
    assert "pending_steer" not in result
    assert agent._pending_steer is None
    # Dropped unread: the owner's settlement still gets its transfer back.
    assert agent.withdraw_steer("transfer-1") is True
    assert agent._interrupt_requested is False


@pytest.mark.parametrize("kind", list(INTERRUPTS))
def test_backoff_interrupt_follows_the_same_rule(tmp_path, kind):
    """The retry backoff's interrupt exit goes through the same abort."""
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        agent.steer(PLAIN)
        INTERRUPTS[kind](agent)
        result = interruptible_backoff_sleep(
            agent, 5.0, None, messages=[{"role": "user", "content": "do the task"}],
            conversation_history=[], api_call_count=1, abort_message="Interrupted during backoff.",
            interrupt_text="Operation interrupted: retrying API call.", activity_label="backoff",
        )
        assert result is not None and result["interrupted"] is True
        expected = None if kind == "user-stop" else PLAIN
        assert result.get("pending_steer") == expected
        assert agent._pending_steer is None
    finally:
        db.close()
