"""A reply the store did not take is reported on the turn result, never passed off as saved."""

import pytest

from agent.turn_finalizer import finalize_turn
from tests.agent.test_turn_finalizer_final_response_persistence import FakeAgent


@pytest.mark.parametrize("saved", [False, True, None])
def test_a_closing_flush_that_wrote_nothing_marks_the_reply_unsaved(monkeypatch, saved):
    """False = the flush failed (here: a full disk), True = written, None = this agent never persists."""
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = FakeAgent()
    agent._last_persistence_error_cause = "disk"
    agent._persist_session = lambda _messages, _history: saved

    result = finalize_turn(
        agent, final_response="pong", api_call_count=1, interrupted=False, failed=False,
        messages=[{"role": "user", "content": "ping"}], conversation_history=[], effective_task_id="task",
        turn_id="turn", user_message="ping", original_user_message="ping", _should_review_memory=False,
        _turn_exit_reason="text_response(stop)",
    )

    assert result["final_response"] == "pong"  # the user still gets the reply they were shown
    if saved is False:
        assert result["unsaved"] == "disk"
        assert "not saved" in result["warning"]
    else:
        assert "unsaved" not in result and "warning" not in result
