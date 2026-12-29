"""The user's Stop during a model call does not turn a pending /steer into a new prompt.

A turn stopped while the model request is in flight ends through the normal finalizer, which hands
a leftover ticketless steer back as ``pending_steer`` so hosts run it as the next user turn. After
the user's own Stop that would start a new turn the user just stopped. Soft interrupts (an incoming
message, the liveness watchdog) still hand it back. A ticketed transfer is settled by ticket, not
by text: Stop cancels it unread (its owner's withdraw still reclaims it), a soft interrupt leaves it
buffered for that owner.
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest

from agent.prompt_builder import STEER_MARKER_OPEN
from hermes_state import SessionDB
from run_agent import AIAgent
from tests.agent.test_run_agent import _mock_response
from tools.context import clear_current_thread_interrupt

SESSION = "steer-stop-finalizer"
TEXT = "SAME_TEXT_FOR_BOTH"  # plain steer and ticketed transfer carry identical text


@pytest.fixture(autouse=True)
def _no_stop_left_on_this_thread():
    """A Stop left pending here (one test ends that way) would cut short the waits of the next test file."""
    yield
    clear_current_thread_interrupt()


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
    "user-stop": lambda a: a.hard_interrupt(),
    "incoming-message": lambda a: a.interrupt("the user's next message"),
    "liveness-watchdog": lambda a: a.interrupt(
        "turn stalled", hard_cancel=True, tool_reason="turn liveness watchdog"),
}


def _stopped_during_model_call(agent, kind):
    def call(_api_kwargs):
        assert agent.steer(TEXT) is True
        assert agent.steer(TEXT, ticket="transfer-1") is True
        INTERRUPTS[kind](agent)
        raise InterruptedError("request cancelled")

    agent._interruptible_api_call = call
    return agent.run_conversation("do the task")


def _next_turn_requests(agent, history):
    requests = []
    agent._interruptible_api_call = lambda kw: requests.append(kw["messages"]) or _mock_response(content="ok")
    agent.run_conversation("next task", conversation_history=history)
    return requests


def test_user_stop_schedules_no_new_prompt(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        result = _stopped_during_model_call(agent, "user-stop")
        assert result["interrupted"] is True
        assert "pending_steer" not in result
        assert agent._pending_steer is None
        # The Stop cancelled the transfer unread; its owner's settlement still reclaims it.
        assert agent.withdraw_steer("transfer-1") is True
        assert agent._interrupt_requested is False
        # Nothing resurfaces on the next turn either.
        requests = _next_turn_requests(agent, result["messages"])
        assert not any(STEER_MARKER_OPEN in str(m.get("content")) for m in requests[0])
    finally:
        db.close()


@pytest.mark.parametrize("kind", ["incoming-message", "liveness-watchdog"])
def test_soft_interrupt_hands_back_plain_and_keeps_the_transfer(tmp_path, kind):
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        result = _stopped_during_model_call(agent, kind)
        assert result["interrupted"] is True
        # Only the ticketless steer comes back, once, though the transfer has the same text.
        assert result.get("pending_steer") == TEXT
        assert agent._pending_steer == TEXT
        assert agent.withdraw_steer("transfer-1") is True
        assert agent._pending_steer is None
        assert agent._interrupt_requested is False
    finally:
        db.close()


def test_user_stop_during_finalizer_cleanup_schedules_no_new_prompt(tmp_path):
    """The loop ended normally (its ``interrupted`` snapshot is False) and the Stop lands during
    the finalizer's cleanup, before the leftover hand-back: it must still not become a new turn."""
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)

        def call(_api_kwargs):
            assert agent.steer("accepted steer") is True
            assert agent.steer("accepted steer", ticket="transfer-1") is True
            return _mock_response(content="finished")

        agent._interruptible_api_call = call
        with patch.object(agent, "_cleanup_task_resources", side_effect=lambda *a: agent.hard_interrupt()):
            result = agent.run_conversation("first")
        assert result.get("pending_steer") is None
        assert agent._pending_steer is None
        assert agent.withdraw_steer("transfer-1") is True
        assert agent._interrupt_requested is False
    finally:
        db.close()


def test_soft_interrupt_during_finalizer_cleanup_still_hands_back(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)

        def call(_api_kwargs):
            assert agent.steer("accepted steer") is True
            assert agent.steer("accepted steer", ticket="transfer-1") is True
            return _mock_response(content="finished")

        agent._interruptible_api_call = call
        with patch.object(agent, "_cleanup_task_resources",
                          side_effect=lambda *a: agent.interrupt("the user's next message")):
            result = agent.run_conversation("first")
        assert result.get("pending_steer") == "accepted steer"
        assert agent._pending_steer == "accepted steer"
        assert agent.withdraw_steer("transfer-1") is True
        assert agent._pending_steer is None
    finally:
        db.close()



def _backoff_exit(agent):
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    agent.steer(TEXT)
    agent.steer(TEXT, ticket="transfer-1")
    INTERRUPTS["incoming-message"](agent)
    return interruptible_backoff_sleep(
        agent, 5.0, None, messages=[{"role": "user", "content": "do the task"}],
        conversation_history=[], api_call_count=1, abort_message="Interrupted during backoff.",
        interrupt_text="Operation interrupted: retrying API call.", activity_label="backoff",
    )


@pytest.mark.parametrize("end_turn", [
    lambda agent: _stopped_during_model_call(agent, "incoming-message"), _backoff_exit,
], ids=["finalizer", "abort"])
def test_stop_arriving_during_turn_end_settlement_is_not_cleared(tmp_path, end_turn):
    """A soft interrupt ends the turn; the user's Stop is issued from another thread while the turn-end
    drain runs (after the Stop check, before the interrupt clear). It must stay pending, not be cleared."""
    from agent.interrupt_control import is_user_stop

    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        drain = agent._drain_leftover_steer
        stopper = threading.Thread(target=agent.hard_interrupt, daemon=True)

        def drain_with_stop():
            stopper.start()
            stopper.join(0.3)  # a Stop that has to wait for the settlement is still waiting here
            return drain()

        agent._drain_leftover_steer = drain_with_stop
        result = end_turn(agent)
        stopper.join(5)
        assert result.get("pending_steer") == TEXT  # the soft interrupt came first: one hand-back
        assert is_user_stop(agent) is True
        assert agent.withdraw_steer("transfer-1") is True  # never read: its owner still withdraws it
    finally:
        db.close()


def test_a_photo_after_the_turn_handed_back_its_steers_goes_to_the_queue(tmp_path, monkeypatch):
    """The slot still names the agent, but nothing in this turn will read a steer any more."""
    import asyncio
    import contextlib
    from types import SimpleNamespace

    from gateway import run_busy_photos
    from gateway.platforms.event import MessageEvent, MessageType

    db, steered = SessionDB(tmp_path / "state.db"), []
    try:
        agent = _agent(db)
        agent._interruptible_api_call = lambda _kw: _mock_response(content="finished")
        agent.run_conversation("first")
        monkeypatch.setattr(run_busy_photos, "_steer_text", lambda _agent, _paths, text: text)
        runner = SimpleNamespace(
            _peek_session_state=lambda _key: SimpleNamespace(turn=SimpleNamespace(agent=agent)),
            _async_profile_scope_for_source=lambda _source: contextlib.nullcontext(),
            _try_agent_verb=lambda *a, **kw: steered.append(a) or True, _fold_into_running_turn=lambda *a: None)
        photo = MessageEvent(text="look", message_type=MessageType.PHOTO, source=None,
                             media_urls=["/p.png"], media_types=["image/png"])
        assert asyncio.run(run_busy_photos.steer_photos(runner, photo, "k")) is False and not steered
    finally:
        db.close()
