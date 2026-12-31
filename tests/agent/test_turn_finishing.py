"""A viewer hears that the model has answered before the end-of-turn work runs, and only then."""
from types import SimpleNamespace

import pytest

from agent import conversation_loop
from tests.agent.test_turn_finalizer_iteration_limit_exit import _LimitAgent


class _Agent(_LimitAgent):
    """Records the turn's last model request, the announcement and the end-of-turn work in order."""

    def __init__(self, *, streamed="", summary="the summary", **kwargs):
        super().__init__(**kwargs)
        self.order = []
        self._current_streamed_assistant_text = streamed
        self._summary = summary

    def _fire_turn_finishing(self):
        self.order.append("finishing")

    def _emit_diagnostic_status(self, *_args, **_kwargs):
        pass

    def _handle_max_iterations(self, messages, api_call_count, **turn):
        self.order.append("summary request")
        self.summary_turn = turn  # the turn's anchor and prompt: the summary rebuilds the loop's projection
        if isinstance(self._summary, BaseException):
            raise self._summary
        return self._summary

    def _save_trajectory(self, *_args, **_kwargs):
        self.order.append("cleanup")


def _finish(agent, **overrides):
    turn = {
        "final_response": None, "api_call_count": 60, "interrupted": False, "failed": False,
        "messages": [{"role": "user", "content": "task"}], "conversation_history": [], "effective_task_id": "task",
        "turn_id": "turn", "user_message": "task", "original_user_message": "task", "_should_review_memory": False,
        "_turn_exit_reason": "unknown", "_pending_verification_response": None,
        "_pending_verification_response_previewed": False, "current_turn_user_idx": 0,
        "active_system_prompt": "SYS", **overrides,
    }
    conversation_loop._finalize_from_state(agent, SimpleNamespace(**turn))
    return agent.order


@pytest.fixture(autouse=True)
def _no_plugins(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])


def test_an_answer_is_announced_before_the_end_of_turn_work():
    order = _finish(_Agent(), final_response="All done.", _turn_exit_reason="text_response(stop)")
    assert order == ["finishing", "cleanup"]


def test_a_budget_summary_is_announced_once_its_request_is_over():
    agent = _Agent()
    assert _finish(agent) == ["summary request", "finishing", "cleanup"]
    assert agent.summary_turn == {"current_turn_user_idx": 0, "active_system_prompt": "SYS"}


def test_a_saved_answer_reused_at_the_budget_is_announced():
    assert _finish(_Agent(), _pending_verification_response="the report") == ["finishing", "cleanup"]


def test_an_answer_recovered_from_the_stream_is_announced():
    order = _finish(_Agent(streamed="Half of it."), final_response="", _turn_exit_reason="text_response(stop)")
    assert order == ["finishing", "cleanup"]


@pytest.mark.parametrize("agent, turn, before", [
    ({}, {"final_response": "Stopped.", "interrupted": True}, []),
    ({"streamed": "Half of it."}, {"interrupted": True}, []),
    # The user stopped the turn during its last model request.
    ({"summary": InterruptedError()}, {}, ["summary request"]),
    ({}, {"failed": True, "_turn_exit_reason": "provider_failure"}, []),
])
def test_an_interrupted_or_unanswered_turn_announces_nothing(agent, turn, before):
    assert _finish(_Agent(**agent), **turn) == [*before, "cleanup"]


def test_each_turn_is_announced_once():
    agent = _Agent()
    _finish(agent, final_response="First.", _turn_exit_reason="text_response(stop)")
    assert _finish(agent, final_response="Second.", _turn_exit_reason="text_response(stop)") == [
        "finishing", "cleanup", "finishing", "cleanup"]


def test_local_viewer_gets_the_event_for_its_own_turn_only():
    from gateway import local_viewer_events
    from gateway.config import Platform
    from tests.gateway.test_local_viewer_events_turn import _turn

    published = []
    agent = SimpleNamespace(tool_gen_callback=None, _print_fn=None, thinking_callback=None, reaction_callback=None,
                            reasoning_callback=None, turn_finishing_callback=None)
    previous = local_viewer_events.wire(_turn(Platform.LOCAL, published), agent)
    agent.turn_finishing_callback()
    assert published == [("turn.finishing", {})]
    local_viewer_events.restore(agent, previous)
    assert agent.turn_finishing_callback is None
