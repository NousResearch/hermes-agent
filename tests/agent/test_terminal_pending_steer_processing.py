"""Terminal WebUI steers must drain FIFO with one response per steer."""

from copy import deepcopy
from unittest.mock import MagicMock

from tests.agent.test_empty_response_recovery_persistence import real_loop, _response


def test_terminal_pending_steers_follow_fifo_response_boundaries(real_loop, monkeypatch):
    agent = real_loop.agent
    activated = []
    emitted = []

    def on_activated(text, session_id=None):
        activated.append(text)
        agent._webui_steer_emit(text, phase="drain", session_id=session_id)

    agent._webui_steer_activated = on_activated
    agent._webui_steer_emit = lambda text, phase="drain", steer_id=None, session_id=None: emitted.append(
        (text, phase, steer_id)
    )

    requests = []
    responses = [
        _response("initial answer"),
        _response("first steer answer"),
        _response("second steer answer"),
    ]

    def model_call(api_kwargs):
        requests.append(deepcopy(api_kwargs["messages"]))
        return responses[min(len(requests) - 1, len(responses) - 1)]

    agent._interruptible_api_call = model_call
    for method in (
        "_flush_messages_to_session_db",
        "_persist_session",
        "_save_trajectory",
        "_cleanup_task_resources",
    ):
        monkeypatch.setattr(agent, method, MagicMock())

    assert agent.steer("first steer") is True
    assert agent.steer("second steer") is True
    result = agent.run_conversation("start")

    assert result["completed"] is True
    assert not result.get("pending_steer"), result
    assert activated == ["first steer", "second steer"], activated
    assert [text for text, _phase, _steer_id in emitted] == [
        "first steer",
        "second steer",
    ], emitted
    assert len(requests) == 3, len(requests)

    # Each next request follows the previous answer with exactly one steer row.
    assert requests[1][-2]["role"] == "assistant"
    assert requests[1][-2]["content"] == "initial answer"
    assert requests[1][-1]["role"] == "user"
    assert "first steer" in requests[1][-1]["content"]
    assert requests[2][-2]["role"] == "assistant"
    assert requests[2][-2]["content"] == "first steer answer"
    assert requests[2][-1]["role"] == "user"
    assert "second steer" in requests[2][-1]["content"]
    assert agent._pending_steer is None


def test_steer_arriving_after_final_queue_check_gets_its_own_response(real_loop, monkeypatch):
    agent = real_loop.agent
    activated = []
    emitted = []

    def on_activated(text, session_id=None):
        activated.append(text)
        agent._webui_steer_emit(text, phase="drain", session_id=session_id)

    agent._webui_steer_activated = on_activated
    agent._webui_steer_emit = lambda text, phase="drain", steer_id=None, session_id=None: emitted.append(
        (text, phase, steer_id)
    )

    requests = []
    responses = [
        _response("initial answer"),
        _response("first steer answer"),
        _response("second steer answer"),
    ]
    late_arrival_ready = False
    late_arrival_injected = False

    def model_call(api_kwargs):
        nonlocal late_arrival_ready
        requests.append(deepcopy(api_kwargs["messages"]))
        if len(requests) == 2:
            late_arrival_ready = True
        return responses[len(requests) - 1]

    agent._interruptible_api_call = model_call
    for method in (
        "_flush_messages_to_session_db",
        "_persist_session",
        "_save_trajectory",
        "_cleanup_task_resources",
    ):
        monkeypatch.setattr(agent, method, MagicMock())

    # Inject the second steer at the exact point after the final-response drain
    # has returned no work, but before the loop can finalize the turn.
    original_drain_leftover = agent._drain_leftover_steer

    def drain_with_late_arrival():
        nonlocal late_arrival_injected
        text = original_drain_leftover()
        if late_arrival_ready and not late_arrival_injected:
            late_arrival_injected = True
            assert agent.steer("second steer") is True
        return text

    agent._drain_leftover_steer = drain_with_late_arrival
    assert agent.steer("first steer") is True
    result = agent.run_conversation("start")

    assert result["completed"] is True
    assert not result.get("pending_steer"), result
    assert activated == ["first steer", "second steer"], activated
    assert [text for text, _phase, _steer_id in emitted] == ["first steer", "second steer"]
    assert len(requests) == 3, len(requests)
    assert requests[2][-2]["content"] == "first steer answer"
    assert "second steer" in requests[2][-1]["content"]
    assert agent._pending_steer is None
