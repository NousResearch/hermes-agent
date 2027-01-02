"""Regression for steers queued during model-response streaming."""
from copy import deepcopy
from unittest.mock import MagicMock

from tests.agent.test_empty_response_recovery_persistence import real_loop, _response


def test_midrun_steers_keep_prompt_response_order(real_loop, monkeypatch):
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
        if len(requests) == 1:
            assert agent.steer("first steer") is True
        elif len(requests) == 2:
            assert agent.steer("second steer") is True
        return responses[len(requests) - 1]

    agent._interruptible_api_call = model_call
    for method in (
        "_flush_messages_to_session_db",
        "_persist_session",
        "_save_trajectory",
        "_cleanup_task_resources",
    ):
        monkeypatch.setattr(agent, method, MagicMock())

    result = agent.run_conversation("start")

    assert result["completed"] is True
    assert not result.get("pending_steer"), result
    assert activated == ["first steer", "second steer"], activated
    assert [text for text, _phase, _steer_id in emitted] == ["first steer", "second steer"]
    assert len(requests) == 3, len(requests)
    assert requests[1][-2]["role"] == "assistant"
    assert requests[1][-2]["content"] == "initial answer"
    assert requests[1][-1]["role"] == "user"
    assert "first steer" in requests[1][-1]["content"]
    assert requests[2][-2]["role"] == "assistant"
    assert requests[2][-2]["content"] == "first steer answer"
    assert requests[2][-1]["role"] == "user"
    assert "second steer" in requests[2][-1]["content"]
    tail = result["messages"][-5:]
    assert [m["role"] for m in tail] == ["assistant", "user", "assistant", "user", "assistant"]
    assert tail[0]["content"] == "initial answer"
    assert "first steer" in tail[1]["content"]
    assert tail[2]["content"] == "first steer answer"
    assert "second steer" in tail[3]["content"]
    assert tail[4]["content"] == "second steer answer"
    assert agent._pending_steer is None
