"""Redirect-crossed completed responses are billed once in the session ledger
(using ``record_response_usage(..., accepted=False)``) without mutating retained
context anchors, and billing failures never drop the pending ``/steer`` redirect."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.turn_api_call import perform_api_call
from agent.turn_retry_state import TurnRetryState
from agent.compaction.context_accounting import anchored_reading
from tests.agent import test_early_exit_response_usage as _early_exit

run = _early_exit.run


def _perform(agent, retry: TurnRetryState):
    return perform_api_call(
        agent,
        api_kwargs={"model": "test/model", "messages": [{"role": "user", "content": "hi"}]},
        _original_api_kwargs={},
        _llm_middleware_trace=[],
        _moa_prepared_request=None,
        _retry=retry,
        thinking_spinner=None,
        retry_count=0,
        api_call_count=1,
        api_request_id="req-1",
        effective_task_id="task-1",
        turn_id="turn-1",
        interrupted=False,
    )


@pytest.mark.parametrize("first_step,expected_ledger", [
    ("stop", (2, 208, 10, 8192)),
    ("barestop", (2, 104, 5, 4096)),
])
def test_redirect_crossed_attempt_is_booked_without_mutating_context_anchor(run, first_step, expected_ledger):
    agent, _, ledger, seen = run
    requests: list[dict] = []
    stages = [first_step, "stop"]

    def call(kw):
        requests.append(kw)
        sent = [m for m in kw["messages"] if m.get("role") != "system"]
        seen.append(anchored_reading(sent, agent._usage_anchor))
        resp = _early_exit._reply(len(seen) - 1, stages.pop(0))
        if len(seen) == 1:
            agent.redirect("Actually answer with B.")
        return resp

    agent._interruptible_api_call = call
    agent._interruptible_streaming_api_call = lambda kw, on_first_delta=None: call(kw)
    with patch("agent.title_generator.maybe_auto_title", return_value=None):
        result = agent.run_conversation("Task")

    assert not stages
    assert result["final_response"] == "Done."
    assert len(requests) == 2
    assert any(
        m.get("role") == "user" and "Actually answer with B." in str(m.get("content", ""))
        for m in requests[1]["messages"]
    )
    assert seen == [None, None]
    assert ledger() == expected_ledger
    assert anchored_reading(result["messages"], agent._usage_anchor) == (4205, "provider_usage")


def test_redirect_crossed_attempt_reaches_plugins(run):
    """A plugin that opened a request on ``pre_api_request`` sees it end, with the billed usage."""
    agent, *_ = run
    replies = ["stop", "stop"]
    hooks: list[tuple[str, dict]] = []

    def call(kw, on_first_delta=None):
        if len(replies) == 2:
            agent.redirect("Actually answer with B.")
        return _early_exit._reply(2 - len(replies), replies.pop(0))

    agent._interruptible_api_call = agent._interruptible_streaming_api_call = call
    with (
        patch("agent.title_generator.maybe_auto_title", return_value=None),
        patch("hermes_cli.lifecycle.has_hook", return_value=True),
        patch("hermes_cli.lifecycle.invoke_hook", side_effect=lambda name, **kw: hooks.append((name, kw)) or []),
    ):
        assert agent.run_conversation("Task")["final_response"] == "Done."

    opened = [kw["api_request_id"] for name, kw in hooks if name == "pre_api_request"]
    closed = [kw for name, kw in hooks if name in ("post_api_request", "api_request_error")]
    assert len(opened) == 2
    assert [kw["api_request_id"] for kw in closed] == opened
    assert closed[0]["usage"] == closed[1]["usage"] and closed[0]["usage"]["output_tokens"] == 5


def test_redirect_survives_none_response_and_billing_errors(monkeypatch):
    agent = MagicMock()
    agent._disable_streaming = True
    agent.thinking_callback = None
    agent._pending_redirect = "Do B instead"
    agent._pending_redirect_lock = threading.Lock()
    agent._model_request_active = threading.Event()
    agent.session_id = "s"
    agent.platform = "cli"
    agent.model = "test/model"
    agent.provider = "custom"
    agent.base_url = "http://127.0.0.1/v1"
    agent.api_mode = "chat_completions"
    agent.session_api_calls = 0
    agent.clear_interrupt.return_value = True

    agent._interruptible_api_call.return_value = None
    retry_none = TurnRetryState()
    assert _perform(agent, retry_none).action == "break"
    assert retry_none.restart_with_redirected_messages is True
    assert agent.session_api_calls == 0
    agent.clear_interrupt.assert_called_with(preserve_redirect=True)

    called = 0

    def boom(*_args, **_kwargs):
        nonlocal called
        called += 1
        raise RuntimeError("ledger broken")

    monkeypatch.setattr("agent.turn_api_call.record_response_usage", boom)
    agent._interruptible_api_call.return_value = SimpleNamespace(usage=None)
    agent.clear_interrupt.reset_mock()
    retry_err = TurnRetryState()
    assert _perform(agent, retry_err).action == "break"
    assert called == 1
    assert retry_err.restart_with_redirected_messages is True
    agent.clear_interrupt.assert_called_with(preserve_redirect=True)
