"""An admitted gateway turn's title and stored-prompt writes run after its request is sent, while it is in flight."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from agent.stream_diag import api_timing_start
from agent.turn_api_call import perform_api_call
from agent.turn_context import defer_until_sent
from agent.turn_retry_state import TurnRetryState
from run_agent import AIAgent


def test_admitted_turn_writes_follow_the_send_and_finish_before_the_call_returns():
    agent = object.__new__(AIAgent)
    agent.__dict__.update(
        _input_admitted=True, _disable_streaming=False, _base_url="https://provider.invalid/v1", provider="custom",
        api_mode="chat_completions", _has_stream_consumers=lambda: True, _pending_redirect=None,
        _pending_redirect_lock=threading.Lock(), session_id="s", platform="cli", model="m")
    events, persisted = [], threading.Event()
    defer_until_sent(agent, lambda: (events.append("title written"), persisted.set()))
    assert events == []  # queued, not run at turn start

    def stream(_kwargs, on_first_delta=None):
        events.append("request built")
        api_timing_start(agent)  # the send
        persisted.wait(5)  # the provider is thinking; the title lands meanwhile
        events.append("response")
        return SimpleNamespace(choices=[])

    agent._interruptible_streaming_api_call = stream
    perform_api_call(
        agent, api_kwargs={}, _original_api_kwargs={}, _llm_middleware_trace=[], _moa_prepared_request=None,
        _retry=TurnRetryState(), thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="r",
        effective_task_id="t", turn_id="u", interrupted=False)
    assert events == ["request built", "title written", "response"]
