"""A subagent's own model calls are labelled ``call_role="delegated"`` in relay metadata on every path
(chat completions, streaming chat, Codex Responses stream); the marker is ``_delegate_depth > 0``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent import relay_llm


@pytest.mark.parametrize(("depth", "fallback_index", "role"), [
    (0, 0, "primary"), (0, 1, "fallback"), (1, 0, "delegated"), (2, 1, "delegated"),
])
def test_model_call_role_reads_the_delegate_depth(depth, fallback_index, role):
    agent = SimpleNamespace(_delegate_depth=depth, _fallback_index=fallback_index)
    assert relay_llm.model_call_role(agent) == role


def test_streaming_chat_metadata_labels_a_subagent_delegated():
    from agent.chat_completion_helpers import _relay_stream_metadata

    agent = SimpleNamespace(_delegate_depth=1, _fallback_index=0, _current_api_request_id="req")
    assert _relay_stream_metadata(agent, "chat_completions")["call_role"] == "delegated"


class _StopAtRelay(Exception):
    pass


def test_codex_stream_metadata_labels_a_subagent_delegated(monkeypatch):
    from agent.codex_runtime import run_codex_stream

    seen = []

    def _stream(*_args, metadata=None, **_kwargs):
        seen.append(metadata)
        raise _StopAtRelay

    monkeypatch.setattr(relay_llm, "stream", _stream)
    agent = SimpleNamespace(
        _interrupt_requested=False, _current_api_request_id="req", _fallback_index=0, _delegate_depth=1,
        model="gpt-5.6-sol", provider="openai-codex", session_id="", _client_log_context=lambda: "",
        _buffer_diagnostic_status=lambda message: None,
    )
    with pytest.raises(_StopAtRelay):
        run_codex_stream(agent, {"model": "gpt-5.6-sol"}, client=SimpleNamespace(responses=SimpleNamespace()))
    assert seen and seen[0]["call_role"] == "delegated"


def test_chat_completion_call_metadata_labels_a_subagent_delegated(monkeypatch):
    from agent import turn_api_call
    from hermes_cli import middleware

    seen = []

    def _execute(request, callback, *, metadata, **_kwargs):
        seen.append(metadata)
        return SimpleNamespace(choices=[])

    monkeypatch.setattr(turn_api_call, "_should_stream", lambda agent: False)
    monkeypatch.setattr(middleware, "run_llm_execution_middleware", lambda kwargs, call, **_kw: call(kwargs))
    monkeypatch.setattr(relay_llm, "execute", _execute)
    agent = SimpleNamespace(
        api_mode="chat_completions", session_id="s", provider="custom", model="m", platform="cli", base_url="",
        _delegate_depth=1, _fallback_index=0, _interruptible_api_call=lambda kwargs: None,
        _has_pending_redirect=lambda: False,
    )
    verdict = turn_api_call.perform_api_call(
        agent, api_kwargs={"model": "m"}, _original_api_kwargs={"model": "m"}, _llm_middleware_trace=[],
        _moa_prepared_request=None, _retry=SimpleNamespace(), thinking_spinner=None, retry_count=0,
        api_call_count=0, api_request_id="req", effective_task_id=None, turn_id="turn", interrupted=False,
    )
    assert verdict.action == "fallthrough"
    assert seen == [{"api_mode": "chat_completions", "api_request_id": "req", "call_role": "delegated", "retry_count": 0}]
