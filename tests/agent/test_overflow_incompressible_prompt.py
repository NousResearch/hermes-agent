"""An overflow the transcript cannot explain names the incompressible prompt floor.

When the messages are a sliver of the window but the assembled request (system prompt + tool
schemas + output runway) still meets it, compression can only no-op and the generic path ends with
"the conversation is too long (150 tokens)". That blames the conversation for a window that the
prompt floor already fills, and the gateway then auto-resets the session on every attempt. The
recovery must name the floor, state the real figures, and keep the session.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.turn_overflow import _INCOMPRESSIBLE_TRANSCRIPT_FRACTION, _recover_context_length
from agent.turn_retry_state import TurnRetryState

_WINDOW = 65_536
# llama.cpp's exact body shape from the field report (n_ctx = the pinned 65,536 window).
_LLAMA_OVERFLOW = (
    "Error code: 400 - {'error': {'code': 400, 'message': 'request (130944 tokens) exceeds the "
    "available context size (65536 tokens), try increasing it', 'type': 'exceed_context_size_error', "
    "'n_prompt_tokens': 130944, 'n_ctx': 65536}}"
)


def _recovery(messages, *, window=_WINDOW, request_tokens=130_944, compress_calls=None):
    from agent.turn_overflow import _Recovery

    def _compress(msgs, system, **_kw):
        if compress_calls is not None:
            compress_calls.append(len(msgs))
        return msgs, system

    agent = SimpleNamespace(
        model="inkling2", provider="custom", base_url="http://kuppam:8080/v1", api_key="k",
        api_mode="chat_completions", tools=None, max_tokens=None, session_id="s", log_prefix="",
        _interrupt_requested=False,
        context_compressor=SimpleNamespace(context_length=window, update_model=lambda **kw: None),
        _compress_context=_compress,
        _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
        _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None,
        _persist_session=lambda *a: None,
        _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
    )
    st = _Recovery(
        agent=agent, api_messages=messages, system_message="sys", active_system_prompt="sys",
        effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=messages,
        conversation_history=messages, approx_tokens=request_tokens, compression_attempts=0,
    )
    st.request_tokens = lambda: request_tokens  # type: ignore[method-assign]
    return st


def _tiny_transcript():
    # The model-switch note that opened the failing session: ~150 tokens of messages.
    return [{"role": "user", "content": "[Note: model was just switched to inkling2]"}]


def test_prompt_floor_overflow_names_the_floor_and_keeps_the_session():
    calls: list[int] = []
    st = _recovery(_tiny_transcript(), compress_calls=calls)

    result = _recover_context_length(st, TurnRetryState(), _LLAMA_OVERFLOW).result

    assert result["failed"] is True
    # Nothing worth compressing: the pass must never run.
    assert calls == []
    # The session is NOT marked exhausted, so the gateway does not auto-reset it on every attempt.
    assert not result.get("compression_exhausted")
    assert result["failure_reason"] == "format_error"
    response = result["final_response"]
    assert "system prompt and enabled tool schemas" in response
    assert "65,536-token window" in response
    # It must not blame the conversation for a prompt-floor overflow.
    assert "conversation is too long" not in response


def test_prompt_floor_threshold_is_the_shared_estimator():
    # Just over the transcript share: the messages are large enough to be worth compressing, so the
    # floor branch must NOT fire and the normal compression pass runs.
    big = [{"role": "user", "content": "x" * int(_WINDOW * _INCOMPRESSIBLE_TRANSCRIPT_FRACTION * 4) + "y" * 4_000}]
    calls: list[int] = []
    st = _recovery(big, compress_calls=calls)

    _recover_context_length(st, TurnRetryState(), _LLAMA_OVERFLOW)

    assert calls, "a compressible transcript must still go through compression"


@pytest.mark.parametrize("request_tokens", [10_000, _WINDOW - 1])
def test_request_under_the_window_is_not_a_floor_overflow(request_tokens):
    calls: list[int] = []
    st = _recovery(_tiny_transcript(), request_tokens=request_tokens, compress_calls=calls)

    _recover_context_length(st, TurnRetryState(), _LLAMA_OVERFLOW)

    assert calls, "an under-window request must follow the normal overflow path"
