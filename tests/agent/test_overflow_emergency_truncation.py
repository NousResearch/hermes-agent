"""Context-overflow failures must be recoverable, not permanently stuck sessions (#173101).

A provider context-length error carrying an explicit maximum is authoritative for the route:
it updates the resolved window and its persistent cache, and — when an overflow-triggered
compression aborts against that window — emergency truncation drops the oldest middle turns
so the next request has a chance to succeed. Without an explicit provider maximum the
fail-closed verdicts stand unchanged, and a compression pass that actually shrank the
history follows the normal restart path.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.conversation_compression import (
    context_compression_timed_out, mark_context_compression_timed_out,
    reset_context_compression_timeout_outcome,
)
from agent.model_metadata_cache import parse_context_limit_from_error

_LOCAL = "http://127.0.0.1:8082/v1"
# The incident's exact server wording (sglang, session 20261219_075329_5060562f): the first
# sentence carries the parenthesised maximum the older patterns could not see.
_SGLANG_ERROR = (
    "Input length (294579 tokens) exceeds the maximum allowed length (294329 tokens). "
    "This model's maximum context length is 294329 tokens on this server. "
    "Use a shorter input or enable --allow-auto-truncate."
)
_FIRST_SENTENCE_ONLY = "Input length (294579 tokens) exceeds the maximum allowed length (294329 tokens)."
# Same sglang wording at the parser's minimum plausible window: the incident proved the
# parse, and the 1,024-token floor (anti-false-positive) rules out smaller test limits.
_SMALL_LIMIT_ERROR = (
    "Input length (2224 tokens) exceeds the maximum allowed length (1024 tokens). "
    "This model's maximum context length is 1024 tokens on this server."
)


def _msg(role, n):
    return {"role": role, "content": f"{role}-{n}-" + "z" * 400}


def _history(pairs=6):
    """1 head + 2*pairs middle + 2 tail rows: distinct content per row keeps the estimator
    memo honest, and each user turn is a clean drop boundary."""
    messages = [_msg("system", 0), _msg("user", 1)]
    for i in range(2, 2 + 2 * pairs):
        messages.append(_msg("user" if i % 2 == 0 else "assistant", i))
    messages.extend([_msg("user", 100), _msg("assistant", 101)])
    return messages


def _recovery(*, attempts: int, compress, messages, limit=200_000, saved=None):
    from agent.turn_overflow import _Recovery

    def _update_model(**kwargs):
        if saved is not None:
            saved.append(kwargs)
        agent.context_compressor.context_length = kwargs.get("context_length", limit)

    agent = SimpleNamespace(
        model="m", provider="custom", base_url=_LOCAL, api_key="k", api_mode="chat_completions",
        tools=None, max_tokens=None, session_id="s", log_prefix="", _interrupt_requested=False,
        context_compressor=SimpleNamespace(context_length=limit, update_model=_update_model),
        _compress_context=compress,
        _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
        _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None,
        _persist_session=lambda *a: saved.append("persisted") if saved is not None else None,
        _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
        _adopt_nous_key_before_expiry=lambda: None,
    )
    return _Recovery(
        agent=agent, api_messages=messages, system_message="sys", active_system_prompt="sys",
        effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=messages,
        conversation_history=messages, approx_tokens=150_000, compression_attempts=attempts,
    )


def _aborting_pass(agent):
    """A no-progress overflow pass that aborts with zero committed chunks (the incident's
    ``commit_fence_cancelled`` shape): history timed out and nothing was dropped."""
    def _pass(msgs, system, **_kw):
        mark_context_compression_timed_out(agent)
        return msgs, system
    return _pass


# --- (a) an explicit maximum updates the resolved window and its persistent cache ---------


def test_sglang_first_sentence_maximum_is_parsed():
    assert parse_context_limit_from_error(_FIRST_SENTENCE_ONLY) == 294_329


@pytest.mark.parametrize("error,expected", [
    ("This model's maximum context length is 32000 tokens.", 32_000),
    ("The maximum allowed length of 128000 tokens was exceeded.", 128_000),
    ("prompt is too long: 150000 tokens", None),
    ("Rate limit exceeded: 100000 tokens per minute", None),
])
def test_parser_stays_conservative_without_an_explicit_window(error, expected):
    assert parse_context_limit_from_error(error) == expected


def test_incident_wording_reaches_the_emergency_truncation_path():
    """The full incident string (both sentences) parses and arms the emergency path — the
    regression's premise: the stuck session saw exactly this error shape."""
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    limit = 1_024
    incident_error = (
        "Input length (2224 tokens) exceeds the maximum allowed length (1024 tokens). "
        "This model's maximum context length is 1024 tokens on this server. "
        "Use a shorter input or enable --allow-auto-truncate."
    )
    st = _recovery(attempts=0, compress=None, messages=_history(pairs=8))
    st.agent._compress_context = _aborting_pass(st.agent)
    st.agent.context_compressor.context_length = 1_000_000  # the bogus /v1/models advertisement
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, incident_error)
    assert st.provider_reported_limit == limit
    # Adoption shrank the window, the aborted pass proved nothing, and the oversized
    # transcript was truncated to fit — a restart, never the pre-fix identical re-send.
    assert verdict.action == "break"
    assert retry.restart_with_compressed_messages is True
    from agent.model_metadata import estimate_messages_tokens_rough
    assert estimate_messages_tokens_rough(verdict.messages) <= limit


def test_provider_reported_limit_updates_resolved_window_and_cache():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    saved: list = []
    limit = 294_329
    messages = [_msg("system", 0), _msg("user", 1), _msg("user", 2), _msg("assistant", 3)]
    st = _recovery(attempts=0, compress=lambda msgs, system, **kw: (msgs, system), messages=messages, saved=saved)
    st.agent.context_compressor.context_length = 1_048_576  # the bogus /v1/models advertisement
    with patch("agent.model_metadata.save_provider_context_length") as save_mock:
        _recover_context_length(st, TurnRetryState(), _SGLANG_ERROR)
    save_mock.assert_called_once_with("m", _LOCAL, limit, "custom")
    assert st.agent.context_compressor.context_length == limit
    assert saved and any(k.get("context_length") == limit for k in saved if isinstance(k, dict)), saved
    assert st.provider_reported_limit == limit


def test_provider_confirmed_cache_row_survives_live_probe_reconciliation():
    from agent import model_metadata as mm
    from agent.model_metadata_cache import validate_cached_context_length

    with (
        patch.object(mm, "_get_context_cache_path", return_value=Path("/nonexistent/hermes-context-cache.yaml")),
        patch.object(mm, "_provider_confirmed_context_length", return_value=True),
        patch.object(mm, "_query_local_context_length", return_value=1_048_576) as probe,
    ):
        assert validate_cached_context_length("m", _LOCAL, 294_329, api_key="k") == 294_329
    probe.assert_not_called()


# --- (b) overflow + aborted compression -> emergency truncation fits the stated maximum ---


def test_aborted_overflow_compression_triggers_emergency_truncation():
    from agent.model_metadata import estimate_messages_tokens_rough
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    limit = 1024
    agent_messages = _history(pairs=8)
    agent_messages[0] = _msg("system", 0)  # system rows ride the tail's system_message, not the transcript
    st = _recovery(attempts=0, compress=None, messages=agent_messages)
    st.agent._compress_context = _aborting_pass(st.agent)
    st.agent.context_compressor.context_length = 1_000_000
    persisted: list = []
    st.agent._persist_session = lambda *a: persisted.append(a)
    warnings: list = []
    st.agent._buffer_vprint = lambda text, *a, **k: warnings.append(text)
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, _SMALL_LIMIT_ERROR)

    assert verdict.action == "break"
    assert retry.restart_with_compressed_messages is True
    assert st.provider_overflow_recovery_pending is True
    assert verdict.result is None
    estimate = estimate_messages_tokens_rough(st.messages)
    assert estimate + max(0, int(st.agent.max_tokens or 0)) <= limit
    assert estimate < estimate_messages_tokens_rough(agent_messages)
    assert st.messages[-1] == agent_messages[-1] and st.messages[0] == agent_messages[0]
    assert context_compression_timed_out(st.agent) is False
    assert persisted and persisted[0][0] is st.messages
    assert any("oldest" in w and f"{limit:,}" in w for w in warnings), warnings



def test_unfit_tail_fails_closed_instead_of_destroying_history():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=0, compress=None, messages=_history(pairs=4))
    st.agent._compress_context = _aborting_pass(st.agent)
    st.agent.context_compressor.context_length = 1_000_000
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, "Input length (2224 tokens) exceeds the maximum allowed length (50 tokens).")
    assert verdict.action == "return"
    assert verdict.result["failed"] is True
    assert verdict.result.get("compression_exhausted") is not True
    assert retry.restart_with_compressed_messages is False



def test_sglang_wording_reaches_the_recovery_path():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=0, compress=None, messages=_history(pairs=4))
    st.agent._compress_context = _aborting_pass(st.agent)
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, _SGLANG_ERROR)
    assert verdict.action == "return"
    assert verdict.result["failed"] is True
    assert verdict.result.get("compression_exhausted") is not True
    assert retry.restart_with_compressed_messages is False



# --- (c) the old stuck loop no longer occurs -----------------------------------------------


def test_no_identical_oversized_retry_after_aborted_overflow_compression():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    limit = 1024
    st = _recovery(attempts=0, compress=None, messages=_history(pairs=8))
    st.agent._compress_context = _aborting_pass(st.agent)
    st.agent.context_compressor.context_length = 1_000_000
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, _SMALL_LIMIT_ERROR)
    # Old behavior: a failed terminal ("continuing without compression") with the IDENTICAL
    # oversized messages -> every retry failed the same way, session permanently stuck.
    assert not (verdict.result and verdict.result.get("failed") is True and verdict.messages is st.messages)
    assert verdict.action == "break" and retry.restart_with_compressed_messages is True
    assert len(st.messages) < len(_history(pairs=8))



def test_overflow_without_explicit_maximum_keeps_terminal_verdicts():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    # No explicit provider maximum: truncation must not guess — the fail-closed verdict stands.
    st = _recovery(attempts=0, compress=None, messages=_history(pairs=8))
    st.agent._compress_context = _aborting_pass(st.agent)
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, "prompt is too long: 150000 tokens")
    assert verdict.action == "return"
    assert verdict.result["failed"] is True
    assert verdict.result.get("compression_exhausted") is not True
    assert retry.restart_with_compressed_messages is False
    assert verdict.messages is st.messages



# --- (d) the normal compression path is unaffected -----------------------------------------

def test_successful_compression_still_restarts_without_truncation():
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    messages = _history(pairs=4)
    shorter = messages[:3]
    st = _recovery(attempts=0, compress=lambda msgs, system, **kw: (shorter, system), messages=messages)
    retry = TurnRetryState()
    verdict = _recover_context_length(st, retry, "prompt is too long: 150000 tokens")
    assert verdict.action == "break"
    assert retry.restart_with_compressed_messages is True
    assert st.messages is shorter  # the compressed history, never a truncated tail
    assert verdict.result is None
