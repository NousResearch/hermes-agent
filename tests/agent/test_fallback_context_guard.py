"""KAN-489: Tests for model_unverified fast-fail, context-aware fallback skip, and
preflight/overflow fallback advance."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.chat_completion_helpers import _should_skip_fallback_candidate
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_overflow import recover_from_overflow
from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression


class _APIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize("status_code", [None, 400, 422, 503])
def test_model_unverified_classified_non_transient_fallback(status_code: int | None) -> None:
    msg = '{"error":{"message":"Model unverified or unavailable: gemini-3.5-flash-lite","type":"invalid_request_error","code":"model_unverified"}}'
    classified = classify_api_error(_APIError(msg, status_code), provider="custom", model="gemini-3.5-flash-lite")
    assert classified.retryable is False
    assert classified.should_fallback is True


def test_should_skip_fallback_candidate_by_context_headroom() -> None:
    agent = SimpleNamespace(
        provider="hybrid-proxy",
        model="gemini-3.5-flash-lite",
        base_url="http://127.0.0.1:8788/v1",
        _last_request_pressure_tokens=15500,
        _custom_providers=[
            {
                "name": "thaillm",
                "base_url": "http://127.0.0.1:8788/thaillm/v1",
                "models": {"typhoon-s-thaillm-8b-instruct": {"context_length": 16384}},
            }
        ],
    )
    fb = {"provider": "thaillm", "model": "typhoon-s-thaillm-8b-instruct"}
    fb_key = ("thaillm", "typhoon-s-thaillm-8b-instruct", "")

    # 15500 + 2048 > 16384 -> skip
    assert _should_skip_fallback_candidate(agent, fb, fb_key, "thaillm", "typhoon-s-thaillm-8b-instruct", set()) is True

    # Short prompt: 4000 + 2048 <= 16384 -> allow
    agent._last_request_pressure_tokens = 4000
    assert _should_skip_fallback_candidate(agent, fb, fb_key, "thaillm", "typhoon-s-thaillm-8b-instruct", set()) is False


def test_preflight_feasibility_value_error_advances_fallback() -> None:
    agent = SimpleNamespace(
        model="typhoon-s-thaillm-8b-instruct",
        provider="thaillm",
        compression_enabled=True,
        _has_pending_fallback=MagicMock(return_value=True),
        _try_activate_fallback=MagicMock(return_value=True),
        _compress_context=MagicMock(side_effect=ValueError("below minimum 64,000")),
        _emit_status=MagicMock(),
        iteration_budget=SimpleNamespace(refund=MagicMock()),
    )
    v = PreflightGateVerdict(
        action="fallthrough",
        pending_moa_prepared_request=None,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        active_system_prompt="sys",
        conversation_history=[],
        api_call_count=1,
        compression_attempts=0,
        final_response=None,
        failed=False,
        _turn_exit_reason="unknown",
        _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )
    compressor = SimpleNamespace(
        threshold_tokens=13926,
        context_length=16384,
        should_compress=MagicMock(return_value=True),
        get_active_compression_failure_cooldown=MagicMock(return_value=None),
    )

    out = run_preflight_compression(
        agent,
        v,
        compressor=compressor,
        request_pressure_tokens=16800,
        provider_overflow_preflight=False,
        defer_preflight=lambda _t: False,
        moa_prepared_request=None,
        system_message="sys",
        user_message="hi",
        max_compression_attempts=3,
        effective_task_id="t1",
    )
    assert out.action == "continue"
    agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.context_overflow)
