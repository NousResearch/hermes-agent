"""Non-retryable rate-limit / quota-allowance verdicts from a provider profile hook must:
- cascade immediately to the user's configured fallback chain (passing ``classified.error_context["reset_at"]``
  even when the exception has no HTTP response/body, and ignoring pool rotation when ``should_rotate_credential=False``),
- fail fast with zero same-provider retries when no fallback chain is configured (instead of looping through
  ``RETRYABLE_CLIENT_REASONS`` backoff),
- still keep transient rate-limit verdicts (``retryable=True``) on the backoff ladder, and
- mark ``quota_exhausted`` in ``error_context`` so auxiliary recovery benches the exhausted provider."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest

import providers
from providers.base import ProviderProfile

from agent.auxiliary_error_policy import PAYMENT_ERROR, Failure, benches_provider, fallback_label, same_key_retry
from agent.error_classifier import ClassifiedError, FailoverReason, classify_api_error
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_recovery import route_classified_error
from agent.turn_retry_state import TurnRetryState


class _CooldownError(Exception):
    """Simulates a cached local cooldown exception (no HTTP response or JSON body)."""

    status_code = 429
    response = None
    body = None

    def __init__(self, message: str):
        super().__init__(message)


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "example-ultra"
    model = "example-pro"
    base_url = "https://example.invalid/v1"
    _credential_pool = None

    def __init__(self, *, has_fallback: bool = True, pool: object = None):
        self._fallback_chain = [object()] if has_fallback else []
        self._fallback_index = 0
        self._credential_pool = pool
        self.activated: list[tuple[object, object]] = []
        self.statuses: list[str] = []

    def _has_pending_fallback(self):
        return self._fallback_index < len(self._fallback_chain)

    def _try_activate_fallback(self, **kwargs):
        if not self._has_pending_fallback():
            return False
        self.activated.append((kwargs.get("reason"), kwargs.get("reset_at")))
        self._fallback_index += 1
        return True

    def _buffer_diagnostic_status(self, text: str):
        self.statuses.append(text)

    def _summarize_api_error(self, error):
        return str(error)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _register_profile(name: str, classify):
    providers.register_provider(ProviderProfile(
        name=name, auth_type="oauth_external", base_url="https://example.invalid/v1",
        classify_api_error=classify,
    ))


def _unregister_profile(name: str):
    providers._REGISTRY.pop(name, None)
    providers._PROVIDER_LIST_CACHE = None


def test_nonretryable_rate_limit_hook_triggers_eager_fallback_with_classified_reset_at_and_skips_pool():
    reset_at = time.time() + 7200.0
    name = "example-ultra-eager"
    _register_profile(
        name,
        lambda error, **kw: {
            "reason": "rate_limit",
            "retryable": False,
            "should_rotate_credential": False,
            "should_fallback": True,
            "error_context": {"reset_at": reset_at},
        },
    )
    try:
        err = _CooldownError("Monthly allowance exhausted")
        classified = classify_api_error(err, provider=name, model="example-pro")
    finally:
        _unregister_profile(name)

    assert classified.reason is FailoverReason.rate_limit
    assert classified.retryable is False
    assert classified.should_fallback is True
    assert classified.error_context.get("hook_declines_rotation") is True
    assert classified.error_context.get("quota_exhausted") is True
    assert classified.error_context.get("reset_at") == reset_at

    # Even if a credential pool reports another key, hook_declines_rotation must not block eager fallback.
    agent = _Agent(has_fallback=True, pool=object())
    with patch("run_agent._pool_may_recover_from_rate_limit", return_value=True), patch(
        "agent.conversation_loop._arm_fallback_restart", lambda a, m, p, r: p
    ):
        verdict = route_classified_error(
            agent, err, classified, TurnRetryState(), error_msg=str(err), error_context={},
            recovered_with_pool=False, base_url=agent.base_url, model=agent.model, messages=[],
            api_messages=[], system_message=None, active_system_prompt="", conversation_history=None,
            retry_count=1, max_retries=3, compression_attempts=0, max_compression_attempts=2,
            api_call_count=1, effective_task_id=None,
        )

    assert verdict.action == "break"
    assert agent.activated == [(FailoverReason.rate_limit, reset_at)]


def test_nonretryable_rate_limit_without_fallback_fails_fast_instead_of_retrying():
    agent = _Agent(has_fallback=False)
    err = _CooldownError("Monthly allowance exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=True,
        error_context={"quota_exhausted": True},
    )
    terminal = {"final_response": "stopped", "terminal": True}
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False
    ), patch("agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: terminal), patch(
        "agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None
    ):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=429,
            error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
            _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
            _model=agent.model, messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=1, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )

    assert verdict.action == "return"
    assert verdict.result is terminal
    assert agent.activated == []


def test_nonretryable_rate_limit_in_settle_activates_fallback_with_classified_reset_at():
    reset_at = time.time() + 3600.0
    agent = _Agent(has_fallback=True)
    err = _CooldownError("Monthly allowance exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=True,
        error_context={"reset_at": reset_at, "quota_exhausted": True},
    )
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.conversation_loop._arm_fallback_restart", lambda a, m, p, r: p
    ), patch("agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=429,
            error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
            _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
            _model=agent.model, messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=1, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )

    assert verdict.action == "break"
    assert agent.activated == [(FailoverReason.rate_limit, reset_at)]


def test_retryable_rate_limit_without_fallback_still_falls_through_to_backoff():
    agent = _Agent(has_fallback=False)
    err = _CooldownError("Transient RPM limit")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=True, should_fallback=True,
    )
    verdict = settle_unrecovered_error(
        agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=429,
        error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
        _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
        _model=agent.model, messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
        conversation_history=None, approx_tokens=10, retry_count=1, max_retries=3,
        compression_attempts=0, api_call_count=1,
    )

    assert verdict.action == "fallthrough"
    assert agent.activated == []


def test_hook_declining_fallback_still_vetoes_nonretryable_rate_limit_fallback():
    agent = _Agent(has_fallback=True)
    err = _CooldownError("Quota exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=False,
        error_context={"hook_declines_fallback": True},
    )
    terminal = {"final_response": "stopped", "terminal": True}
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False
    ), patch("agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: terminal), patch(
        "agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None
    ):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=429,
            error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
            _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
            _model=agent.model, messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=1, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )

    assert verdict.action == "return"
    assert agent.activated == []


def test_auxiliary_policy_benches_and_falls_back_on_nonretryable_rate_limit_hook():
    name = "example-ultra-aux"
    _register_profile(
        name,
        lambda error, **kw: {
            "reason": "rate_limit",
            "retryable": False,
            "should_rotate_credential": False,
            "should_fallback": True,
        },
    )
    try:
        resp = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid/v1/chat"))
        err = openai.RateLimitError("Monthly allowance exhausted", response=resp, body={"error": {"message": "allowance"}})
        verdict = classify_api_error(err, provider=name, model="example-lite")
    finally:
        _unregister_profile(name)

    assert same_key_retry(verdict) is False
    assert benches_provider(verdict) is True
    assert fallback_label(Failure(err, verdict)) == PAYMENT_ERROR
