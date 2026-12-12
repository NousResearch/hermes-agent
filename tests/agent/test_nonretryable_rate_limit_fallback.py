"""Non-retryable rate-limit / quota-allowance verdicts from a provider profile hook must:
- cascade immediately to the user's configured fallback chain (preferring a valid future
  ``classified.error_context["reset_at"]`` even when the exception has no HTTP response/body
  or carries a shorter HTTP Retry-After, ignoring pool rotation when ``should_rotate_credential=False``,
  and never deferring via ``fallback.min_switch_reset_seconds``),
- fail fast with zero same-provider retries when no fallback chain is configured (with clear
  usage-limit chat copy and ``failure_resets_at`` stamped on both turn results and exception
  error surfaces),
- still keep transient rate-limit verdicts (``retryable=True``) on the backoff ladder, and
- mark ``quota_exhausted`` in ``error_context`` unless explicitly overridden by the hook."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

import providers
import run_agent  # Module-level import avoids lazy home_io_guard trips in isolated runs.
from providers.base import ProviderProfile

from agent.auxiliary_error_policy import (
    PAYMENT_ERROR,
    Failure,
    benches_provider,
    fallback_label,
    ladder_accepts,
    same_key_retry,
)
from agent.error_classifier import ClassifiedError, FailoverReason, classify_api_error
from agent.error_surface import build_error_surface_from_exception
from agent.fallback_cooldown import merge_classified_reset_context, resolve_limit_reset_epoch
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_failure_copy import exhausted_copy, nonretryable_copy
from agent.turn_recovery import (
    fallback_reset_at,
    limit_reset_epoch,
    max_retries_exhausted_result,
    nonretryable_client_error_result,
    reset_hint,
    route_classified_error,
)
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
        self.activated: list[tuple[object, object, object]] = []
        self.statuses: list[str] = []

    def _has_pending_fallback(self):
        return self._fallback_index < len(self._fallback_chain)

    def _try_activate_fallback(self, **kwargs):
        if not self._has_pending_fallback():
            return False
        self.activated.append((kwargs.get("reason"), kwargs.get("reset_at"), kwargs.get("retryable")))
        self._fallback_index += 1
        return True

    def _extract_api_error_context(self, error):
        return {}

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


def _real_agent_with_fallback():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = run_agent.AIAgent(
            api_key="test-key", provider="example-ultra", base_url="https://example.invalid/v1",
            model="example-pro", quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": "openai-codex", "model": "gpt-5.5"}],
        )
    agent.client = None
    return agent


def _fallback_client():
    client = SimpleNamespace(base_url="https://chatgpt.com/backend-api/codex", api_key="fb-key")
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda *a, **k: None))
    return client


def test_fallback_reset_at_prefers_valid_future_classified_over_raw_and_ignores_invalid():
    now = time.time()
    hook_reset = now + 7200.0
    header_reset = now + 30.0
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model="example-pro",
        message="quota", retryable=False, should_fallback=True,
        error_context={"reset_at": hook_reset, "hook_sets_reset_at": True},
    )
    assert fallback_reset_at({"reset_at": header_reset}, classified) == hook_reset

    # Built-in (non-hooked) verdicts defer exclusively to error_context so generic header precedence
    # and error-extraction isolation stay unchanged (never injecting built-in reset_at on empty context).
    builtin_cls = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="anthropic", model="claude",
        message="rate limit", retryable=True, should_fallback=True, error_context={"reset_at": hook_reset},
    )
    assert fallback_reset_at({"reset_at": header_reset}, builtin_cls) == header_reset
    assert fallback_reset_at({}, builtin_cls) is None
    assert resolve_limit_reset_epoch(None, builtin_cls) is None
    assert merge_classified_reset_context({"reset_at": header_reset, "status_code": 429}, builtin_cls) == {
        "reset_at": header_reset,
        "status_code": 429,
    }
    assert merge_classified_reset_context({"status_code": 429}, builtin_cls) == {"status_code": 429}

    # Non-finite / boolean / negative raw values in error_context must never escape resolve_limit_reset_epoch.
    for non_finite in ("inf", "-inf", "nan", float("inf"), float("-inf"), float("nan"), True, -5, "-5"):
        assert resolve_limit_reset_epoch({"reset_at": non_finite}, None) is None

    # Omitted reset_at falls back to error_context["reset_at"].
    omitted_cls = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model="example-pro",
        message="quota", retryable=False, should_fallback=True, error_context={"quota_exhausted": True},
    )
    assert fallback_reset_at({"reset_at": header_reset}, omitted_cls) == header_reset
    assert resolve_limit_reset_epoch({"reset_at": header_reset}, omitted_cls) == header_reset

    # Empty, unparseable, boolean, non-finite, or already-elapsed classified reset_at falls back to error_context.
    for bad in ("", "not-a-timestamp", True, float("inf"), now - 10.0):
        bad_cls = ClassifiedError(
            reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model="example-pro",
            message="quota", retryable=False, should_fallback=True,
            error_context={"reset_at": bad, "hook_sets_reset_at": True},
        )
        assert fallback_reset_at({"reset_at": header_reset}, bad_cls) == header_reset
        assert fallback_reset_at({"reset_at": ""}, bad_cls) is None

    # Explicit reset_at=None suppresses generic HTTP Retry-After / text-scraped fallback everywhere.
    suppressed_cls = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model="example-pro",
        message="quota", retryable=False, should_fallback=False, error_context={"reset_at": None},
    )
    assert fallback_reset_at({"reset_at": header_reset}, suppressed_cls) is None
    assert resolve_limit_reset_epoch({"reset_at": header_reset}, suppressed_cls) is None
    merged_suppressed = merge_classified_reset_context(
        {"reset_at": header_reset, "resets_at": header_reset, "retry_until": header_reset, "status_code": 429,
         "message": "Monthly allowance reached. Please retry in 30s."},
        suppressed_cls,
    )
    assert merged_suppressed == {
        "status_code": 429,
        "message": "Monthly allowance reached. Please retry in 30s.",
        "suppress_reset_at": True,
    }
    from agent.credential_pool_errors import _normalize_error_context
    assert "reset_at" not in _normalize_error_context(merged_suppressed)
    assert merge_classified_reset_context(
        {"reset_at": header_reset, "resets_at": header_reset, "status_code": 429}, classified,
    ) == {
        "reset_at": hook_reset,
        "status_code": 429,
    }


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
    with patch.object(run_agent, "_pool_may_recover_from_rate_limit", return_value=True), patch(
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
    assert agent.activated == [(FailoverReason.rate_limit, reset_at, False)]


def test_route_classified_error_respects_hook_declines_fallback():
    agent = _Agent(has_fallback=True)
    err = _CooldownError("Quota exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=False,
        error_context={"hook_declines_fallback": True},
    )
    verdict = route_classified_error(
        agent, err, classified, TurnRetryState(), error_msg=str(err), error_context={},
        recovered_with_pool=False, base_url=agent.base_url, model=agent.model, messages=[],
        api_messages=[], system_message=None, active_system_prompt="", conversation_history=None,
        retry_count=1, max_retries=3, compression_attempts=0, max_compression_attempts=2,
        api_call_count=1, effective_task_id=None,
    )
    assert verdict.action == "fallthrough"
    assert agent.activated == []


def test_real_try_activate_fallback_arms_classified_cooldown_and_ignores_min_switch_deferral_when_nonretryable():
    agent = _real_agent_with_fallback()
    base_now = 1_800_000_000.0
    reset_at = base_now + 60.0
    with (
        patch("agent.auxiliary_client.resolve_provider_client", return_value=(_fallback_client(), "gpt-5.5")),
        patch("hermes_cli.config.load_config", return_value={"fallback": {"min_switch_reset_seconds": 600}}),
        patch("agent.fallback_cooldown.time.time", return_value=base_now),
        patch("hermes_time.deadline_clock", return_value=500.0),
    ):
        # Non-retryable rate_limit must NOT be deferred by min_switch_reset_seconds (no retry loop follows).
        activated = agent._try_activate_fallback(
            reason=FailoverReason.rate_limit, reset_at=reset_at, retryable=False,
        )

    assert activated is True
    assert agent.model == "gpt-5.5"
    assert agent._rate_limited_until == 560.0


def test_nonretryable_rate_limit_without_fallback_fails_fast_with_quota_copy_and_reset_stamp():
    reset_at = time.time() + 5400.0
    agent = _Agent(has_fallback=False)
    err = _CooldownError("Monthly allowance exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=True,
        error_context={"quota_exhausted": True, "reset_at": reset_at, "hook_sets_reset_at": True},
    )
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.turn_api_error.settle_delivered_partial", lambda *a, **k: ""
    ), patch("agent.fallback_cooldown._mark_entitlement_rejected_model", lambda *a, **k: None):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=TurnRetryState(), status_code=429,
            error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
            _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
            _model=agent.model, messages=[], api_messages=[], api_kwargs=None, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=1, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )

    assert verdict.action == "return"
    assert agent.activated == []
    assert verdict.result["failure_reason"] == "rate_limit"
    assert verdict.result["failure_retryable"] is False
    assert verdict.result["failure_resets_at"] == reset_at
    assert "usage or quota limit" in verdict.result["final_response"].lower()
    assert "Limit resets at" in verdict.result["final_response"]
    assert limit_reset_epoch(agent, err, classified=classified) == reset_at


def test_error_surface_from_exception_stamps_classified_reset_at_on_cached_cooldown():
    reset_at = time.time() + 4800.0
    name = "example-ultra-surface"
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
        err = _CooldownError("Monthly allowance refreshes in 1h 20m")
        surface = build_error_surface_from_exception(err, provider=name, model="example-pro")
    finally:
        _unregister_profile(name)

    assert surface is not None
    assert surface["code"] == "rate_limit"
    assert surface["retryable"] is False
    assert surface["resets_at"] == reset_at


def test_nonretryable_rate_limit_in_settle_activates_fallback_with_classified_reset_at():
    reset_at = time.time() + 3600.0
    agent = _Agent(has_fallback=True)
    err = _CooldownError("Monthly allowance exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=True,
        error_context={"reset_at": reset_at, "quota_exhausted": True, "hook_sets_reset_at": True},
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
    assert agent.activated == [(FailoverReason.rate_limit, reset_at, False)]


def test_retry_exhaustion_in_settle_propagates_classified_reset_at_and_never_defers():
    reset_at = time.time() + 1800.0
    agent = _Agent(has_fallback=True)
    err = _CooldownError("Transient RPM limit")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=True, should_fallback=True,
        error_context={"reset_at": reset_at, "hook_sets_reset_at": True},
    )
    retry = TurnRetryState()
    retry.primary_recovery_attempted = True
    with patch("agent.conversation_loop._arm_fallback_restart", lambda a, m, p, r: p):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=429,
            error_msg=str(err), error_context={}, is_context_length_error=False, is_rate_limited=True,
            _is_zai_coding_overload=False, _provider="example-ultra", _base=agent.base_url,
            _model=agent.model, messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=3, max_retries=3,
            compression_attempts=0, api_call_count=3,
        )

    assert verdict.action == "break"
    assert agent.activated == [(FailoverReason.rate_limit, reset_at, False)]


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
        "agent.turn_api_error.settle_delivered_partial", lambda *a, **k: ""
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


def test_hook_explicit_quota_exhausted_false_is_preserved():
    name = "example-ultra-explicit-false"
    _register_profile(
        name,
        lambda error, **kw: {
            "reason": "rate_limit",
            "retryable": False,
            "should_fallback": True,
            "error_context": {"quota_exhausted": False},
        },
    )
    try:
        err = _CooldownError("Non-quota non-retryable limit")
        verdict = classify_api_error(err, provider=name, model="example-pro")
    finally:
        _unregister_profile(name)

    assert verdict.error_context.get("quota_exhausted") is False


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


def test_nonretryable_client_error_result_renders_usage_limit_copy_directly():
    reset_at = time.time() + 900.0
    agent = _Agent(has_fallback=False)
    err = _CooldownError("Quota exhausted")
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message=str(err), retryable=False, should_fallback=True,
        error_context={"reset_at": reset_at, "hook_sets_reset_at": True},
    )
    result = nonretryable_client_error_result(
        agent, err, classified, status_code=429, api_kwargs=None, api_messages=[],
        messages=[], conversation_history=None, api_call_count=1, approx_tokens=10,
        provider="example-ultra", base_url=agent.base_url, model=agent.model,
    )
    assert "usage or quota limit" in result["final_response"].lower()
    assert "hermes fallback add" in result["final_response"]
    assert result["failure_resets_at"] == reset_at


def test_explicit_reset_at_none_suppresses_short_retry_after_and_declined_fallback_copy():
    name = "example-ultra-no-fallback"
    _register_profile(
        name,
        lambda error, **kw: {
            "reason": "rate_limit",
            "retryable": False,
            "should_rotate_credential": False,
            "should_fallback": False,
            "error_context": {"quota_exhausted": True, "reset_at": None},
        },
    )
    try:
        resp = httpx.Response(
            429,
            headers={"Retry-After": "30"},
            request=httpx.Request("POST", "https://example.invalid/v1/chat"),
        )
        err = openai.RateLimitError(
            "You've reached your monthly allowance. Use an API key or wait for it to reset.",
            response=resp,
            body={"error": {"message": "monthly allowance reached"}},
        )
        classified = classify_api_error(err, provider=name, model="example-pro")
        surface = build_error_surface_from_exception(err, provider=name, model="example-pro")
    finally:
        _unregister_profile(name)

    assert classified.reason is FailoverReason.rate_limit
    assert classified.retryable is False
    assert classified.should_fallback is False
    assert classified.error_context.get("hook_declines_fallback") is True
    assert classified.error_context.get("quota_exhausted") is True
    assert "reset_at" in classified.error_context and classified.error_context["reset_at"] is None

    # Surface and reset_hint must NOT scrape the short Retry-After: 30 header into a 1m countdown.
    assert surface is not None
    assert surface["code"] == "rate_limit"
    assert surface["retryable"] is False
    assert "resets_at" not in surface
    assert reset_hint(err, classified=classified) == ""

    # Auxiliary policy must stop immediately without rotating or failing over to another provider.
    assert same_key_retry(classified) is False
    assert benches_provider(classified) is True
    assert fallback_label(Failure(err, classified)) is None
    assert ladder_accepts(Failure(err, classified)) is False

    # Terminal turn result must omit failure_resets_at, "Limit resets at", and misleading "hermes fallback add".
    agent = _Agent(has_fallback=True)
    agent._extract_api_error_context = lambda e: {"reset_at": time.time() + 30.0}
    result = nonretryable_client_error_result(
        agent, err, classified, status_code=429, api_kwargs=None, api_messages=[],
        messages=[], conversation_history=None, api_call_count=1, approx_tokens=10,
        provider=name, base_url=agent.base_url, model=agent.model,
    )
    assert "failure_resets_at" not in result
    assert "Limit resets at" not in result["final_response"]
    assert "hermes fallback add" not in result["final_response"]
    assert "usage or quota limit" in result["final_response"].lower()
    assert "Provider said:" in result["final_response"]

    # Direct nonretryable_copy check.
    copy = nonretryable_copy(classified, provider=name, model="example-pro", summary="monthly allowance reached")
    assert "hermes fallback add" not in copy
    assert "Provider said: monthly allowance reached" in copy


def test_max_retries_exhausted_honors_classified_reset_hint_and_declined_fallback_copy():
    now = time.time()
    agent = _Agent(has_fallback=True)
    emitted: list[str] = []
    agent._emit_diagnostic_status = lambda text: emitted.append(str(text))
    resp = httpx.Response(
        429,
        headers={"Retry-After": "30"},
        request=httpx.Request("POST", "https://example.invalid/v1/chat"),
    )
    err = openai.RateLimitError("Rate limit hit", response=resp, body={"error": {"message": "Rate limit hit"}})

    # 1. Explicit reset_at=None + hook_declines_fallback=True omits both bogus reset hint and fallback add hint.
    declined = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message="Rate limit hit", retryable=True, should_fallback=False,
        error_context={"hook_declines_fallback": True, "reset_at": None},
    )
    agent._extract_api_error_context = lambda e: {"reset_at": now + 30.0}
    res_declined = max_retries_exhausted_result(
        agent, err, declined, attempts=2, is_rate_limited=True, error_msg="rate limit hit",
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None,
        api_call_count=2, approx_tokens=10, provider="example-ultra", base_url=agent.base_url, model=agent.model,
    )
    assert "hermes fallback add" not in res_declined["final_response"]
    assert "failure_resets_at" not in res_declined
    assert "resets in" not in emitted[-1].lower()

    # 2. Classified future hook reset_at overrides short HTTP Retry-After in reset_hint and exhausted status.
    classified_future = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="example-ultra", model=agent.model,
        message="Rate limit hit", retryable=True, should_fallback=True,
        error_context={"reset_at": now + 7260.0, "hook_sets_reset_at": True},
    )
    assert reset_hint(err, classified=classified_future).startswith("~2h")
    copy_with_fallback = exhausted_copy(
        "rate_limit", label="Example", attempts=2, summary="Rate limit hit", allow_fallback_hint=True,
    )
    copy_without_fallback = exhausted_copy(
        "rate_limit", label="Example", attempts=2, summary="Rate limit hit", allow_fallback_hint=False,
    )
    assert "hermes fallback add" in copy_with_fallback
    assert "hermes fallback add" not in copy_without_fallback


def test_rate_limit_reset_seconds_prefers_header_over_body_retry_after():
    from agent.error_classifier import _rate_limit_reset_seconds

    assert _rate_limit_reset_seconds("rate limited", {"retry_after": 168}, {"retry-after": "5"}) == 5.0
    assert _rate_limit_reset_seconds("rate limited", {"retry_after": 168}, {}) == 168.0


def test_plugin_verdict_propagates_hook_sets_reset_at_and_explicit_suppression():
    reset_at = time.time() + 3600.0
    err = _CooldownError("Quota exhausted")
    with patch(
        "hermes_cli.plugins.get_plugin_error_classification",
        return_value={"reason": FailoverReason.rate_limit, "retryable": False, "should_fallback": False, "error_context": {"reset_at": reset_at}},
    ):
        verdict = classify_api_error(err, provider="plugin-provider", model="example-pro")
    assert verdict.error_context.get("hook_sets_reset_at") is True
    assert verdict.error_context.get("reset_at") == reset_at
    assert verdict.error_context.get("quota_exhausted") is True
    assert verdict.error_context.get("hook_declines_fallback") is True

    with patch(
        "hermes_cli.plugins.get_plugin_error_classification",
        return_value={"reason": FailoverReason.rate_limit, "retryable": False, "should_fallback": False, "error_context": {"reset_at": None}},
    ):
        suppressed = classify_api_error(err, provider="plugin-provider", model="example-pro")
    assert suppressed.error_context.get("hook_sets_reset_at") is True
    assert "reset_at" in suppressed.error_context and suppressed.error_context["reset_at"] is None


def test_content_policy_cli_hint_respects_hook_declines_fallback():
    agent = _Agent(has_fallback=True)
    vprints: list[str] = []
    agent._vprint = lambda text, **kw: vprints.append(str(text))
    err = _CooldownError("Safety filter refused")
    classified = ClassifiedError(
        reason=FailoverReason.content_policy_blocked, status_code=400, provider="example-ultra",
        model=agent.model, message=str(err), retryable=False, should_fallback=False,
        error_context={"hook_declines_fallback": True},
    )
    with patch(
        "agent.conversation_loop._content_policy_blocked_result",
        lambda *a, **k: {"final_response": "blocked", "failed": True},
    ):
        nonretryable_client_error_result(
            agent, err, classified, status_code=400, api_kwargs=None, api_messages=[],
            messages=[], conversation_history=None, api_call_count=1, approx_tokens=10,
            provider="example-ultra", base_url=agent.base_url, model=agent.model,
        )
    assert not any("hermes fallback add" in line for line in vprints)
