"""Quota-wall fail-fast (#117806): a usage-limit 429 whose provider-declared reset sits far
beyond the retry horizon must walk the fallback chain on the first failure instead of
burning every same-provider retry against an exhausted quota window. Transient throttles
(reset in seconds), hook opt-outs, and chain-less agents keep the existing behaviour."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.fallback_cooldown import quota_wall_failfast_due


class _FakeApiError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code
        self.message = message
        self.body = {"error": {"message": message, "type": "usage_limit_reached"}}


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "openai-codex"
    model = "gpt-5.6-sol"
    base_url = "https://chatgpt.com/backend-api/codex"
    _fallback_chain = [{"provider": "nous", "model": "deepseek/deepseek-v4.1-flash"}]
    _fallback_index = 0
    _credential_pool = None

    def __init__(self, *, pending: bool = True, check_defer: bool = False):
        self.activated: list[dict] = []
        self._pending = pending
        self._check_defer = check_defer
        # Real attribute, not the __getattr__ lambda: switch_deferred_by_reset
        # defaults this to False and would read the lambda as already-activated.
        self._fallback_activated = False

    def _has_pending_fallback(self):
        return self._pending

    def _try_activate_fallback(self, **kwargs):
        if self._check_defer:
            # Real veto from the fallback walk, without binding a new route.
            from agent.fallback_cooldown import switch_deferred_by_reset
            if switch_deferred_by_reset(self, kwargs.get("reason"), kwargs.get("reset_at")):
                return False
        self.activated.append(kwargs)
        return True

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(*, reset_delay_s: float | None, declines: bool = False, pending: bool = True, param_reset: bool = True, check_defer: bool = False):
    from agent.route_verdicts import route_visit
    from agent.turn_api_error import settle_unrecovered_error

    agent = _Agent(pending=pending, check_defer=check_defer)
    err = _FakeApiError(429, "The usage limit has been reached")
    reset_at = time.time() + reset_delay_s if reset_delay_s is not None else None
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429, provider="openai-codex",
        model=agent.model, message="The usage limit has been reached",
        retryable=True, should_fallback=not declines,
        error_context={"hook_declines_fallback": True} if declines else ({"reset_at": reset_at} if reset_at else {}),
    )
    retry = SimpleNamespace(
        image_shrink_retry_attempted=False, reasoning_mandatory_retry_visit=None,
        provider_stale_refresh_attempted=True, primary_recovery_attempted=False,
        restart_with_redirected_messages=False,
    )
    with patch("agent.conversation_loop._arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt), patch(
        "agent.turn_api_error.free_tier_cooldown_ends_turn", lambda *a, **k: False
    ), patch("agent.turn_api_error.compute_error_backoff", lambda *a, **k: 0), patch(
        "agent.turn_api_error.interruptible_backoff_sleep", lambda *a, **k: None
    ), patch("agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=429, error_msg=str(err),
            is_context_length_error=False, is_rate_limited=True, _is_zai_coding_overload=False,
            _provider="openai-codex", _base=agent.base_url, _model=agent.model, messages=[],
            api_messages=[], api_kwargs={}, active_system_prompt="", conversation_history=None,
            approx_tokens=10, retry_count=1, max_retries=3, compression_attempts=0, api_call_count=1,
            error_context={"reset_at": reset_at} if (param_reset and reset_at) else {},
        )
    return agent, verdict


def test_quota_wall_reset_far_out_activates_fallback_on_first_failure():
    agent, verdict = _settle(reset_delay_s=3600)
    assert verdict.action == "break"
    assert [c.get("reason") for c in agent.activated] == [FailoverReason.rate_limit]
    assert agent.activated[0].get("reset_at") is not None


def test_quota_wall_reset_from_classified_context_only_also_activates():
    # error_context param carries no reset; classified.error_context does (classifier path).
    agent, verdict = _settle(reset_delay_s=3600, param_reset=False)
    assert verdict.action == "break"
    assert agent.activated[0].get("reset_at") is not None


def test_transient_throttle_reset_keeps_retrying_primary():
    agent, verdict = _settle(reset_delay_s=30)
    assert agent.activated == []
    assert verdict.action == "fallthrough"


def test_hook_fallback_opt_out_vetoes_fail_fast():
    agent, verdict = _settle(reset_delay_s=3600, declines=True)
    assert agent.activated == []
    assert verdict.action == "fallthrough"


def test_no_pending_fallback_keeps_retrying_primary():
    agent, verdict = _settle(reset_delay_s=3600, pending=False)
    assert agent.activated == []
    assert verdict.action == "fallthrough"


@pytest.mark.parametrize(
    ("reason", "delay_s", "expected"),
    [
        (FailoverReason.rate_limit, 3600, True),
        (FailoverReason.rate_limit, 601, True),
        (FailoverReason.rate_limit, 600, False),
        (FailoverReason.rate_limit, 30, False),
        (FailoverReason.billing, 3600, True),
        (FailoverReason.upstream_rate_limit, 3600, True),
        (FailoverReason.overloaded, 3600, False),
        (FailoverReason.rate_limit, None, False),
    ],
)
def test_quota_wall_failfast_due_gating(reason, delay_s, expected):
    reset_at = time.time() + delay_s if delay_s is not None else None
    assert quota_wall_failfast_due(reason, reset_at) is expected


@pytest.mark.parametrize(
    ("configured", "delay_s", "expected"),
    [
        (7200, 3600, False),
        (7200, 7300, True),
        (10, 30, True),
        (0, 30, True),
        ("not-a-number", 3600, True),  # invalid config fails open to the 600 s default
        (-5, 3600, True),
    ],
)
def test_quota_wall_failfast_threshold_from_config(configured, delay_s, expected):
    reset_at = time.time() + delay_s
    with patch(
        "hermes_cli.config.load_config",
        return_value={"fallback": {"quota_wall_failfast_seconds": configured}},
    ):
        assert quota_wall_failfast_due(FailoverReason.rate_limit, reset_at) is expected


@pytest.mark.parametrize(
    ("delay_s", "expected_action"),
    [
        (3600, "fallthrough"),  # >600 fail-fast, but <7200 min-switch defer vetoes the walk
        (7300, "break"),  # past the defer too: fail-fast activates on the first failure
    ],
)
def test_min_switch_reset_seconds_vetoes_quota_wall_failfast(delay_s, expected_action):
    # The defer lives inside try_activate_fallback, so the settle-level fake runs the
    # real switch_deferred_by_reset gate (check_defer) instead of always-True.
    with patch(
        "hermes_cli.config.load_config",
        return_value={"fallback": {"min_switch_reset_seconds": 7200}},
    ):
        agent, verdict = _settle(reset_delay_s=delay_s, check_defer=True)
    assert verdict.action == expected_action
    assert bool(agent.activated) is (expected_action == "break")
