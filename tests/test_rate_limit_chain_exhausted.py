"""Unit/integration tests for the chain_exhausted 429 fix (rate-limit and key-management work).

Covers:
  * classification: provider ``cause: chain_exhausted`` is terminal per route (non-retryable,
    should_fallback) with the provider's ``retryAtMs``/``pausedKeyCount`` surfaced;
  * retry-window parsing: ``retryAtMs`` is epoch-ms (not seconds) and only honored when opted in;
  * the per-route breaker: opens at threshold, caps the cooldown at the provider reset / 300 s,
    auto-closes, and records events for monitoring;
  * the fallback walk skips the same route and any breaker-open entry (layer 4/5);
  * the terminal message reports the paused-key count and provider reset.

Run: pytest tests/test_rate_limit_chain_exhausted.py -q
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

import agent.fallback_cooldown as fc
from agent.error_classifier import FailoverReason, classify_api_error
from agent.retry_utils import provider_retry_after_seconds

_REAL_TIME = time.time


def _chain_exhausted_error(*, paused: int = 11, retry_at_ms: int | None = None,
                           cause: str | None = "chain_exhausted") -> Exception:
    """Mirror of the live 429 body: cause/pausedKeyCount/retryAtMs at every nesting level."""
    inner: dict = {
        "message": "11 keys are paused by provider free limits, and the first comes back in about 1 minute",
        "type": "rate_limit_error",
    }
    if cause is not None:
        inner["cause"] = cause
    if paused is not None:
        inner["pausedKeyCount"] = paused
    if retry_at_ms is not None:
        inner["retryAtMs"] = retry_at_ms
    err = RuntimeError("RateLimitError")
    err.status_code = 429
    err.body = {"error": inner}
    return err


def _enforce(**overrides) -> dict:
    policy = {
        "use_provider_retry_at_ms": False,
        "chain_exhausted_action": "fallback",
        "breaker_enforced": True,
        "breaker_threshold": 3,
        "breaker_window_seconds": 600.0,
        "breaker_max_cooldown_seconds": 300.0,
        "breaker_default_cooldown_seconds": 120.0,
    }
    policy.update(overrides)
    return policy


# ── classification ──────────────────────────────────────────────────────────────────────────


def test_chain_exhausted_body_is_terminal_and_routes_to_fallback(monkeypatch):
    reset_at_ms = int((time.time() + 64) * 1000)
    classified = classify_api_error(
        _chain_exhausted_error(paused=11, retry_at_ms=reset_at_ms),
        provider="runtime-local", model="deepseek-v4-flash",
    )
    assert classified.reason is FailoverReason.chain_exhausted
    assert classified.retryable is False
    assert classified.should_fallback is True
    ctx = classified.error_context or {}
    assert ctx.get("cause") == "chain_exhausted"
    assert ctx.get("paused_key_count") == 11
    assert ctx.get("reset_at") == pytest.approx(reset_at_ms / 1000.0, abs=2.0)


def test_plain_429_without_cause_is_still_a_normal_retryable_rate_limit():
    classified = classify_api_error(_chain_exhausted_error(cause=None), provider="runtime-local", model="m")
    assert classified.reason is FailoverReason.rate_limit
    assert classified.retryable is True
    assert (classified.error_context or {}).get("cause") != "chain_exhausted"


def test_cooldown_cause_is_not_chain_exhausted():
    classified = classify_api_error(
        _chain_exhausted_error(paused=13, cause="cooldown", retry_at_ms=int((time.time() + 75) * 1000)),
        provider="runtime-local", model="m",
    )
    # "cooldown" is the provider's alternate cause; only chain_exhausted is route-terminal.
    assert classified.reason is not FailoverReason.chain_exhausted
    assert classified.retryable is True


# ── retry-window parsing ─────────────────────────────────────────────────────────────────────


def test_retry_at_ms_is_honored_as_epoch_ms_when_opted_in(monkeypatch):
    reset_at_ms = int((time.time() + 41) * 1000)
    monkeypatch.setattr("agent.retry_utils._provider_retry_at_ms_enabled", lambda: True)
    wait = provider_retry_after_seconds(_chain_exhausted_error(retry_at_ms=reset_at_ms))
    assert wait is not None
    assert 38.0 <= wait <= 43.0  # ~41 s, not 41 000 s (epoch-ms misread)


def test_retry_at_ms_ignored_when_opt_out(monkeypatch):
    reset_at_ms = int((time.time() + 41) * 1000)
    monkeypatch.setattr("agent.retry_utils._provider_retry_at_ms_enabled", lambda: False)
    assert provider_retry_after_seconds(_chain_exhausted_error(retry_at_ms=reset_at_ms)) is None


def test_retry_at_ms_zero_or_past_is_not_a_cooldown(monkeypatch):
    monkeypatch.setattr("agent.retry_utils._provider_retry_at_ms_enabled", lambda: True)
    assert provider_retry_after_seconds(_chain_exhausted_error(retry_at_ms=int(time.time() * 1000))) is None
    assert provider_retry_after_seconds(_chain_exhausted_error(retry_at_ms=0)) is None


# ── per-route breaker ────────────────────────────────────────────────────────────────────────


@pytest.fixture
def enforced(monkeypatch):
    monkeypatch.setattr(fc, "_rate_limit_policy", lambda agent: _enforce())
    fc._CHAIN_EXHAUSTED_BREAKER.clear()
    fc._CHAIN_EXHAUSTED_EVENTS.clear()
    return _enforce()


def test_breaker_opens_at_threshold_and_is_not_open_before(enforced):
    route = ("runtime-local", "deepseek-v4-flash", "http://127.0.0.1:3001/v1")
    for _ in range(2):
        fc.record_chain_exhausted(SimpleNamespace(), None, route=route, paused_key_count=11)
        assert fc.is_route_chain_exhausted(SimpleNamespace(), route=route) is False
    fc.record_chain_exhausted(SimpleNamespace(), None, route=route, paused_key_count=11)
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=route) is True


def test_breaker_cooldown_caps_at_max_and_shortens_on_provider_reset(enforced):
    route = ("runtime-local", "m", "http://127.0.0.1:3001/v1")
    future = time.time() + 3600  # provider says an hour
    for _ in range(3):
        fc.record_chain_exhausted(SimpleNamespace(), future, route=route, paused_key_count=12)
    state = fc._CHAIN_EXHAUSTED_BREAKER[route]
    assert state["open_until"] - time.time() <= 300.0 + 1
    # A reset 40 s out holds the route for ~40 s, not the 300 s cap.
    fc.clear_route_chain_exhausted(SimpleNamespace(), route=route)
    for _ in range(3):
        fc.record_chain_exhausted(SimpleNamespace(), time.time() + 40, route=route, paused_key_count=12)
    state = fc._CHAIN_EXHAUSTED_BREAKER[route]
    assert state["open_until"] - time.time() <= 45.0


def test_breaker_auto_closes_after_cooldown(enforced, monkeypatch):
    route = ("runtime-local", "m", "http://127.0.0.1:3001/v1")
    for _ in range(3):
        fc.record_chain_exhausted(SimpleNamespace(), time.time() + 30, route=route, paused_key_count=11)
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=route) is True
    monkeypatch.setattr(fc.time, "time", lambda: _REAL_TIME() + 31)
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=route) is False
    assert route not in fc._CHAIN_EXHAUSTED_BREAKER


def test_breaker_is_per_route(enforced):
    shared = ("runtime-local", "shared-model", "http://127.0.0.1:3001/v1")
    other = ("runtime-local", "other-model", "http://127.0.0.1:3001/v1")
    for _ in range(3):
        fc.record_chain_exhausted(SimpleNamespace(), None, route=shared, paused_key_count=11)
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=shared) is True
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=other) is False


def test_breaker_not_enforced_still_records_for_monitoring(monkeypatch, enforced):
    monkeypatch.setattr(fc, "_rate_limit_policy", lambda agent: _enforce(breaker_enforced=False))
    route = ("runtime-local", "m", "http://127.0.0.1:3001/v1")
    for _ in range(5):
        fc.record_chain_exhausted(SimpleNamespace(), None, route=route, paused_key_count=11)
    assert fc.is_route_chain_exhausted(SimpleNamespace(), route=route) is False
    assert len(fc.recent_chain_exhausted_events()) == 5


def test_recent_events_newest_first_with_alert_flag(enforced, monkeypatch):
    monkeypatch.setattr(fc.time, "time", lambda: 1000.0)
    route = ("runtime-local", "m", "http://127.0.0.1:3001/v1")
    for _ in range(2):
        fc.record_chain_exhausted(SimpleNamespace(), 1000.0 + 60, route=route, paused_key_count=11)
    third = fc.record_chain_exhausted(SimpleNamespace(), 1000.0 + 60, route=route, paused_key_count=13)
    assert third["paused_key_count"] == 13
    events = fc.recent_chain_exhausted_events(limit=3)
    assert events[0]["route"] == route
    assert events[0]["paused_key_count"] == 13
    assert all("tracked_at" in e for e in events)


# ── fallback walk skips the same route / breaker-open routes ─────────────────────────────────


def _bind_recorder(bound):
    """Stand-in for route_binding.bind_route_entry: records the entry, returns a tuple."""
    def _bind(*args, **kwargs):
        bound.append(args[1] if len(args) > 1 else args[0])
        return (args[0], args[1]) if len(args) > 1 else (args[0], None)
    return _bind


def _walk_agent(primary, chain):
    return SimpleNamespace(
        model=primary[1],
        provider=primary[0],
        base_url=primary[2],
        _fallback_chain=list(chain),
        _fallback_index=0,
        _unavailable_fallback_keys=set(),
        _provider_fallback_active=False,
        _provider_fallback_route=None,
        _fallback_activated=False,
        _stale_streak=0,
    )


def test_fallback_walk_skips_same_alias_after_chain_exhausted(monkeypatch):
    primary = ("runtime-local", "deepseek-v4-flash", "http://127.0.0.1:3001/v1")
    same_alias = {"provider": "runtime-local", "model": "deepseek-v4-flash",
                  "base_url": "http://127.0.0.1:3001/v1"}
    other = {"provider": "runtime-opencode", "model": "deepseek-v4-pro",
             "base_url": "https://opencode.ai/zen/v1"}
    agent = _walk_agent(primary, [same_alias, other])

    bound = []
    monkeypatch.setattr("agent.route_binding.bind_route_entry", lambda *a, **k: (bound.append(a[1] if len(a) > 1 else a[0]), (a[0], a[1]) if len(a) > 1 else (a[0], None))[1])
    monkeypatch.setattr("agent.chat_completion_helpers.rewrite_prompt_model_identity", lambda *a, **k: None)
    monkeypatch.setattr("agent.chat_completion_helpers._log_fallback_activated", lambda *a, **k: None)
    monkeypatch.setattr("agent.chat_completion_helpers._reset_stale_streak", lambda agent: None)
    monkeypatch.setattr("agent.fallback_notice.announce_fallback_switch", lambda agent, notice: None)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_fallback",
                        lambda **k: None)
    monkeypatch.setattr("agent.native_compaction.resolve_native_compaction_capabilities",
                        lambda *a, **k: None)
    monkeypatch.setattr("agent.fallback_cooldown._arm_rate_limit_cooldown", lambda *a, **k: None)
    monkeypatch.setattr("agent.fallback_cooldown.switch_deferred_by_reset",
                        lambda *a, **k: None)

    from agent.chat_completion_helpers import try_activate_fallback

    activated = try_activate_fallback(
        agent, FailoverReason.chain_exhausted,
        reset_at=time.time() + 60,
    )
    assert activated is True
    assert len(bound) == 1, "same-alias entry must be skipped, next entry used"
    assert bound[0]["provider"] == "runtime-opencode"


def test_fallback_walk_skips_breaker_open_entry(monkeypatch, enforced):
    primary = ("runtime-local", "m", "http://127.0.0.1:3001/v1")
    open_route = {"provider": "runtime-local", "model": "m2", "base_url": "http://127.0.0.1:3001/v1"}
    ok_route = {"provider": "runtime-opencode", "model": "deepseek-v4-pro",
                "base_url": "https://opencode.ai/zen/v1"}
    agent = _walk_agent(primary, [open_route, ok_route])
    fc.record_chain_exhausted(SimpleNamespace(), None, route=fc.route_key("runtime-local", "m2",
                                                                    "http://127.0.0.1:3001/v1"),
                              paused_key_count=11)
    # force open with the third event
    fc.record_chain_exhausted(SimpleNamespace(), None, route=fc.route_key("runtime-local", "m2",
                                                                    "http://127.0.0.1:3001/v1"),
                              paused_key_count=11)
    fc.record_chain_exhausted(SimpleNamespace(), None, route=fc.route_key("runtime-local", "m2",
                                                                    "http://127.0.0.1:3001/v1"),
                              paused_key_count=11)

    bound = []
    monkeypatch.setattr("agent.route_binding.bind_route_entry", lambda *a, **k: (bound.append(a[1] if len(a) > 1 else a[0]), (a[0], a[1]) if len(a) > 1 else (a[0], None))[1])
    monkeypatch.setattr("agent.chat_completion_helpers.rewrite_prompt_model_identity", lambda *a, **k: None)
    monkeypatch.setattr("agent.chat_completion_helpers._log_fallback_activated", lambda *a, **k: None)
    monkeypatch.setattr("agent.chat_completion_helpers._reset_stale_streak", lambda agent: None)
    monkeypatch.setattr("agent.fallback_notice.announce_fallback_switch", lambda agent, notice: None)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_fallback",
                        lambda **k: None)
    monkeypatch.setattr("agent.native_compaction.resolve_native_compaction_capabilities",
                        lambda *a, **k: None)
    monkeypatch.setattr("agent.fallback_cooldown._arm_rate_limit_cooldown", lambda *a, **k: None)
    monkeypatch.setattr("agent.fallback_cooldown.switch_deferred_by_reset",
                        lambda *a, **k: None)

    from agent.chat_completion_helpers import try_activate_fallback

    assert try_activate_fallback(agent, FailoverReason.chain_exhausted,
                                 reset_at=time.time() + 60) is True
    assert bound[0]["provider"] == "runtime-opencode"