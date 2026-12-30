"""A pool bench is sized by the kind of failure, not one guessed number (#18697).

The provider named a reset (header, body field or message) -> benched until then; an allowance
is spent with no time given -> the long bench; a throttle or overload that names nothing -> a short
bench that backs off per repeat on the same key. Each payload runs the real path: the SDK-shaped
error through ``extract_api_error_context`` and ``classify_api_error``, then the pool's rotation.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import extract_api_error_context
from agent.credential_pool import (
    _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS,
    EXHAUSTED_TTL_429_SECONDS,
    _exhausted_ttl,
    _exhausted_until,
    _resolved_exhausted_cooldown_seconds,
    load_pool,
)
from agent.credential_pool_errors import TRANSIENT_BACKOFF_SECONDS, TRANSIENT_STREAK_RESET_SECONDS
from agent.credential_pool_model_cooldowns import pool_failure_reason
from agent.error_classifier import classify_api_error

_BASE = "https://openrouter.ai/api/v1"
_SHORT = TRANSIENT_BACKOFF_SECONDS[0]


class _ProviderError(Exception):
    def __init__(self, status, body, headers=None):
        super().__init__(f"Error code: {status} - {body!r}")
        self.status_code = status
        self.body = body
        self.response = SimpleNamespace(status_code=status, headers=dict(headers or {}))


def _iso_in(seconds):
    return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


# (label, kind, status, body, headers, expected bench seconds). A body or headers naming an instant is a
# callable rendered when the test runs: rendered at import, the instant ages by however long the rest of the
# pytest process (collection, earlier files of a pooled batch) takes before this test.
_PAYLOADS = [
    ("openai bare 429", "transient", 429,
     {"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}}, None, _SHORT),
    ("anthropic burst throttle, no reset reachable", "transient", 429,
     {"type": "error", "error": {"type": "rate_limit_error",
                                 "message": "This request would exceed your account's rate limit. Please try again later."}},
     None, _SHORT),
    ("anthropic 529 overloaded", "transient", 529,
     {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, None, _SHORT),
    ("z.ai 1305 overload on a 429", "transient", 429,
     {"error": {"code": "1305", "message": "The service may be temporarily overloaded, please try again later"}},
     None, _SHORT),
    ("claude window open, bucket reset far out", "transient", 429,
     {"type": "error", "error": {"type": "rate_limit_error", "message": "This request would exceed your account's rate limit."}},
     lambda: {"anthropic-ratelimit-unified-status": "allowed", "anthropic-ratelimit-requests-reset": _iso_in(1800)},
     _SHORT),
    ("openrouter free model, reset after 3s", "window", 429,
     {"error": {"message": "Rate limit exceeded: free-models-per-min (reset after 3s)", "code": 429}}, None, 3),
    ("openrouter metadata.headers X-RateLimit-Reset (ms)", "window", 429,
     lambda: {"error": {"message": "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day",
                "code": 429, "metadata": {"headers": {"X-RateLimit-Limit": "50", "X-RateLimit-Remaining": "0",
                                                      "X-RateLimit-Reset": str(int((time.time() + 5400) * 1000))}}}},
     None, 5400),
    ("codex usage_limit_reached resets_in_seconds", "window", 429,
     {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached", "resets_in_seconds": 30995}},
     None, 30995),
    ("usage limit, resets in 8 hours", "window", 429,
     {"error": {"message": "usage limit reached, resets in 8 hours"}}, None, 8 * 3600),
    ("usage limit, try again in 2h 13m", "window", 429,
     {"error": {"message": "You've hit your usage limit. Try again in 2h 13m."}}, None, 2 * 3600 + 13 * 60),
    ("openai tokens-per-minute, try again in 6m0s", "window", 429,
     {"error": {"message": "Rate limit reached for gpt-4o on tokens per min (TPM): Limit 30000, Used 30000. "
                           "Please try again in 6m0s.", "type": "tokens", "code": "rate_limit_exceeded"}}, None, 360),
    ("gemini quota, please retry in 33.5s", "window", 429,
     {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                "message": "You exceeded your current quota, please check your plan and billing details. Please retry in 33.5s."}},
     None, 33.5),
    ("usage limit resets at an instant", "window", 429,
     lambda: {"error": {"message": f"Usage limit reached. Your limit resets at {_iso_in(3 * 3600)}"}}, None, 3 * 3600),
    ("retry-after header (control)", "window", 429,
     {"error": {"message": "Rate limit exceeded"}}, {"retry-after": "120"}, 120),
    ("openai insufficient_quota, no time", "quota", 429,
     {"error": {"message": "You exceeded your current quota, please check your plan and billing details.",
                "type": "insufficient_quota", "code": "insufficient_quota"}}, None, EXHAUSTED_TTL_429_SECONDS),
    ("usage limit reached, no time", "quota", 429,
     {"error": {"message": "usage limit reached"}}, None, EXHAUSTED_TTL_429_SECONDS),
    ("402 insufficient credits", "quota", 402,
     {"error": {"message": "Insufficient credits. Add more using https://openrouter.ai/credits", "code": 402}},
     None, EXHAUSTED_TTL_429_SECONDS),
]


def _entry(cred_id, priority, token):
    return {"id": cred_id, "label": cred_id, "auth_type": "api_key", "priority": priority, "source": "manual",
            "access_token": token, "base_url": _BASE}


def _pool(tmp_path, monkeypatch, count=2):
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    entries = [_entry(f"key{i}", i, f"sk-or-test-key-{i:04d}") for i in range(count)]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": entries}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return load_pool("openrouter")


def _bench(pool, error, token):
    classified = classify_api_error(error, provider="openrouter", model="test/model", base_url=_BASE)
    context = extract_api_error_context(error)
    pool.mark_exhausted_and_rotate(
        status_code=error.status_code, error_context=context, api_key_hint=token,
        failure_reason=pool_failure_reason(classified.reason, context, classified.billing_unverified),
    )
    return next(e for e in pool.entries() if e.runtime_api_key == token)


@pytest.mark.parametrize(("label", "kind", "status", "body", "headers", "seconds"), _PAYLOADS, ids=[p[0] for p in _PAYLOADS])
def test_real_payload_gets_its_kind_and_bench(tmp_path, monkeypatch, label, kind, status, body, headers, seconds):
    pool = _pool(tmp_path, monkeypatch)
    body, headers = (value() if callable(value) else value for value in (body, headers))
    now = time.time()
    benched = _bench(pool, _ProviderError(status, body, headers), "sk-or-test-key-0000")

    assert benched.last_status == "exhausted", label
    assert benched.cooldown_kind == kind, label
    # Instants (ISO, epoch ms) are rendered to whole seconds.
    assert _exhausted_until(benched) - now == pytest.approx(seconds, abs=15), label


def test_six_throttled_keys_return_while_a_spent_key_waits_for_its_reset(tmp_path, monkeypatch):
    """The pool from the issue: a burst throttles each key once and nothing names a reset; a
    seventh key's usage limit says when it resets. The burst must not drain the pool for an hour."""
    pool = _pool(tmp_path, monkeypatch, count=7)
    tokens = [e.runtime_api_key for e in pool.entries()]
    throttle = {"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}}
    for token in tokens[:6]:
        _bench(pool, _ProviderError(429, throttle), token)
    _bench(pool, _ProviderError(429, {"error": {"message": "usage limit reached, resets in 8 hours"}}), tokens[6])
    assert not pool.has_available()

    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + _SHORT + 1)
    available = {e.runtime_api_key for e in load_pool("openrouter").entries()
                 if (_exhausted_until(e) or 0) <= time.time()}
    assert available == set(tokens[:6])

    monkeypatch.setattr(time, "time", lambda: real_time() + 8 * 3600 - 60)
    assert (_exhausted_until(next(e for e in load_pool("openrouter").entries() if e.runtime_api_key == tokens[6])) or 0) > time.time()
    monkeypatch.setattr(time, "time", lambda: real_time() + 8 * 3600 + 60)
    assert load_pool("openrouter").has_available()


def test_a_key_throttled_again_backs_off_longer_then_starts_over_when_quiet(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch)
    token = "sk-or-test-key-0000"
    throttle = _ProviderError(429, {"error": {"message": "Too many requests"}})
    offset = [0.0]
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + offset[0])

    benches = []
    for _ in range(len(TRANSIENT_BACKOFF_SECONDS) + 1):
        entry = _bench(pool, throttle, token)
        benches.append(round(_exhausted_until(entry) - entry.last_status_at))
        offset[0] += benches[-1] + 1  # the key comes back, and is throttled again
    assert benches == [*TRANSIENT_BACKOFF_SECONDS, TRANSIENT_BACKOFF_SECONDS[-1]]

    offset[0] += TRANSIENT_STREAK_RESET_SECONDS + 1
    entry = _bench(pool, throttle, token)
    assert round(_exhausted_until(entry) - entry.last_status_at) == TRANSIENT_BACKOFF_SECONDS[0]


def test_a_reload_keeps_the_short_timer_of_a_throttle_bench(tmp_path, monkeypatch):
    """The kind is persisted with the bench: another process loading the store must not read a
    reset-less 429 row as the hour."""
    pool = _pool(tmp_path, monkeypatch)
    _bench(pool, _ProviderError(429, {"error": {"message": "Rate limit exceeded"}}), "sk-or-test-key-0000")

    reloaded = next(e for e in load_pool("openrouter").entries() if e.id == "key0")
    assert reloaded.cooldown_kind == "transient"
    assert _exhausted_until(reloaded) - reloaded.last_status_at == pytest.approx(_SHORT, abs=1)


def test_a_per_model_anthropic_throttle_gets_the_short_timer_too(tmp_path, monkeypatch):
    """Anthropic 429s cool one model down (the six-entry OAuth pool from the issue): a burst
    throttle naming no reset must not park that model on the key for an hour either."""
    from agent.credential_pool_model_cooldowns import model_cooldown_until

    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    entries = [{**_entry(f"key{i}", i, f"sk-ant-api03-test-{i:04d}"), "base_url": "https://api.anthropic.com"}
               for i in range(2)]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": entries}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    pool = load_pool("anthropic")
    error = _ProviderError(429, {"type": "error", "error": {
        "type": "rate_limit_error", "message": "This request would exceed your account's rate limit. Please try again later."}})
    now = time.time()
    pool.mark_exhausted_and_rotate(status_code=429, error_context=extract_api_error_context(error),
                                   api_key_hint="sk-ant-api03-test-0000", failure_reason="rate_limit", model="claude-opus-4-1")

    reloaded = next(e for e in load_pool("anthropic").entries() if e.id == "key0")
    assert reloaded.last_status != "exhausted"  # the credential itself stays in rotation
    assert reloaded.model_cooldown_kinds == {"claude-opus-4-1": "transient"}
    assert model_cooldown_until(reloaded, "claude-opus-4-1") - now == pytest.approx(_SHORT, abs=3)


@pytest.mark.parametrize(("text", "seconds"), [
    ("Please try again in 20ms.", 0.02),
    ("Please try again in 6m0s.", 360),
    ("Weekly limit reached, resets in 6 days 4 hours", 6 * 86400 + 4 * 3600),
    ("Try again in a moment. Your usage resets in 2h", 7200),  # the first "try again in" names no time
    ("Limit reached: resets at 5 requests per minute", None),  # a bare number is not a clock time
    ("Rate limit exceeded", None),
])
def test_reset_text_grammar(text, seconds):
    from agent.retry_utils import reset_delay_from_message

    assert reset_delay_from_message(text) == (None if seconds is None else pytest.approx(seconds))


def test_a_clock_reset_is_its_next_occurrence():
    from agent.retry_utils import reset_delay_from_message

    later = datetime.now(UTC) + timedelta(hours=3)
    seconds = reset_delay_from_message(f"Your usage limit resets at {later:%H:%M} UTC")
    assert seconds == pytest.approx(3 * 3600, abs=61)
    earlier = datetime.now(UTC) - timedelta(hours=1)
    assert reset_delay_from_message(f"resets at {earlier:%H:%M} UTC") == pytest.approx(23 * 3600, abs=61)


def test_a_peer_process_adopts_a_throttle_bench_with_its_short_timer(tmp_path, monkeypatch):
    """Two processes load a healthy pool; one benches key0 on a throttle. The other adopts that status
    from the store with the kind that sizes it, and never writes the hour back."""
    pool_a = _pool(tmp_path, monkeypatch)
    pool_b = load_pool("openrouter")
    _bench(pool_a, _ProviderError(429, {"error": {"message": "Rate limit exceeded"}}), "sk-or-test-key-0000")

    pool_b.select()  # reconciles with the store, then persists its own view
    pool_b.mark_exhausted_and_rotate(status_code=401, api_key_hint="sk-or-test-key-0001")
    for view in (pool_b, load_pool("openrouter")):
        adopted = next(e for e in view.entries() if e.id == "key0")
        assert adopted.last_status == "exhausted"
        assert adopted.cooldown_kind == "transient"
        assert _exhausted_until(adopted) - adopted.last_status_at == pytest.approx(_SHORT, abs=1)


def test_an_open_claude_window_keeps_a_shorter_stated_wait_for_one_model(tmp_path, monkeypatch):
    """Per model as credential-wide: an open window makes the bench a throttle, but a Retry-After shorter
    than the throttle timer still wins."""
    from agent.credential_pool_model_cooldowns import model_cooldown_until

    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    entries = [{**_entry(f"key{i}", i, f"sk-ant-api03-test-{i:04d}"), "base_url": "https://api.anthropic.com"}
               for i in range(2)]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": entries}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    pool = load_pool("anthropic")
    error = _ProviderError(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limited"}},
                           {"anthropic-ratelimit-unified-status": "allowed", "retry-after": "5"})
    now = time.time()
    pool.mark_exhausted_and_rotate(status_code=429, error_context=extract_api_error_context(error),
                                   api_key_hint="sk-ant-api03-test-0000", failure_reason="rate_limit", model="claude-opus-4-1")

    benched = next(e for e in pool.entries() if e.id == "key0")
    assert benched.model_cooldown_kinds == {"claude-opus-4-1": "transient"}
    assert model_cooldown_until(benched, "claude-opus-4-1") - now == pytest.approx(5, abs=2)


def test_an_epoch_unified_reset_header_is_an_instant_not_a_duration():
    """``anthropic-ratelimit-unified-5h-reset`` carries epoch seconds: read as a duration it benched for decades."""
    reset = int(time.time()) + 3600
    error = _ProviderError(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limited"}},
                           {"anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-5h-reset": str(reset)})
    assert extract_api_error_context(error)["reset_at"] == pytest.approx(reset, abs=1)


def _patch_cooldown_config(monkeypatch, value):
    monkeypatch.setattr(
        "agent.credential_pool.providers._load_config_safe",
        lambda: {"credential_pool": {"exhausted_cooldown_seconds": value}},
    )


@pytest.mark.parametrize(("value", "expected"), [
    (200, 200),
    (60, 60),
    # YAML true/false parse to bool, an int subclass: never a 1s/0s bench
    # clamped up to the minimum.
    (True, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (False, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    ("200", _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (200.0, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    ("nope", _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (None, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (30, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (0, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
    (-5, _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS),
])
def test_resolved_exhausted_cooldown_only_accepts_a_genuine_integer(value, expected):
    config = {"credential_pool": {"exhausted_cooldown_seconds": value}}
    assert _resolved_exhausted_cooldown_seconds(config) == expected
    assert _resolved_exhausted_cooldown_seconds({}) == _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS
    assert _resolved_exhausted_cooldown_seconds(
        {"credential_pool": "nope"}) == _DEFAULT_EXHAUSTED_COOLDOWN_SECONDS


def test_configured_base_sizes_quota_and_billing_but_not_transient(monkeypatch):
    _patch_cooldown_config(monkeypatch, 900)
    # Spent allowance / billing / default failures take the configured base.
    assert _exhausted_ttl(429, cooldown_kind="quota") == 900
    assert _exhausted_ttl(402) == 900
    assert _exhausted_ttl(403, failure_reason="billing") == 900
    assert _exhausted_ttl(500) == 900
    # A sole credential still caps a non-billing bench, never a billing one.
    assert _exhausted_ttl(429, sole_credential=True, cooldown_kind="quota") == 60
    assert _exhausted_ttl(402, sole_credential=True) == 900
    assert _exhausted_ttl(403, failure_reason="billing_unverified") == 60
    # Transient throttles keep the 30s/2m/5m schedule, whatever the base is.
    assert _exhausted_ttl(429, cooldown_kind="transient", transient_strikes=1) == 30
    assert _exhausted_ttl(429, cooldown_kind="transient", transient_strikes=2) == 120
    assert _exhausted_ttl(429, cooldown_kind="transient", transient_strikes=3) == 300
    assert _exhausted_ttl(
        429, sole_credential=True, cooldown_kind="transient", transient_strikes=3) == 60
    # 401 keeps its own short TTL.
    assert _exhausted_ttl(401) == 300


def test_provider_reset_still_overrides_the_configured_base(monkeypatch):
    _patch_cooldown_config(monkeypatch, 900)
    reset_at = time.time() + 7200
    entry = SimpleNamespace(
        last_status="exhausted", last_status_at=time.time(),
        last_error_code=429, last_error_reset_at=reset_at,
        failure_reason=None, cooldown_kind="quota", transient_strikes=None,
    )
    assert _exhausted_until(entry) == reset_at
