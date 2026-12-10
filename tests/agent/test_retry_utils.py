"""Tests for agent.retry_utils jittered backoff."""

import threading

from agent import retry_utils
from types import SimpleNamespace

from agent.retry_utils import adaptive_rate_limit_backoff, jittered_backoff
from datetime import UTC

import pytest


def test_backoff_is_exponential():
    """Base delay should double each attempt (before jitter)."""
    for attempt in (1, 2, 3, 4):
        delays = [jittered_backoff(attempt, base_delay=5.0, max_delay=120.0, jitter_ratio=0.0) for _ in range(100)]
        expected = min(5.0 * (2 ** (attempt - 1)), 120.0)
        mean = sum(delays) / len(delays)
        assert abs(mean - expected) < 0.01, f"attempt {attempt}: expected {expected}, got {mean}"


def test_backoff_respects_max_delay():
    """Even with high attempt numbers, delay should not exceed max_delay."""
    for attempt in (10, 20, 100):
        delay = jittered_backoff(attempt, base_delay=5.0, max_delay=60.0, jitter_ratio=0.0)
        assert delay <= 60.0, f"attempt {attempt}: delay {delay} exceeds max 60s"












def test_backoff_thread_safety():
    """Concurrent calls should generally produce different delays."""
    results = []
    barrier = threading.Barrier(8)

    def _call_backoff():
        barrier.wait()
        results.append(jittered_backoff(1, base_delay=10.0, max_delay=120.0, jitter_ratio=0.5))

    threads = [threading.Thread(target=_call_backoff) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert len(results) == 8
    unique = len(set(results))
    assert unique >= 6, f"Expected mostly unique delays, got {unique}/8 unique"




def _zai_overload_error():
    return SimpleNamespace(
        status_code=429,
        body={
            "error": {
                "code": "1305",
                "message": "The service may be temporarily overloaded, please try again later",
            }
        },
    )










def test_zai_overload_retry_ceiling_exceeds_short_attempts():
    """Invariant: the ceiling must sit above the short-retry threshold, or the
    long-backoff tier is unreachable and the whole schedule is dead code
    (the original bug: default api_max_retries == short_attempts == 3)."""
    from agent.retry_utils import (
        zai_coding_overload_retry_ceiling,
        _ZAI_CODING_OVERLOAD_LONG_BACKOFF,
    )

    short_attempts = 3
    ceiling = zai_coding_overload_retry_ceiling(short_attempts)
    assert ceiling > short_attempts
    # Invariant (not a formula mirror): the loop's give-up check
    # (retry_count >= ceiling) runs *before* the attempt's backoff, so the
    # ceiling must leave headroom for every long-backoff entry to execute —
    # i.e. the largest attempt the loop still computes backoff for
    # (ceiling - 1) must reach the final long-tier index.
    last_attempt_with_backoff = ceiling - 1
    assert last_attempt_with_backoff - short_attempts >= len(_ZAI_CODING_OVERLOAD_LONG_BACKOFF)


def test_zai_overload_ceiling_makes_long_tier_reachable(monkeypatch):
    """End-to-end over the attempt range the retry loop actually walks: with the
    extended ceiling, at least one attempt reaches the long-backoff tier and the
    full 30/60/90/120s schedule is exercised."""
    monkeypatch.setattr(retry_utils, "jittered_backoff", lambda *a, **kw: kw["base_delay"])
    from agent.retry_utils import zai_coding_overload_retry_ceiling

    err = _zai_overload_error()
    ceiling = zai_coding_overload_retry_ceiling()

    long_waits = []
    # The loop computes backoff for attempts 1..ceiling-1 (it gives up at ceiling).
    for attempt in range(1, ceiling):
        _wait, policy = adaptive_rate_limit_backoff(
            attempt,
            base_url="https://api.z.ai/api/coding/paas/v4",
            model="glm-5.2",
            error=err,
            default_wait=1.0,
        )
        if policy == "zai_coding_overload_long":
            long_waits.append(_wait)

    assert long_waits, "long-backoff tier never reached within the retry ceiling"
    from agent.retry_utils import _ZAI_CODING_OVERLOAD_LONG_BACKOFF
    assert long_waits == list(_ZAI_CODING_OVERLOAD_LONG_BACKOFF)


# ---------------------------------------------------------------------------
# parse_retry_after_seconds — shared Retry-After parser
# ---------------------------------------------------------------------------


class TestParseRetryAfterSeconds:
    def test_numeric_string(self):
        from agent.retry_utils import parse_retry_after_seconds
        assert parse_retry_after_seconds("120") == 120.0
        assert parse_retry_after_seconds(" 4.5 ") == 4.5

    def test_numeric_value(self):
        from agent.retry_utils import parse_retry_after_seconds
        assert parse_retry_after_seconds(45) == 45.0
        assert parse_retry_after_seconds(3.25) == 3.25


    def test_http_date(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from agent.retry_utils import parse_retry_after_seconds

        future = datetime.now(UTC) + timedelta(seconds=90)
        seconds = parse_retry_after_seconds(format_datetime(future, usegmt=True))
        assert seconds is not None and 80 <= seconds <= 91

        past = datetime.now(UTC) - timedelta(seconds=90)
        assert parse_retry_after_seconds(format_datetime(past, usegmt=True)) == 0.0



    def test_headers_get_raises(self):
        from agent.retry_utils import parse_retry_after_seconds

        class Explosive:
            def get(self, _key):
                raise RuntimeError("boom")

        assert parse_retry_after_seconds(Explosive()) is None


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        ({}, {"error": {"provider_specific_fields": {"headers": {"retry-after": "45"}}}}, 45),
        ({}, {"provider_specific_fields": {"headers": {"Retry-After": "45"}}}, 45),
        ({"Retry-After": "4"}, {"provider_specific_fields": {"headers": {"retry-after": "45"}}}, 4),
        ({}, {"retry_after": 7, "error": {"provider_specific_fields": {"headers": {"retry-after": "45"}}}}, 7),
        ({}, {"error": {"retry_after": 7, "provider_specific_fields": {"headers": {"retry-after": "45"}}}}, 7),
        ({}, {"provider_specific_fields": {"headers": "45"}}, None),
        ({}, {"provider_specific_fields": "malformed"}, None),
        ({}, {"provider_specific_fields": {"headers": {"retry-after": "0"}}}, None),
        ({}, {"provider_specific_fields": {"headers": {"retry-after": "inf"}}}, None),
        ({}, {"provider_specific_fields": {"headers": {"retry-after-ms": "45000"}}}, 45),
        ({"Retry-After-Ms": "250"}, {}, 0.25),
        ({"Retry-After": "4", "retry-after-ms": "250"}, {}, 4),
        ({"retry-after": "invalid", "retry-after-ms": "250"}, {}, 0.25),
        ({"retry-after-ms": "Infinity"}, {"retry_after": 7}, 7),
        ({"retry-after-ms": "NaN"}, {"retry_after": 7}, 7),
        ({"retry-after-ms": "-1"}, {"retry_after": 7}, 7),
        ({"retry-after-ms": True}, {"retry_after": 7}, 7),
        ({"retry-after-ms": "0"}, {"retry_after": 7}, 7),
        ({}, {"retry_after": 7, "provider_specific_fields": {"headers": {"retry-after-ms": "45000"}}}, 7),
    ],
)
def test_provider_cooldown_from_router_headers(headers, body, expected):
    error = SimpleNamespace(response=SimpleNamespace(headers=headers), body=body)
    assert retry_utils.provider_retry_after_seconds(error) == expected


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({"retry-after": "45"}, 45), ({"retry-after": "6000"}, 600), ({"retry-after-ms": "6000000"}, 600)],
)
def test_turn_backoff_uses_router_cooldown_and_existing_cap(monkeypatch, headers, expected):
    from unittest.mock import Mock

    from agent.turn_recovery import compute_error_backoff

    monkeypatch.setattr("hermes_cli.anon_auth.on_free_model", lambda *_: False)
    error = RuntimeError("synthetic router rate limit")
    error.status_code = 429
    error.body = {"provider_specific_fields": {"headers": headers}}
    assert compute_error_backoff(
        Mock(), error, retry_count=1, max_retries=3, is_rate_limited=True,
        is_zai_coding_overload=False, base_url="https://router.example", model="router/model",
    ) == expected
