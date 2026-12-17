"""Invariant: aggregator upstream-idle timeouts add provider fallback.

The Nous Portal gateway reports its own upstream hang as "upstream idle for
60000ms without data". Transport-shaped (retryable), but retrying the same
lane re-hangs, so the verdict must also set should_fallback — which the
generic timeout verdict does not.
"""

from agent.error_classifier import FailoverReason, classify_api_error


def test_upstream_idle_adds_fallback():
    c = classify_api_error(RuntimeError("upstream idle for 60000ms without data"))
    assert c.reason is FailoverReason.timeout
    assert c.retryable is True
    assert c.should_fallback is True


def test_upstream_idle_timeout_wording_adds_fallback():
    c = classify_api_error(RuntimeError("upstream idle timeout"))
    assert c.reason is FailoverReason.timeout
    assert c.should_fallback is True


def test_generic_timeout_keeps_retry_only():
    c = classify_api_error(RuntimeError("request timed out"))
    assert c.reason is FailoverReason.timeout
    assert c.should_fallback is False
