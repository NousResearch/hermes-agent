"""Unit tests for agent.egress_guard — per-origin breaker, retry budget, freeze."""

import time
from unittest.mock import patch

import pytest

from agent import egress_guard
from agent.egress_guard import CircuitBreaker


@pytest.fixture(autouse=True)
def _reset():
    egress_guard.reset_for_tests()
    yield
    egress_guard.reset_for_tests()


class TestOriginKey:
    def test_host_and_port(self):
        assert egress_guard.origin_key("https://tinker.thinkingmachines.dev/x") == "tinker.thinkingmachines.dev:443"
        assert egress_guard.origin_key("http://127.0.0.1:8000/v1") == "127.0.0.1:8000"
        assert egress_guard.origin_key("") == "unknown"


class TestIsNetworkError:
    def test_transport_exception_names(self):
        assert egress_guard.is_network_error(type("ReadError", (Exception,), {})())
        assert egress_guard.is_network_error(ConnectionError("boom"))

    def test_5xx_status_counts_4xx_does_not(self):
        assert egress_guard.is_network_error(Exception(), 503)
        assert egress_guard.is_network_error(Exception(), 529)
        assert not egress_guard.is_network_error(Exception(), 429)
        assert not egress_guard.is_network_error(Exception(), 404)
        assert not egress_guard.is_network_error(Exception(), 400)

    def test_nested_response_status(self):
        class Resp:
            status_code = 502
        exc = Exception()
        exc.response = Resp()
        assert egress_guard.is_network_error(exc)


class TestCircuitBreaker:
    def test_trips_after_five_consecutive_network_failures(self):
        origin = "example:443"
        for _ in range(4):
            egress_guard.record_failure(origin, network=True)
        assert egress_guard.breaker_state(origin) == CircuitBreaker.CLOSED
        egress_guard.record_failure(origin, network=True)
        assert egress_guard.breaker_state(origin) == CircuitBreaker.OPEN

    def test_non_network_failures_never_trip(self):
        origin = "example:443"
        for _ in range(10):
            egress_guard.record_failure(origin, network=False)
        assert egress_guard.breaker_state(origin) == CircuitBreaker.CLOSED

    def test_open_refuses_locally_and_consumes_no_budget(self):
        origin = "example:443"
        for _ in range(5):
            egress_guard.record_failure(origin, network=True)
        assert not egress_guard.breaker_allow(origin)
        ok, reason = egress_guard.guard_before_retry(origin)
        assert not ok and "circuit open" in reason
        # Refusal must not consume the rolling budget.
        assert egress_guard._budget_for(origin).remaining() == egress_guard.BUDGET_MAX

    def test_half_open_single_probe_then_success_closes(self):
        origin = "example:443"
        for _ in range(5):
            egress_guard.record_failure(origin, network=True)
        cb = egress_guard._breaker_for(origin)
        # Fast-forward the cooldown.
        cb.opened_at -= 120.0
        assert egress_guard.breaker_allow(origin)           # the one probe
        assert not egress_guard.breaker_allow(origin)        # no second concurrent probe
        egress_guard.record_success(origin)
        assert egress_guard.breaker_state(origin) == CircuitBreaker.CLOSED

    def test_failed_half_open_probe_reopens_with_doubled_hold(self):
        origin = "example:443"
        for _ in range(5):
            egress_guard.record_failure(origin, network=True)
        cb = egress_guard._breaker_for(origin)
        first_hold = cb.cooldown
        cb.opened_at -= 120.0
        assert egress_guard.breaker_allow(origin)            # probe
        egress_guard.record_failure(origin, network=True)    # probe fails
        assert egress_guard.breaker_state(origin) == CircuitBreaker.OPEN
        assert cb.cooldown == pytest.approx(min(first_hold * 2, egress_guard.HALF_OPEN_HOLD_CAP_S))

    def test_success_resets_consecutive_streak(self):
        origin = "example:443"
        for _ in range(4):
            egress_guard.record_failure(origin, network=True)
        egress_guard.record_success(origin)
        for _ in range(4):
            egress_guard.record_failure(origin, network=True)
        assert egress_guard.breaker_state(origin) == CircuitBreaker.CLOSED


class TestRetryBudget:
    def test_budget_exhausts_at_ten_per_minute(self):
        origin = "example:443"
        granted = sum(egress_guard.guard_before_retry(origin)[0] for _ in range(12))
        assert granted == egress_guard.BUDGET_MAX == 10
        ok, reason = egress_guard.guard_before_retry(origin)
        assert not ok and "budget exhausted" in reason

    def test_budget_window_slides(self):
        origin = "example:443"
        for _ in range(10):
            assert egress_guard.guard_before_retry(origin)[0]
        budget = egress_guard._budget_for(origin)
        # Age every recorded grant beyond the window.
        now = time.monotonic()
        budget._events.clear()
        for _ in range(10):
            budget._events.append(now - egress_guard.BUDGET_WINDOW_S - 1)
        assert budget.grant()


class TestBackgroundFreeze:
    def test_frozen_only_when_breaker_not_closed(self):
        origin = "example:443"
        assert not egress_guard.background_frozen(origin)
        for _ in range(5):
            egress_guard.record_failure(origin, network=True)
        assert egress_guard.background_frozen(origin)
        assert egress_guard.any_breaker_open()
        egress_guard.record_success(origin)
        assert not egress_guard.background_frozen(origin)
        assert not egress_guard.any_breaker_open()
