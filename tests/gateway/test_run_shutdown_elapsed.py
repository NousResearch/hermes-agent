"""Regression test for `GatewayShutdownMixin._StopContext.elapsed()` before `started_at` is set."""

from __future__ import annotations

from gateway.run_shutdown import GatewayShutdownMixin


def test_stop_context_elapsed_returns_zero_before_start() -> None:
    """`_StopContext.elapsed()` returns 0.0 when `started_at` has not been stamped yet."""
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    assert ctx.elapsed() == 0.0
