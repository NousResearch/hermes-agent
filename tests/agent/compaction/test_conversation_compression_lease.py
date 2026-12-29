"""Hypothesis property tests for heartbeat, lease refresher, and lease coordination (zero mocks)."""

from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.persistence.locks import (
    CompressionCommitFence,
    _CompressionActivityHeartbeat,
    _CompressionLease,
    _CompressionLockLeaseRefresher,
    _resolve_lock_api,
)
from agent.context_engine.host import CompactionLifecycle


class _FakeDb:
    def __init__(self) -> None:
        self.released: list[tuple[str, str]] = []

    def try_acquire_compression_lock(self, sid: str, holder: str, *, ttl_seconds: float) -> bool:
        return True

    def release_compression_lock(self, sid: str, holder: str) -> None:
        self.released.append((sid, holder))


@given(
    interval=st.one_of(
        st.none(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=12),
    )
)
def test_heartbeat_interval_is_always_finite_and_at_least_point_one(interval):
    agent = SimpleNamespace(_compression_activity_heartbeat_interval=60.0)
    hb = _CompressionActivityHeartbeat(agent, interval_seconds=interval)
    assert math.isfinite(hb._interval_seconds)
    assert hb._interval_seconds >= 0.1


def test_heartbeat_latches_suppressed_once_fence_cancels():
    touches: list[str] = []
    agent = SimpleNamespace(_touch_activity=lambda desc, **kw: touches.append(desc), _last_activity_provenance=None)
    fence = CompressionCommitFence(total_ceiling_seconds=3600.0)
    hb = _CompressionActivityHeartbeat(agent, interval_seconds=1.0, commit_fence=fence)
    hb._touch("tick-1")
    assert touches == ["tick-1"]
    assert fence.try_cancel_before_commit() is True
    hb._touch("tick-2")
    assert touches == ["tick-1"]
    assert hb._suppressed is True


@given(
    ttl=st.floats(min_value=0.1, max_value=3600.0, allow_nan=False, allow_infinity=False),
    refresh=st.one_of(
        st.none(),
        st.floats(min_value=-10.0, max_value=600.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_lease_refresher_bounds_interval_and_failure_threshold(ttl: float, refresh):
    ref = _CompressionLockLeaseRefresher(_FakeDb(), "s1", "h1", ttl_seconds=ttl, refresh_interval_seconds=refresh)
    assert ref._refresh_interval_seconds >= 0.1
    assert ref._max_consecutive_failures >= 1


@given(calls=st.integers(min_value=1, max_value=8))
def test_lease_release_holder_only_is_idempotent(calls: int):
    db = _FakeDb()
    agent = SimpleNamespace(_active_compression_lock_holder="holder-1")
    lifecycle = CompactionLifecycle(agent, False, deferred=False, emit_done=lambda: None)
    lease = _CompressionLease(
        agent, db=db, sid="sess-1", ttl=300.0, refresh_interval=None, commit_fence=None, lifecycle=lifecycle
    )
    lease.holder = "holder-1"
    for _ in range(calls):
        lease.release_holder_only()
    assert db.released == [("sess-1", "holder-1")]
    assert agent._active_compression_lock_holder is None


def test_resolve_lock_api_handles_none_and_non_callable():
    assert _resolve_lock_api(None) == (None, None)
    fn, err = _resolve_lock_api(SimpleNamespace(try_acquire_compression_lock="not-callable"))
    assert fn is None and isinstance(err, TypeError)
    fn2, err2 = _resolve_lock_api(_FakeDb())
    assert callable(fn2) and err2 is None
