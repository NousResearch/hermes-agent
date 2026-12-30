"""Platform clocks used by host-sleep lease credit and periodic deadlines."""

import ctypes
import time
from types import SimpleNamespace

import pytest

from agent import sleep_clock, turn_facade_lease
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease
from tests.agent.test_turn_facade_lease import _Db, _wired


def test_windows_unbiased_clock_scales_100ns_ticks_and_falls_back(monkeypatch):
    def query(pointer):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_ulonglong))[0] = 123_456_789_000
        return 1

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(QueryUnbiasedInterruptTime=query)),
        raising=False,
    )
    clock = sleep_clock._windows_unbiased_clock()
    assert clock is not None
    assert clock() == pytest.approx(12345.6789)

    monkeypatch.setattr(
        ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace()), raising=False
    )
    assert sleep_clock._windows_unbiased_clock() is None


def test_awake_clock_selection_differs_for_windows_and_linux(monkeypatch):
    unbiased = lambda: 42.0
    monkeypatch.setattr(sleep_clock, "_windows_unbiased_clock", lambda: unbiased)
    assert sleep_clock._select_awake_seconds("win32") is unbiased
    assert sleep_clock._select_awake_seconds("linux") is sleep_clock.time.monotonic

    monkeypatch.setattr(sleep_clock, "_windows_unbiased_clock", lambda: None)
    assert sleep_clock._select_awake_seconds("win32") is sleep_clock.time.monotonic


def test_deadline_clock_selection_and_windows_fallback(monkeypatch):
    import hermes_time

    posix_time = SimpleNamespace(CLOCK_MONOTONIC=1, CLOCK_BOOTTIME=7)
    assert hermes_time._deadline_clock_id("linux", posix_time) == 7
    assert hermes_time._deadline_clock_id("darwin", posix_time) == 1

    # Windows exposes neither clock id; deadline_clock falls back to time.monotonic(),
    # which uses QueryPerformanceCounter and includes suspend.
    windows_time = SimpleNamespace(monotonic=lambda: 50.0)
    assert hermes_time._deadline_clock_id("win32", windows_time) is None
    calls = []
    monkeypatch.setattr(hermes_time, "_CLOCK_ID", None)
    monkeypatch.setattr(hermes_time.time, "monotonic", lambda: calls.append(1) or 12.5)
    assert hermes_time.deadline_clock() == 12.5
    assert calls == [1]

    seen = []
    monkeypatch.setattr(hermes_time, "_CLOCK_ID", 7)
    monkeypatch.setattr(hermes_time.time, "clock_gettime", lambda clock_id: seen.append(clock_id) or 33.0)
    assert hermes_time.deadline_clock() == 33.0
    assert seen == [7]


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_lease_credits_a_suspend_gap_with_the_platform_awake_clock(platform, monkeypatch):
    """On Windows Python monotonic/QPC counts suspend; lease credit must use the unbiased clock."""
    clock = SimpleNamespace(wall=1000.0, monotonic=500.0, awake=500.0)
    fake_time = SimpleNamespace(
        time=lambda: clock.wall, monotonic=lambda: clock.monotonic, sleep=time.sleep
    )
    monkeypatch.setattr(turn_facade_lease, "time", fake_time)
    monkeypatch.setattr(sleep_clock, "time", SimpleNamespace(monotonic=lambda: clock.monotonic))
    monkeypatch.setattr(sleep_clock, "_windows_unbiased_clock", lambda: (lambda: clock.awake))
    monkeypatch.setattr(sleep_clock, "awake_seconds", sleep_clock._select_awake_seconds(platform))

    db = _Db()
    refreshed = []
    db.refresh_session_turn_lease = lambda session_id, holder, **kwargs: (
        refreshed.append(kwargs.get("ttl_seconds")) or True
    )
    agent = _wired(db, "client")
    calls = []
    agent.interrupt = lambda msg, **kw: calls.append((msg, kw))
    lease = DurableTurnLease(agent, db, "s1", "h", expires_at=clock.wall + LEASE_TTL_SECONDS)
    lease.turn_active = True

    # Suspend: wall advances. Linux monotonic stops; Windows QPC keeps running, but the
    # selected unbiased awake clock stays fixed.
    clock.wall += 900.0
    if platform == "win32":
        clock.monotonic += 900.0

    assert lease.refresh_tick() is None
    assert calls == [], "host sleep must not interrupt the turn on wake"
    assert refreshed == [LEASE_TTL_SECONDS]
    assert lease._authority_deadline >= clock.wall + LEASE_TTL_SECONDS - 1.0


def test_lease_does_not_credit_a_small_clock_step(monkeypatch):
    clock = SimpleNamespace(wall=1000.0, awake=500.0)
    fake_time = SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.awake, sleep=time.sleep)
    monkeypatch.setattr(turn_facade_lease, "time", fake_time)
    monkeypatch.setattr(sleep_clock, "awake_seconds", lambda: clock.awake)

    db = _Db()
    agent = _wired(db, "client")
    agent.interrupt = lambda msg, **kw: None
    lease = DurableTurnLease(agent, db, "s1", "h", expires_at=clock.wall + LEASE_TTL_SECONDS)
    lease.turn_active = True
    deadline = lease._authority_deadline

    clock.wall += 4.0  # clock jitter/NTP step, below the host-sleep threshold
    lease._credit_host_sleep()
    assert lease._authority_deadline == deadline
