"""Idle-supervisor backoff tests: profiles with no rooms must not poll their store flat out.

On a multiplexed gateway every served profile owns a hosted-room driver thread, and each
tick re-reads the profile's store through the bindings provider (#143256). These tests pin
the exponential backoff that keeps idle profiles at a trickle, and its immediate reset on
wakeup or owned rooms.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_driver import HostedRoomRuntime


class _IdleRPC:
    """Never called: an empty roster never routes a turn; satisfies constructor choice."""


@contextmanager
def _idle_turn_lock(_profile: str):
    yield


@pytest.fixture
def store(tmp_path: Path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        yield db


def _idle_runtime(store, provider, **kwargs) -> HostedRoomRuntime:
    return HostedRoomRuntime(
        store=store, placement="profile",
        rooms=provider,
        rpc=_IdleRPC(),
        turn_lock=_idle_turn_lock,
        poll_interval_seconds=kwargs.pop("poll_interval_seconds", 0.01),
        **kwargs,
    )


def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before timeout")


def test_idle_runtime_backs_off_the_empty_bindings_recheck(store):
    calls: list[float] = []

    def counting_provider():
        calls.append(time.monotonic())
        return []

    runtime = _idle_runtime(store, counting_provider, idle_poll_backoff_max_seconds=1.0)
    runtime.start()
    try:
        _wait_for(lambda: len(calls) >= 5, timeout=5.0)
    finally:
        assert runtime.stop(timeout=5.0)

    # A fixed 10ms poll keeps every gap near the base interval; the backed-off worker's
    # recheck gaps grow past it, so idle profiles stop re-reading their store flat out.
    gaps = [later - earlier for earlier, later in pairwise(calls)]
    assert gaps[-1] > 4 * 0.01
    assert all(later >= earlier - 0.005 for earlier, later in pairwise(gaps))


def test_idle_backoff_resumes_promptly_on_wakeup(store):
    calls: list[float] = []

    def counting_provider():
        calls.append(time.monotonic())
        return []

    runtime = _idle_runtime(store, counting_provider, idle_poll_backoff_max_seconds=30.0)
    runtime.start()
    try:
        _wait_for(lambda: len(calls) >= 6, timeout=5.0)  # backed off to a 0.32s wait
        before = time.monotonic()
        runtime.wakeup()
        _wait_for(lambda: len(calls) >= 7, timeout=5.0)
        assert time.monotonic() - before < 0.15
    finally:
        assert runtime.stop(timeout=5.0)

