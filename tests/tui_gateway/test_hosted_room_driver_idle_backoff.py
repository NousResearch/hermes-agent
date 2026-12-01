"""Idle-supervisor backoff: profiles with no rooms must not poll their store flat out (#143256).

On a multiplexed gateway every served profile owns a hosted-room driver thread, and each tick
re-reads the profile's store through the bindings provider. An empty pass doubles the next recheck
up to ``idle_poll_backoff_max_seconds``; a pass that finds rooms, or a wakeup, goes back to
``poll_interval_seconds``. The loop runs on the test thread with a scripted wake event, so the
requested waits are checked exactly, with no wall clock.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.waiting import wait_until
from tui_gateway.hosted_room_driver import HostedRoomRuntime


class _IdleRPC:
    """Never called: the scripted cycles route no turn; satisfies the constructor."""


@contextmanager
def _idle_turn_lock(_profile: str):
    yield


class _ScriptedWake:
    """The worker's wake event: records each requested wait and answers from ``woken``; when the
    script runs out it stops the runtime."""

    def __init__(self, runtime: HostedRoomRuntime, woken: list[bool]) -> None:
        self.runtime, self.woken, self.waits = runtime, list(woken), []

    def clear(self) -> None:
        pass

    def set(self) -> None:
        pass

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        woke = self.woken.pop(0)
        if not self.woken:
            self.runtime._stop.set()
        return woke


@pytest.fixture
def store(tmp_path: Path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        yield db


def _run_scripted(store, *, idle: list[bool], woken: list[bool], maintain=None) -> list[float]:
    runtime = HostedRoomRuntime(
        store=store, placement="profile", rooms=list, rpc=_IdleRPC(), turn_lock=_idle_turn_lock,
        poll_interval_seconds=1.0, idle_poll_backoff_max_seconds=4.0, maintain=maintain)
    passes = iter(idle)

    def scripted_cycle() -> None:  # an empty pass flags itself idle, as _run_cycle does
        runtime._idle_tick = next(passes)

    runtime._run_cycle = scripted_cycle
    wake = runtime._wake = _ScriptedWake(runtime, woken)
    runtime._worker_loop()
    return wake.waits


def test_idle_passes_back_off_to_the_ceiling_and_a_pass_with_rooms_waits_the_base_interval(store):
    waits = _run_scripted(store, idle=[True] * 5 + [False, True], woken=[False] * 7)
    assert waits == [1.0, 2.0, 4.0, 4.0, 4.0, 1.0, 1.0]


def test_owed_revoke_retries_keep_the_base_interval_on_an_empty_roster(store):
    """A profile whose last room just went is exactly when peer-grant revokes are owed: maintenance
    that still owes work keeps the base cadence; once it is paid, the empty passes back off."""
    owed = iter([True, True, True, False, False, False])
    waits = _run_scripted(store, idle=[True] * 6, woken=[False] * 6, maintain=lambda: next(owed))
    assert waits == [1.0, 1.0, 1.0, 1.0, 2.0, 4.0]


def test_a_wakeup_ends_the_idle_backoff_on_the_real_supervisor(store):
    """The started supervisor's real cycle: an empty roster backs off; a wakeup resets it."""
    runtime = HostedRoomRuntime(
        store=store, placement="profile", rooms=list, rpc=_IdleRPC(), turn_lock=_idle_turn_lock,
        poll_interval_seconds=1.0, idle_poll_backoff_max_seconds=4.0)
    wake = runtime._wake = _ScriptedWake(runtime, [False, False, True, False, False])
    runtime.start()
    wait_until(lambda: not runtime._thread.is_alive(), timeout=10, what="the supervisor exited")
    assert wake.waits == [1.0, 2.0, 4.0, 1.0, 2.0]
