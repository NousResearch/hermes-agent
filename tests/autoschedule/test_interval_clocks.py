"""The interval MEASUREMENTS of autoschedule must run on time.monotonic().

The wall-clock smear has been fixed three times in this package (project
discovery twice, verification_engine once). This file closes the remaining
sites that SUBTRACT two clock readings to gate an interval — the scheduler's
discovery/planning loop, the workload manager's rebalance guard and the
recovery engine's circuit breaker. Stamps (`job.started_at`,
`estimated_available_at`, `project.last_scan`) stay on `datetime.now()`:
holding or displaying a wall-clock instant is exactly what those are for.

Each measurement test drives a fake clock whose WALL half steps backwards one
second at the second sample (an NTP correction) while its MONOTONIC half
advances five hundred. Under time.time() the measured interval reads negative
and the gated action is skipped or stays stuck; under time.monotonic() the
interval reads +500 and the gate fires. The fake repeats its last sample once
the sequence runs out, so a third read cannot exhaust it.

MEASURED, REPORTED (deliberately not fixed — contract stamps):
scheduler._tick derives its stuck-job `elapsed` from
`datetime.now() - job.started_at`, ExecutionOutcome carries started_at and
completed_at, and task_prioritizer compares a deadline against
`datetime.now()`: both operands are wall-clock instants that are part of a
returned value's meaning, so they stay datetime.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from autoschedule.intelligence import workload_manager as wl_mod
from autoschedule.intelligence.workload_manager import (
    WorkloadConfig,
    WorkloadManager,
)
from autoschedule.models import AgentProfile, AgentType, FailureCategory
from autoschedule.recovery import recovery_engine as rec_mod
from autoschedule.recovery.recovery_engine import RecoveryEngine
from autoschedule.scheduling import scheduler as sched_mod
from autoschedule.scheduling.scheduler import AutoScheduleScheduler, SchedulerConfig


class _SteppingClock:
    """A fake ``time`` module: wall samples step BACKWARDS, monotonic keeps
    counting. Every sample past the sequence repeats its last value."""

    def __init__(self, wall=(), mono=()):
        self._wall = list(wall)
        self._mono = list(mono)
        self._last_wall = self._wall[-1] if self._wall else 0.0
        self._last_mono = self._mono[-1] if self._mono else 0.0

    def time(self):
        if self._wall:
            self._last_wall = self._wall.pop(0)
        return self._last_wall

    def monotonic(self):
        if self._mono:
            self._last_mono = self._mono.pop(0)
        return self._last_mono


def _agent(agent_id: str, *, max_jobs: int, current_jobs: int) -> AgentProfile:
    return AgentProfile(
        agent_id=agent_id,
        name=agent_id,
        type=AgentType.GENERAL,
        available_skills=["coding"],
        max_concurrent_jobs=max_jobs,
        current_jobs=current_jobs,
        status="available",
    )


def test_the_loop_measures_its_intervals_on_a_monotonic_clock(monkeypatch):
    """MEASURED: two real loop iterations with the cycle stages patched to
    counters and a fake `time` on the scheduler module. The wall clock steps
    one second BACK between iterations while 500 monotonic seconds pass, so a
    time.time() interval guard reads -2 and SKIPS both cycles on the second
    pass; a monotonic guard reads +500 and keeps them on schedule. The loop
    stops through the shutdown event on the second tick — no sleeps."""
    sched = AutoScheduleScheduler(
        SchedulerConfig(
            scan_interval_minutes=1,
            planning_interval_minutes=1,
            tick_interval_seconds=0,
        )
    )
    monkeypatch.setattr(sched.autoschedule_config, "enabled", True)
    monkeypatch.setattr(
        sched_mod,
        "time",
        _SteppingClock(wall=[1000.0, 998.0], mono=[1000.0, 1500.0]),
    )

    discoveries: list[int] = []
    plannings: list[int] = []
    ticks: list[int] = []

    def _tick():
        ticks.append(1)
        if len(ticks) >= 2:
            sched._shutdown_event.set()

    monkeypatch.setattr(sched, "_run_discovery_cycle", lambda: discoveries.append(1))
    monkeypatch.setattr(sched, "_run_planning_cycle", lambda **kw: plannings.append(1))
    monkeypatch.setattr(sched, "_tick", _tick)

    sched._running = True
    sched._run_loop()

    assert len(discoveries) == 2
    assert len(plannings) == 2
    assert len(ticks) == 2


def test_rebalance_measures_its_interval_on_a_monotonic_clock(monkeypatch):
    """MEASURED: the rebalance guard subtracts two readings of the same clock;
    with the wall half stepping back (a one-second NTP correction) the second
    call must NOT be refused as 'too soon' when 500 monotonic seconds passed.
    The refused-forever contract (a true 'too soon' within the interval) is
    already pinned by test_workload_manager_snapshot.py against the real
    clock."""
    manager = WorkloadManager(WorkloadConfig(workload_rebalance_interval_seconds=60))
    manager._last_rebalance = 0.0  # measured base; construction is real
    manager.register_agent(_agent("busy", max_jobs=4, current_jobs=4))
    manager.register_agent(_agent("idle", max_jobs=4, current_jobs=0))
    monkeypatch.setattr(
        wl_mod,
        "time",
        _SteppingClock(wall=[1000.0, 998.0], mono=[1000.0, 1500.0]),
    )

    first = manager.rebalance_workload()
    second = manager.rebalance_workload()

    # The refusal shape is {"rebalanced": False, "reason": "Too soon since
    # last rebalance"} WITHOUT the analysis keys — jobs_migrated is always 0
    # by design and "rebalanced" is False either way, so the ran-vs-refused
    # distinction lives in the keys, not in the flag.
    assert "overloaded_agents" in first
    # The wall-clock half stepped backwards: a subtraction on wall stamps
    # reads -2s here and refuses. The interval guard measures, so it reads
    # +500s on the monotonic half and the rebalance is due.
    assert "overloaded_agents" in second


def test_the_circuit_breaker_times_out_on_a_monotonic_clock(monkeypatch):
    """MEASURED: an open breaker whose last_failure is 500 monotonic seconds
    old closes; the wall half stepped backwards over the same span, so a
    wall-clock subtraction keeps the breaker open and the engine stays
    fail-closed past its own timeout. The stored reading is internal state
    (no reader treats it as a datetime), so the pair moves to monotonic."""
    engine = RecoveryEngine()  # circuit_breaker_timeout_seconds = 300
    engine._circuit_breakers["project_x:timeout"] = {
        "count": 99,
        "last_failure": 1000.0,  # a monotonic reading, same scale as the fake
        "open": True,
    }
    monkeypatch.setattr(
        rec_mod,
        "time",
        _SteppingClock(wall=[1000.0, 998.0], mono=[1000.0, 1500.0]),
    )

    # Sample 1: 0s elapsed on either half — the breaker stays open.
    assert engine.is_circuit_open("project_x", FailureCategory.TIMEOUT) is True
    # Sample 2: +500s monotonic (> the 300s timeout) vs -2s wall.
    assert engine.is_circuit_open("project_x", FailureCategory.TIMEOUT) is False


def test_the_heartbeat_stamps_a_datetime_not_a_monotonic_reading(monkeypatch):
    """MEASURED: the opposite contract. update_agent_heartbeat sets
    estimated_available_at from `datetime.now() + timeout`, an instant that is
    COMPARED against other wall-clock stamps in get_available_agents. Under a
    fully faked `time` module the stamp must still be a datetime near real
    now — a monotonic float there would break every comparison that reads it."""
    manager = WorkloadManager()
    manager.register_agent(_agent("agent_hb", max_jobs=2, current_jobs=0))
    monkeypatch.setattr(
        wl_mod,
        "time",
        _SteppingClock(wall=[1000.0, 998.0], mono=[1000.0, 1500.0]),
    )

    manager.update_agent_heartbeat("agent_hb")

    available_at = manager._agents["agent_hb"].estimated_available_at
    assert isinstance(available_at, datetime)
    assert (
        datetime.now()
        < available_at
        <= datetime.now() + timedelta(seconds=manager.config.agent_heartbeat_timeout_seconds + 5)
    )