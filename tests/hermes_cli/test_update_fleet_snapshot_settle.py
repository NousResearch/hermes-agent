"""Regression for #111272: wait for a supervised gateway to publish its state.

A systemd restart can report the unit active before the replacement gateway
writes ``gateway_state.json``. The old 30-second fleet snapshot window then
returned no rows, treated a successful restart as incomplete, and left
``fleet_restart_pending`` behind. This test uses a fake monotonic clock and a
late current row to pin the bounded readiness window without starting a live
service.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_cli import update_cmd_fleet
import hermes_cli.update_cmd_fleet_verify as fleet_verify


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_snapshot_waits_for_late_current_gateway_state(monkeypatch) -> None:
    """A current successor published after 30 seconds still completes verification."""
    clock = _FakeClock()
    expected = {"profile": "default", "pid": 202, "code_sha": "new", "state": "current"}

    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **_kwargs: [expected] if clock.now >= 38 else [],
    )

    restart = SimpleNamespace(pre_restart_gateway_pids=[101])

    result = fleet_verify._collect_fleet_snapshot(restart, rows_expected=True)

    assert result == [expected]
    assert clock.now > 30.0
    assert clock.now <= fleet_verify._FLEET_PROBE_SETTLE_TIMEOUT_SECONDS


def test_snapshot_stops_waiting_once_the_restarted_unit_is_dead(monkeypatch) -> None:
    """A successor that exits (unit failed/inactive) fails closed at once, not at the 120s deadline."""
    clock = _FakeClock()
    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: [])
    monkeypatch.setattr(
        update_cmd_fleet, "_systemctl",
        lambda cmd, *, timeout: SimpleNamespace(
            stdout="LoadState=loaded\nActiveState=failed\n", stderr="", returncode=0))

    restart = SimpleNamespace(pre_restart_gateway_pids=[101], restarted_scoped_units={"user/hermes-gateway.service"})
    assert fleet_verify._collect_fleet_snapshot(restart, rows_expected=True) == []
    assert clock.now < 30.0


def test_snapshot_keeps_waiting_when_the_unit_is_unknown_to_the_asked_scope(monkeypatch) -> None:
    """#112466: a user unit recorded as ``system/<name>`` answers ``LoadState=not-found`` in the
    system scope — inconclusive, not a dead successor, so the settle poll runs to its deadline."""
    clock = _FakeClock()
    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: [])

    def systemctl(cmd, *, timeout):
        # Real systemctl shape: the owning (user) scope has the unit loaded and active; the system
        # scope does not know it at all (``is-active`` there would print ``inactive`` rc 4).
        loaded = "--user" in cmd
        return SimpleNamespace(
            stdout=f"LoadState={'loaded' if loaded else 'not-found'}\nActiveState={'active' if loaded else 'inactive'}\n",
            stderr="", returncode=0)

    monkeypatch.setattr(update_cmd_fleet, "_systemctl", systemctl)
    assert fleet_verify._restarted_units_gone(("system/hermes-gateway.service",)) is False

    restart = SimpleNamespace(pre_restart_gateway_pids=[101], restarted_scoped_units={"system/hermes-gateway.service"})
    assert fleet_verify._collect_fleet_snapshot(restart, rows_expected=True) == []
    assert clock.now >= fleet_verify._FLEET_PROBE_SETTLE_TIMEOUT_SECONDS


def test_snapshot_waits_for_the_relaunched_pid_to_publish_its_identity(monkeypatch) -> None:
    """#112634: an ``unknown`` row from a pid that did not exist at update start is a successor still
    booting — keep polling until it turns ``current``; a surviving pre-restart pid settles at once."""
    clock = _FakeClock()
    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    unknown = {"profile": "default", "pid": 34516, "code_sha": None, "code_version": None, "state": "unknown"}
    current = {**unknown, "code_sha": "new", "code_version": "0.21.3", "state": "current"}
    snapshots = iter([[dict(unknown)]] * 5 + [[current]])
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: next(snapshots))
    restart = SimpleNamespace(pre_restart_gateway_pids=[32512], restarted_scoped_units=set())

    assert fleet_verify._collect_fleet_snapshot(restart, rows_expected=True) == [current]
    assert 0 < clock.now <= 2.5

    # Control: the same unknown row for a pid that was already running pre-update is settled as-is.
    clock.now = 0.0
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: [dict(unknown)])
    survivor = SimpleNamespace(pre_restart_gateway_pids=[34516], restarted_scoped_units=set())
    result = fleet_verify._collect_fleet_snapshot(survivor, rows_expected=True)
    assert clock.now == 0.0 and "identity_pending" not in result[0]

    # Still unknown at the deadline: flagged so the matrix prints restart-aware copy, never "predates".
    clock.now = 0.0
    result = fleet_verify._collect_fleet_snapshot(restart, rows_expected=True)
    assert clock.now >= fleet_verify._FLEET_PROBE_SETTLE_TIMEOUT_SECONDS
    assert result[0]["identity_pending"] is True


def test_survivor_sweep_skips_sleep_when_nothing_killed_and_exits_early_when_gone(monkeypatch) -> None:
    """``_force_kill_stuck_gateways`` never sleeps when ``killed_pids`` is empty, returns early once
    killed PIDs exit, and still SIGKILLs PIDs that survive the 3 s grace window."""
    clock = _FakeClock()
    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    monkeypatch.setattr("hermes_cli.gateway._get_service_pids", lambda **_kw: set())

    # Empty killed_pids: zero sleep, zero probe.
    update_cmd_fleet._force_kill_stuck_gateways(set())
    assert clock.now == 0.0

    # Killed PID exits after 0.5 s: returns early without waiting the full 3.0 s.
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda **_kw: [404] if clock.now < 0.5 else [])
    update_cmd_fleet._force_kill_stuck_gateways({404})
    assert 0.5 <= clock.now < 3.0

    # Stuck PID survives past 3.0 s: force-killed + 1.5 s reap sleep.
    clock.now = 0.0
    forced: list[tuple[int, bool]] = []
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda **_kw: [505])
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda _pid: "t0")
    monkeypatch.setattr("gateway.status.terminate_pid",
                        lambda pid, force=False, **_kw: forced.append((pid, force)))
    update_cmd_fleet._force_kill_stuck_gateways({505})
    assert forced == [(505, True)]
    assert clock.now == pytest.approx(4.5)


def test_snapshot_waits_bounded_grace_for_absent_planned_profile(monkeypatch) -> None:
    """A partial fleet at t=0 waits up to the bounded grace for an absent planned profile,
    returns immediately once all planned profiles appear, and caps the wait if one never does."""
    clock = _FakeClock()
    first = {"profile": "default", "pid": 201, "code_sha": "new", "state": "current"}
    second = {"profile": "work", "pid": 202, "code_sha": "new", "state": "current"}
    monkeypatch.setattr(update_cmd_fleet._time, "monotonic", clock.monotonic)
    monkeypatch.setattr(update_cmd_fleet._time, "sleep", clock.sleep)
    monkeypatch.setattr(
        "hermes_cli.update_receipt.collect_fleet_versions",
        lambda **_kwargs: [first, second] if clock.now >= 1.0 else [first],
    )
    restart = SimpleNamespace(pre_restart_gateway_pids=[101, 102], restarted_scoped_units=set())

    rows = fleet_verify._collect_fleet_snapshot(restart, rows_expected=True, expected_profiles={"default", "work"})
    assert rows == [first, second]
    assert clock.now == 1.0

    # Still absent after bounded 2 s grace: returns partial snapshot rather than hanging 40 s.
    clock.now = 0.0
    monkeypatch.setattr("hermes_cli.update_receipt.collect_fleet_versions", lambda **_kwargs: [first])
    rows = fleet_verify._collect_fleet_snapshot(restart, rows_expected=True, expected_profiles={"default", "work"})
    assert rows == [first]
    assert clock.now == fleet_verify._FLEET_MISSING_PROFILE_GRACE_SECONDS
