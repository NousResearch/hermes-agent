"""Regression tests for systemd gateway restart replacement detection (#181743)."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

import hermes_cli.gateway as gateway_cli
from tests.module_clock import install_tick_clock

pwd = pytest.importorskip("pwd")
grp = pytest.importorskip("grp")


@pytest.mark.parametrize("gateway_state", ["running", "startup_failed"])
def test_wait_ignores_stale_runtime_pid_predating_restart(monkeypatch, gateway_state):
    """An old unchanged gateway_state.json PID must not look like a replacement and suppress
    fallback ``systemctl start`` recovery (#181743)."""
    install_tick_clock(monkeypatch, gateway_cli, (0.0, 0.0, 2.0))
    monkeypatch.setattr(gateway_cli.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        gateway_cli,
        "_read_systemd_unit_properties",
        lambda system=False, properties=None: {"ActiveState": "inactive", "MainPID": "0"},
    )
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: None)
    monkeypatch.setattr(
        gateway_cli,
        "_read_gateway_runtime_status",
        lambda: {
            "pid": 999,
            "gateway_state": gateway_state,
            "updated_at": "2026-01-01T00:00:00+00:00",
        },
    )
    replacement_observed: list[bool] = []

    result = gateway_cli._wait_for_systemd_service_restart(
        previous_pid=654,
        timeout=1.0,
        replacement_observed=replacement_observed,
    )

    assert result is False
    assert replacement_observed == []


def test_wait_records_fresh_startup_failed_replacement_with_timestamp(monkeypatch):
    install_tick_clock(monkeypatch, gateway_cli, (0.0, 0.0, 2.0))
    monkeypatch.setattr(gateway_cli.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        gateway_cli,
        "_read_systemd_unit_properties",
        lambda system=False, properties=None: {"ActiveState": "failed", "MainPID": "0"},
    )
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: None)
    fresh_ts = datetime.now(UTC).isoformat()
    monkeypatch.setattr(
        gateway_cli,
        "_read_gateway_runtime_status",
        lambda: {"pid": 777, "gateway_state": "startup_failed", "updated_at": fresh_ts},
    )
    replacement_observed: list[bool] = []

    result = gateway_cli._wait_for_systemd_service_restart(
        previous_pid=654,
        timeout=1.0,
        replacement_observed=replacement_observed,
    )

    assert result is False
    assert replacement_observed == [True]


@pytest.mark.parametrize("stale_kind", ["stale-running-record", "preexisting-recent-startup-failed"])
def test_systemd_restart_recovers_when_runtime_status_predates_restart(monkeypatch, stale_kind):
    """A pre-existing gateway_state.json record must not prevent ``systemd_restart`` from issuing
    the fallback ``systemctl start`` when systemd leaves the unit inactive after graceful exit."""
    if stale_kind == "stale-running-record":
        stale_record = {
            "pid": 999,
            "gateway_state": "running",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }
    else:
        stale_record = {
            "pid": 999,
            "gateway_state": "startup_failed",
            "updated_at": (datetime.now(UTC) - timedelta(seconds=10)).isoformat(),
        }
    calls = []
    sigusr1_sent = False
    started = False

    def fake_graceful(pid, timeout, **_kwargs):
        nonlocal sigusr1_sent
        sigusr1_sent = True
        return True

    def fake_run_systemctl(args, **kwargs):
        nonlocal started
        calls.append(args)
        if args and args[0] == "start":
            started = True
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_running_pid():
        if started:
            return 888
        return None if sigusr1_sent else 654

    def fake_props(system=False, properties=None):
        if started:
            return {"ActiveState": "active", "MainPID": "888"}
        return {"ActiveState": "inactive", "MainPID": "0"}

    def fake_runtime_status():
        if started:
            return {"pid": 888, "gateway_state": "running", "updated_at": datetime.now(UTC).isoformat()}
        return stale_record

    install_tick_clock(monkeypatch, gateway_cli, (0.0, 0.0, 2.0, 0.0, 0.0))
    monkeypatch.setattr(gateway_cli.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(gateway_cli, "_select_systemd_scope", lambda system=False: False)
    monkeypatch.setattr(gateway_cli, "_require_service_installed", lambda action, system=False: None)
    monkeypatch.setattr(gateway_cli, "_preflight_user_systemd", lambda **kwargs: None)
    monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed", lambda system=False: None)
    monkeypatch.setattr(gateway_cli, "_get_restart_exit_wait_budget", lambda: 27.0)
    monkeypatch.setattr(gateway_cli, "_systemd_restart_wait_timeout", lambda system=False: 1.0)
    monkeypatch.setattr("gateway.status.get_running_pid", fake_running_pid)
    monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", fake_graceful)
    monkeypatch.setattr(gateway_cli, "_systemd_service_is_start_limited", lambda system=False: False)
    monkeypatch.setattr(gateway_cli, "_read_systemd_unit_properties", fake_props)
    monkeypatch.setattr(gateway_cli, "_read_gateway_runtime_status", fake_runtime_status)
    monkeypatch.setattr(gateway_cli, "_run_systemctl", fake_run_systemctl)

    gateway_cli.systemd_restart()

    assert [call[0] for call in calls] == ["reset-failed", "start"]


def test_systemd_restart_skips_recovery_for_new_startup_failed_replacement(monkeypatch):
    """A genuinely new runtime record written after SIGUSR1 with ``startup_failed`` must still
    suppress the fallback ``systemctl start``."""
    calls = []
    sigusr1_sent = False
    new_failure_record: dict[str, object] = {}

    def fake_graceful(pid, timeout, **_kwargs):
        nonlocal sigusr1_sent
        sigusr1_sent = True
        new_failure_record.update(
            pid=777,
            gateway_state="startup_failed",
            updated_at=datetime.now(UTC).isoformat(),
        )
        return True

    install_tick_clock(monkeypatch, gateway_cli, (0.0, 0.0, 2.0))
    monkeypatch.setattr(gateway_cli.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(gateway_cli, "_select_systemd_scope", lambda system=False: False)
    monkeypatch.setattr(gateway_cli, "_require_service_installed", lambda action, system=False: None)
    monkeypatch.setattr(gateway_cli, "_preflight_user_systemd", lambda **kwargs: None)
    monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed", lambda system=False: None)
    monkeypatch.setattr(gateway_cli, "_get_restart_exit_wait_budget", lambda: 27.0)
    monkeypatch.setattr(gateway_cli, "_systemd_restart_wait_timeout", lambda system=False: 1.0)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: None if sigusr1_sent else 654)
    monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", fake_graceful)
    monkeypatch.setattr(gateway_cli, "_systemd_service_is_start_limited", lambda system=False: False)
    monkeypatch.setattr(
        gateway_cli,
        "_read_systemd_unit_properties",
        lambda system=False, properties=None: {"ActiveState": "failed", "MainPID": "0"},
    )
    monkeypatch.setattr(
        gateway_cli,
        "_read_gateway_runtime_status",
        lambda: new_failure_record if sigusr1_sent else {"pid": 654, "gateway_state": "running"},
    )
    monkeypatch.setattr(gateway_cli, "_run_systemctl", lambda args, **kwargs: calls.append(args))

    gateway_cli.systemd_restart()

    assert calls == []
