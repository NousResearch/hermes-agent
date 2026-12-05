"""#151375: before the commit point and the drain, a non-root ``hermes update`` leaves running its own
system unit whose ``ExecStart`` differs from the generated one."""
import getpass
import signal
from types import SimpleNamespace

import pytest

from hermes_cli import gateway as gateway_mod
from hermes_cli import update_cmd_fleet as fleet
from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors, stale_system_unit_home

LEGACY_EXEC = "ExecStart=/home/u/.hermes/hermes-agent/venv/bin/python -m hermes_cli.main gateway run --replace"
MAIN_PID = 4321


def _restart_installed_unit(tmp_path, monkeypatch, edit):
    """Run the update's per-unit restart against an installed system unit (systemctl recorded)."""
    monkeypatch.setattr(gateway_mod, "_SYSTEM_UNIT_DIR", tmp_path)
    home = str(tmp_path / "hermes-home")
    monkeypatch.setattr(gateway_mod, "_hermes_home_for_target_user", lambda _home_dir: home)
    monkeypatch.setattr(gateway_mod, "get_python_path", lambda: "/opt/hermes/env/bin/python")
    monkeypatch.setattr(gateway_mod, "PROJECT_ROOT", tmp_path / "checkout")
    generated = gateway_mod.generate_systemd_unit(system=True, run_as_user=getpass.getuser())
    svc = gateway_mod.get_service_name()
    (tmp_path / f"{svc}.service").write_text("\n".join(map(edit, generated.splitlines())) + "\n", encoding="utf-8")

    calls = []

    def recorded_systemctl(argv, **_kwargs):
        calls.append(argv)
        out = "active\n" if "is-active" in argv else (f"{MAIN_PID}\n" if "show" in argv else "")
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(fleet, "_systemctl", recorded_systemctl)
    monkeypatch.setattr(fleet, "_systemd_unit_owned_by_update", lambda *_a, **_k: True)
    monkeypatch.setattr(fleet, "_needs_sudo", lambda scope: scope == "system")  # non-root updater
    monkeypatch.setattr(fleet, "_sudo_noninteractive_ok", lambda _probe: True)  # passwordless sudo
    drained = []  # a SIGUSR1 drain exits the gateway, and Restart=always respawns the unit as installed
    monkeypatch.setattr(fleet, "_drain_or_signal_gateway_for_update", lambda pid, *_a, **_k: drained.append(pid) or True)
    out = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set())
    fleet._restart_one_systemd_gateway_unit(
        svc, scope="system", scope_cmd=["systemctl"], drain_budget=1.0, _manage_cmd_cache={},
        restarted_services=out.restarted_services, failed_or_stale_units=out.failed_or_stale_units,
        left_running=out.left_running_units)
    mutating = [c for c in calls if {"restart", "start", "reset-failed"} & set(c)]
    return svc, out, mutating, drained


@pytest.mark.platforms("linux")
def test_stale_exec_start_is_left_running_and_reported(tmp_path, monkeypatch, capsys):
    svc, out, mutating, drained = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: LEGACY_EXEC if line.startswith("ExecStart=") else line)

    assert (out.restarted_services, out.failed_or_stale_units, mutating, drained) == ([], [svc], [], [])
    assert f"sudo env HERMES_HOME={tmp_path / 'hermes-home'} hermes gateway restart --system" in capsys.readouterr().out
    assert out.left_running_units == {svc}


@pytest.mark.platforms("linux")
def test_stale_survivor_escalation_skips_only_the_left_running_units_gateways(tmp_path, monkeypatch):
    """Fleet verification sees the untouched gateway on the old SHA. Draining the gateway in that
    unit's cgroup (its MainPID, or one systemd respawned since) lets systemd respawn the stale
    ExecStart; a stale manual gateway is still drained, as before; an unreadable cgroup counts as
    the unit's."""
    from hermes_cli import update_cmd_posix_pause as pause

    svc, out, _mutating, drained = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: LEGACY_EXEC if line.startswith("ExecStart=") else line)
    unit_cgroup = f"/system.slice/{svc}.service"
    cgroups = {
        MAIN_PID: unit_cgroup, 5555: unit_cgroup + "/child",
        777: f"/system.slice/other.service/delegated/{svc}.service",
        888: None,
    }
    monkeypatch.setattr(pause, "_unit_cgroup", lambda scope, unit: unit_cgroup)
    monkeypatch.setattr(pause, "_pid_cgroup", lambda pid: cgroups[pid])
    monkeypatch.setattr(gateway_mod, "_get_service_pids", lambda **kw: {MAIN_PID})
    rows = [{"profile": "default", "pid": pid, "state": "stale", "code_sha": "a" * 40} for pid in cgroups]

    assert signal_stale_fleet_survivors(rows, out, 1.0) == [777]
    assert drained == [777]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("control_group_readable", [True, False])
def test_fleet_manual_sweep_protects_left_running_system_unit_children(
    monkeypatch, capsys, control_group_readable,
):
    """The wrapper is the only supervisor PID; its child must not be treated as manual (#162332)."""
    from hermes_cli import update_cmd_posix_pause as pause

    svc = "hermes-gateway"
    unit_cgroup = f"/system.slice/{svc}.service"
    groups = {
        5555: unit_cgroup + "/child",
        777: f"/system.slice/other.service/delegated/{svc}.service",
        888: None,
    }
    relaunch = []
    signals = []

    def leave_system_unit(_restarted, failed, _scoped, _budget, _pending, left_running):
        failed.append(svc)
        left_running.add(svc)

    def systemctl(argv, **_kwargs):
        assert argv == ["systemctl", "show", svc, "--property=ControlGroup", "--value"]
        return SimpleNamespace(
            returncode=0 if control_group_readable else 1,
            stdout=unit_cgroup + "\n" if control_group_readable else "",
        )

    monkeypatch.setattr(fleet, "_systemctl", systemctl)
    monkeypatch.setattr(fleet, "_restart_systemd_gateway_units", leave_system_unit)
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", lambda pids, **kw: list(pids))
    monkeypatch.setattr(fleet, "_idle_on_demand_gateways", lambda pids: set())
    monkeypatch.setattr(fleet, "_process_start_times", lambda pids: {})
    monkeypatch.setattr(fleet, "_force_kill_stuck_gateways", lambda killed: None)
    monkeypatch.setattr(fleet, "_recover_after_restart_phase_abort",
                        lambda exc, *_a, **_k: pytest.fail(f"restart phase aborted: {exc!r}"))
    monkeypatch.setattr(fleet.os, "kill", lambda pid, signum: signals.append((pid, signum)))
    monkeypatch.setattr(pause, "_pid_cgroup", lambda pid: groups[pid])
    monkeypatch.setattr(pause, "already_restarted", lambda: {"pids": set()})
    monkeypatch.setattr(gateway_mod, "find_gateway_pids", lambda **kw: list(groups))
    monkeypatch.setattr(gateway_mod, "_get_service_pids", lambda **kw: {MAIN_PID})
    monkeypatch.setattr(gateway_mod, "find_profile_gateway_processes",
                        lambda **kw: [SimpleNamespace(pid=5555, profile="default")])
    monkeypatch.setattr(gateway_mod, "_prepare_profile_gateway_update_restart",
                        lambda profile, pid: relaunch.append((profile, pid)))

    restart = fleet._restart_gateway_fleet_after_update(SimpleNamespace(runtimes=[]), gateway_mode=False)

    assert restart.incomplete
    assert relaunch == []
    assert signals == ([(777, signal.SIGTERM)] if control_group_readable else [])
    assert restart.killed_pids == ({777} if control_group_readable else set())
    output = capsys.readouterr().out
    assert "PID 888" in output and "restart is still owed" in output
    assert ("PID 777" in output) is not control_group_readable


@pytest.mark.platforms("linux")
def test_comparison_failure_before_the_unit_read_restarts_as_before(monkeypatch, caplog):
    def unreadable_service_name():
        raise OSError("boom")

    monkeypatch.setattr(gateway_mod, "get_service_name", unreadable_service_name)

    assert stale_system_unit_home("hermes-gateway", "system") is None
    assert "Could not compare hermes-gateway" in caplog.text


@pytest.mark.platforms("linux")
def test_drift_outside_exec_start_still_restarts(tmp_path, monkeypatch):
    svc, out, mutating, drained = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: line.replace("RestartSec=5", "RestartSec=30"))

    assert (out.restarted_services, out.failed_or_stale_units, drained) == ([svc], [], [MAIN_PID])
    assert mutating


@pytest.mark.platforms("linux")
def test_unit_that_cannot_be_compared_restarts_as_before(tmp_path, monkeypatch, caplog):
    """A comparison failure (here a ``User=`` with no passwd entry) must not escape the per-unit loop,
    which catches only timeouts: it would skip every later unit and gateway of the fleet restart."""
    svc, out, mutating, drained = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: "User=no-such-user-151375" if line.startswith("User=") else line)

    assert (out.restarted_services, out.failed_or_stale_units, drained) == ([svc], [], [MAIN_PID])
    assert mutating
    assert f"Could not compare {svc}" in caplog.text


@pytest.mark.platforms("linux")
def test_left_running_unit_gets_no_generic_systemctl_restart_advice(monkeypatch, capsys):
    """``sudo systemctl restart <unit>`` boots the stale ExecStart: the end-of-update warning must not
    advise it for the unit the restart phase left running (its own warning names the root repair)."""
    from hermes_cli import gateway

    def restart_units(restarted, failed, _scoped, _budget, _pending, left_running):
        failed.extend(["hermes-gateway", "hermes-gateway"])  # a failed user unit, then the system one
        left_running.add("hermes-gateway")

    monkeypatch.setattr(gateway, "find_gateway_pids", lambda **kw: [MAIN_PID])
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", lambda pids, **kw: list(pids))
    monkeypatch.setattr(fleet, "_gateway_drain_budget", lambda: 1.0)
    monkeypatch.setattr(fleet, "_restart_systemd_gateway_units", restart_units)
    monkeypatch.setattr(fleet, "_restart_manual_gateways", lambda out, budget: None)
    monkeypatch.setattr(fleet, "_force_kill_stuck_gateways", lambda killed: None)
    monkeypatch.setattr(gateway, "is_macos", lambda: False)
    monkeypatch.setattr(fleet, "_recover_after_restart_phase_abort",
                        lambda exc, *_a, **_k: pytest.fail(f"restart phase aborted: {exc!r}"))

    restart = fleet._restart_gateway_fleet_after_update(SimpleNamespace(runtimes=[]), gateway_mode=False)

    assert (restart.failed_or_stale_units, restart.unrestarted_units, restart.incomplete) == (
        ["hermes-gateway", "hermes-gateway"], ["hermes-gateway"], True)
    capsys.readouterr()
    fleet._warn_incomplete_gateway_fleet_restart(restart.unrestarted_units, restart.left_running_units)
    advice = capsys.readouterr().out
    assert "systemctl --user restart <unit>" in advice  # the failed user twin keeps its advice
    assert "# system-scope (not hermes-gateway: use the root command above)" in advice
