"""Launchd lifecycle contracts with fake time and no live process operations."""

import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway import status
from gateway.restart import LAUNCHD_GUI_EXIT_TIMEOUT_CLAMP_S
from hermes_cli import gateway as gateway_cli
from hermes_cli.service_manager import LaunchdServiceManager, SystemdServiceManager


@pytest.fixture(autouse=True)
def isolated_launchd(monkeypatch, tmp_path):
    """Trap unintended execution even when a regression is present."""
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected process operation")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(gateway_cli, "terminate_pid", forbidden)
    monkeypatch.setattr(status, "get_running_pid", lambda: None)
    monkeypatch.setattr(status, "get_process_start_time", forbidden)
    monkeypatch.setattr(gateway_cli, "_mark_planned_stop", lambda pid=None: None)
    monkeypatch.setattr(gateway_cli, "_launchd_domain", lambda: "gui/501")
    monkeypatch.setattr(gateway_cli, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: tmp_path / "gateway.plist")
    monkeypatch.setattr(gateway_cli, "_append_launchd_reload_log", lambda message: None)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(gateway_cli.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(gateway_cli.time, "sleep", sleep)
    return clock


@pytest.mark.parametrize("error", [PermissionError, OSError, ProcessLookupError])
@pytest.mark.parametrize("exited", [False, True])
def test_force_error_requires_fresh_absence(monkeypatch, clock, error, exited):
    live: list[int | None] = [4242]
    monkeypatch.setattr(status, "get_running_pid", lambda: live[0])
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 100)

    def terminate(pid, **kwargs):
        assert (pid, kwargs) == (4242, {"force": True, "expected_start_time": 100})
        if exited:
            live[0] = None
        raise error("cannot signal")

    monkeypatch.setattr(gateway_cli, "terminate_pid", terminate)
    assert gateway_cli._wait_for_gateway_exit(timeout=1, force_after=0) is exited


@pytest.mark.parametrize("replacement_pid,replacement_start", [(5252, 100), (4242, 200), (4242, None)])
def test_wait_refuses_replacement_identity(monkeypatch, clock, replacement_pid, replacement_start):
    monkeypatch.setattr(status, "get_running_pid", lambda: 4242 if clock.now == 0 else replacement_pid)
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 100 if clock.now == 0 else replacement_start)
    terminate = Mock()
    monkeypatch.setattr(gateway_cli, "terminate_pid", terminate)

    assert gateway_cli._wait_for_gateway_exit(timeout=1, force_after=0.2) is False
    terminate.assert_not_called()


def test_wait_refuses_missing_initial_identity(monkeypatch, clock):
    monkeypatch.setattr(status, "get_running_pid", lambda: 4242)
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: None)
    terminate = Mock()
    monkeypatch.setattr(gateway_cli, "terminate_pid", terminate)

    assert gateway_cli._wait_for_gateway_exit(timeout=1, force_after=0) is False
    terminate.assert_not_called()


def test_wait_force_keeps_original_identity(monkeypatch, clock):
    live: list[int | None] = [4242]
    monkeypatch.setattr(status, "get_running_pid", lambda: live[0])
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 100)

    def terminate(pid, **kwargs):
        assert (pid, kwargs) == (4242, {"force": True, "expected_start_time": 100})
        live[0] = None

    terminate_mock = Mock(side_effect=terminate)
    monkeypatch.setattr(gateway_cli, "terminate_pid", terminate_mock)
    assert gateway_cli._wait_for_gateway_exit(timeout=1, force_after=0.2) is True
    terminate_mock.assert_called_once()


def test_wait_already_absent(monkeypatch, clock):
    assert gateway_cli._wait_for_gateway_exit(timeout=1) is True


@pytest.mark.parametrize("stopped", [False, True])
def test_stop_reports_observed_outcome(monkeypatch, capsys, stopped):
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(subprocess, "run", run)
    wait = Mock(return_value=stopped)
    monkeypatch.setattr(gateway_cli, "_wait_for_gateway_exit", wait)

    assert gateway_cli.launchd_stop() is stopped
    assert ("✓ Service stopped" in capsys.readouterr().out) is stopped
    wait.assert_called_once_with(timeout=10.0, force_after=5.0, identity=(None, None))
    assert run.call_args.kwargs["capture_output"] is True


@pytest.fixture
def gateway_4242(monkeypatch, tmp_path):
    """gateway.pid names PID 4242 (start 100) that only a force signal ends; the real marker writer runs."""
    from hermes_cli.gateway_profile_lifecycle import mark_planned_stop
    gw = SimpleNamespace(live=[4242], parent=None, marker=tmp_path / "planned-stop.json")
    monkeypatch.setattr(status, "get_running_pid", lambda *args, **kwargs: gw.live[0])
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: 100)
    monkeypatch.setattr(status, "_get_process_start_time", lambda pid: 100)
    monkeypatch.setattr(status, "_get_planned_stop_marker_path", lambda: gw.marker)
    monkeypatch.setattr(gateway_cli, "_mark_planned_stop", mark_planned_stop)
    monkeypatch.setattr(gateway_cli, "_get_parent_pid", lambda pid: gw.parent if pid == 4242 else None)
    gw.terminate = Mock(side_effect=lambda pid, **kwargs: gw.live.__setitem__(0, None))
    monkeypatch.setattr(gateway_cli, "terminate_pid", gw.terminate)
    return gw


def fake_launchctl(monkeypatch, *, list_rc=0, list_out="", print_rc=0, print_out="", bootout_rc=0):
    def run(cmd, **kwargs):
        if cmd[1] == "list":
            return SimpleNamespace(returncode=list_rc, stdout=list_out, stderr="")
        if cmd[1] == "print":
            return SimpleNamespace(returncode=print_rc, stdout=print_out, stderr="")
        assert cmd[1] == "bootout"
        if bootout_rc:
            raise subprocess.CalledProcessError(bootout_rc, cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    run_mock = Mock(side_effect=run)
    monkeypatch.setattr(subprocess, "run", run_mock)
    return run_mock


@pytest.mark.parametrize("job_pid", [777, 4242])  # osascript-wrapped job, or a legacy direct job
@pytest.mark.parametrize("exits", [True, False])
def test_uninstall_stops_only_the_service_owned_gateway(monkeypatch, clock, tmp_path, capsys, gateway_4242, job_pid, exits):
    plist = tmp_path / "gateway.plist"
    plist.write_text("existing definition", encoding="utf-8")
    gateway_4242.parent = 777
    # Bootout returns while work is still draining. Only launchd owns escalation.
    drain_until = LAUNCHD_GUI_EXIT_TIMEOUT_CLAMP_S - 1
    if exits:
        monkeypatch.setattr(status, "get_running_pid", lambda **kw: 4242 if clock.now < drain_until else None)
    fake_launchctl(monkeypatch, print_out=f"pid = {job_pid}\n")

    if exits:
        gateway_cli.launchd_uninstall()
    else:
        with pytest.raises(gateway_cli.LaunchdStopError, match="preserving the launchd plist"):
            gateway_cli.launchd_uninstall()
    assert json.loads(gateway_4242.marker.read_text(encoding="utf-8"))["target_pid"] == 4242
    gateway_4242.terminate.assert_not_called()
    assert clock.now >= (drain_until if exits else LAUNCHD_GUI_EXIT_TIMEOUT_CLAMP_S)
    assert plist.exists() is not exits
    assert ("✓ Service uninstalled" in capsys.readouterr().out) is exits


@pytest.mark.parametrize("launchctl", [
    {"print_rc": 3, "bootout_rc": 3},  # unloaded job
    {"print_rc": 113, "bootout_rc": 113},
    {"print_out": "state = not running\n"},  # registered but idle: bootout succeeds, nothing ran
    {"print_out": "pid = 777\n"},  # the job runs, but not the process gateway.pid names
])
def test_uninstall_leaves_a_manual_gateway_alone(monkeypatch, clock, tmp_path, capsys, gateway_4242, launchctl):
    plist = tmp_path / "gateway.plist"
    plist.write_text("existing definition", encoding="utf-8")
    gateway_4242.parent = 1  # `hermes gateway run` in a terminal: same home and gateway.pid, no service.
    fake_launchctl(monkeypatch, **launchctl)

    gateway_cli.launchd_uninstall()
    assert not gateway_4242.marker.exists()
    gateway_4242.terminate.assert_not_called()
    assert gateway_4242.live == [4242]
    assert not plist.exists()
    assert "✓ Service uninstalled" in capsys.readouterr().out


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("exits", [True, False])
def test_cross_session_uninstall_waits_for_the_target_gateway(monkeypatch, clock, tmp_path, capsys, gateway_4242, exits):
    plist = tmp_path / "gateway.plist"
    plist.write_text("existing definition", encoding="utf-8")
    gateway_4242.parent = 777
    if exits:
        monkeypatch.setattr(status, "get_running_pid", lambda **kw: 4242 if clock.now < 8 else None)
    domain = Mock(side_effect=["gui/501", "user/501"])
    monkeypatch.setattr(gateway_cli, "_launchd_domain", domain)
    run = fake_launchctl(monkeypatch, list_rc=113, print_out="pid = 777\n")

    if exits:
        gateway_cli.launchd_uninstall()
    else:
        with pytest.raises(gateway_cli.LaunchdStopError, match="preserving the launchd plist"):
            gateway_cli.launchd_uninstall()

    assert gateway_4242.marker.exists()
    assert json.loads(gateway_4242.marker.read_text(encoding="utf-8"))["target_pid"] == 4242
    gateway_4242.terminate.assert_not_called()
    assert clock.now >= 8
    assert plist.exists() is not exits
    assert ("✓ Service uninstalled" in capsys.readouterr().out) is exits
    domain.assert_called_once_with()
    assert [call.args[0] for call in run.call_args_list] == [
        ["launchctl", "print", "gui/501/ai.hermes.gateway"],
        ["launchctl", "bootout", "gui/501/ai.hermes.gateway"],
    ]


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("probe", [1, 5, 125, subprocess.TimeoutExpired("launchctl", 5), OSError("unavailable")])
def test_uninstall_preserves_definition_when_ownership_probe_is_unavailable(monkeypatch, tmp_path, capsys, gateway_4242, probe):
    plist = tmp_path / "gateway.plist"
    plist.write_text("existing definition", encoding="utf-8")
    run = Mock(side_effect=probe if isinstance(probe, Exception) else None,
               return_value=SimpleNamespace(returncode=probe, stdout="", stderr="unavailable"))
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(gateway_cli.LaunchdStopError, match="preserving the launchd plist"):
        gateway_cli.launchd_uninstall()

    assert plist.read_text(encoding="utf-8") == "existing definition"
    assert not gateway_4242.marker.exists()
    gateway_4242.terminate.assert_not_called()
    run.assert_called_once()
    assert run.call_args.args[0] == ["launchctl", "print", "gui/501/ai.hermes.gateway"]
    assert "✓ Service uninstalled" not in capsys.readouterr().out


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("original_pid,original_start,replacement_pid", [
    (4242, 100, 5252),
    (4242, 100, 4242),  # PID reuse during bootout
    (None, None, 5252),  # No original gateway must not authorize stopping a later one.
    (4242, None, 5252),
    (4242, None, 4242),  # An unverifiable original must not acquire an identity after bootout.
])
def test_stop_refuses_gateway_replaced_during_bootout(
    monkeypatch, clock, capsys, gateway_4242, original_pid, original_start, replacement_pid,
):
    gateway_4242.live[0] = original_pid
    start = [original_start]
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: start[0])

    def bootout(cmd, **kwargs):
        assert cmd == ["launchctl", "bootout", "gui/501/ai.hermes.gateway"]
        gateway_4242.live[0] = replacement_pid
        start[0] = 200
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", bootout)

    assert gateway_cli.launchd_stop() is False
    gateway_4242.terminate.assert_not_called()
    assert gateway_4242.live == [replacement_pid]
    assert "✓ Service stopped" not in capsys.readouterr().out


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("job_pid", [777, 4242])
def test_uninstall_preserves_definition_when_owned_gateway_start_is_unknown(
    monkeypatch, tmp_path, capsys, gateway_4242, job_pid,
):
    plist = tmp_path / "gateway.plist"
    plist.write_text("existing definition", encoding="utf-8")
    gateway_4242.parent = 777
    monkeypatch.setattr(status, "get_process_start_time", lambda pid: None)
    run = fake_launchctl(monkeypatch, print_out=f"pid = {job_pid}\n")

    with pytest.raises(gateway_cli.LaunchdStopError, match="preserving the launchd plist"):
        gateway_cli.launchd_uninstall()

    assert plist.read_text(encoding="utf-8") == "existing definition"
    assert not gateway_4242.marker.exists()
    gateway_4242.terminate.assert_not_called()
    assert gateway_4242.live == [4242]
    run.assert_called_once()
    assert run.call_args.args[0] == ["launchctl", "print", "gui/501/ai.hermes.gateway"]
    assert "✓ Service uninstalled" not in capsys.readouterr().out


@pytest.mark.parametrize("code", [3, 5])
def test_stop_still_reaps_detached_fallback(monkeypatch, clock, capsys, gateway_4242, code):
    fake_launchctl(monkeypatch, list_rc=113, bootout_rc=code)
    assert gateway_cli.launchd_stop() is True
    assert json.loads(gateway_4242.marker.read_text(encoding="utf-8"))["target_pid"] == 4242
    gateway_4242.terminate.assert_called_once_with(4242, force=True, expected_start_time=100)
    assert "✓ Service stopped" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["facade", "installed", "manager"])
def test_failed_stop_propagates_through_public_callers(monkeypatch, entry, capsys):
    monkeypatch.setattr(subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0)))
    monkeypatch.setattr(gateway_cli, "_wait_for_gateway_exit", lambda **kwargs: False)
    monkeypatch.setattr(gateway_cli, "_installed_service_kind", lambda: "launchd")

    with pytest.raises(gateway_cli.LaunchdStopError):
        if entry == "facade":
            gateway_cli._service_call("launchd", "stop")
        elif entry == "installed":
            gateway_cli._stop_installed_service(False)
        else:
            LaunchdServiceManager().stop("ignored")
    assert "✓ Service stopped" not in capsys.readouterr().out


@pytest.mark.platforms("macos")
def test_manager_preserves_bootout_failure(monkeypatch):
    run = fake_launchctl(monkeypatch, bootout_rc=1)
    with pytest.raises(gateway_cli.LaunchdStopError) as caught:
        LaunchdServiceManager().stop("ignored")
    assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)
    run.assert_called_once()
    assert run.call_args.args[0][1] == "bootout"


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("entry,all_profiles", [("stop", False), ("stop", True), ("restart", True)])
@pytest.mark.parametrize("bootout_rc", [1, 0], ids=["bootout-failed", "gateway-still-running"])
def test_failed_managed_stop_aborts_cli(monkeypatch, clock, capsys, gateway_4242, entry, all_profiles, bootout_rc):
    gateway_4242.terminate.side_effect = None  # The process survives even a force signal.
    run = fake_launchctl(monkeypatch, bootout_rc=bootout_rc)
    monkeypatch.setattr(gateway_cli, "_installed_service_kind", lambda: "launchd")
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.profile_lifecycle", lambda *a: False)
    monkeypatch.setattr("hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live", lambda *a: None)
    monkeypatch.setattr(gateway_cli, "find_gateway_pids", lambda: [4242])
    monkeypatch.setattr(gateway_cli, "_host_multiplexer_for_all_verb", lambda: None)
    monkeypatch.setattr(gateway_cli, "_dispatch_all_via_service_manager_if_s6", lambda *a: False)
    monkeypatch.setattr(gateway_cli, "_dispatch_via_service_manager_if_s6", lambda *a: False)
    monkeypatch.setattr(gateway_cli, "stop_profile_gateway", lambda: pytest.fail("unexpected manual stop"))
    monkeypatch.setattr(gateway_cli, "kill_gateway_processes", lambda **kw: pytest.fail("unexpected sweep"))
    monkeypatch.setattr(gateway_cli, "launchd_start", lambda: pytest.fail("unexpected start"))

    with pytest.raises(SystemExit) as caught:
        gateway_cli.gateway_command(SimpleNamespace(gateway_command=entry, all=all_profiles))
    assert caught.value.code == 1
    if bootout_rc:
        gateway_4242.terminate.assert_not_called()
    else:
        gateway_4242.terminate.assert_called_once_with(4242, force=True, expected_start_time=100)
    run.assert_called_once()
    assert run.call_args.args[0][1] == "bootout"
    assert "✓" not in capsys.readouterr().out


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("code", [5, 125])
def test_uninstall_requires_confirmed_bootout_even_without_gateway_pid(monkeypatch, tmp_path, capsys, code):
    plist = tmp_path / "gateway.plist"
    plist.write_bytes(b"existing definition")
    fake_launchctl(monkeypatch, bootout_rc=code)
    with pytest.raises(gateway_cli.LaunchdStopError):
        gateway_cli.launchd_uninstall()
    assert plist.read_bytes() == b"existing definition"
    assert "✓" not in capsys.readouterr().out


@pytest.mark.platforms("macos")
def test_uninstall_refuses_unverified_ancestry(monkeypatch, tmp_path, gateway_4242):
    plist = tmp_path / "gateway.plist"
    plist.write_bytes(b"existing definition")
    run = fake_launchctl(monkeypatch, print_out="pid = 777\n")
    gateway_4242.parent = None  # The parent lookup failed before reaching init.
    with pytest.raises(gateway_cli.LaunchdStopError):
        gateway_cli.launchd_uninstall()
    run.assert_called_once()
    assert run.call_args.args[0][1] == "print"
    assert plist.read_bytes() == b"existing definition"
    assert not gateway_4242.marker.exists()
    gateway_4242.terminate.assert_not_called()


def test_stop_success_through_launchd_manager(monkeypatch):
    monkeypatch.setattr(gateway_cli, "launchd_stop", lambda: True)
    assert LaunchdServiceManager().stop("ignored") is None


def test_systemd_false_return_keeps_native_semantics(monkeypatch):
    monkeypatch.setattr(gateway_cli, "systemd_stop", lambda **kwargs: False)
    assert gateway_cli._service_call("systemd", "stop") is False
    assert SystemdServiceManager().stop("ignored") is None


@pytest.mark.parametrize("deadline,spent,expected", [
    (None, (27, 2), [30, 3, 1]),
    (5, (4, 0.5), [5, 1, 0.5]),
])
def test_bootstrap_eio_recovery_shares_one_budget(monkeypatch, clock, deadline, spent, expected):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd[1], kwargs))
        if len(calls) == 1:
            clock.now += spent[0]
            raise subprocess.CalledProcessError(5, cmd)
        if cmd[1] == "bootout":
            clock.now += spent[1]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    options = {} if deadline is None else {"deadline": deadline}
    gateway_cli._launchctl_bootstrap("gui/501", "gateway.plist", "ai.hermes.gateway", **options)
    assert [verb for verb, kwargs in calls] == ["bootstrap", "bootout", "bootstrap"]
    assert [kwargs["timeout"] for verb, kwargs in calls] == expected
    assert calls[1][1]["capture_output"] is True


@pytest.mark.parametrize("entry", ["bootstrap", "retry"])
def test_expired_deadline_does_no_work(monkeypatch, clock, entry):
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout='"PID" = 4242;', stderr=""))
    monkeypatch.setattr(subprocess, "run", run)
    if entry == "bootstrap":
        with pytest.raises(subprocess.TimeoutExpired):
            gateway_cli._launchctl_bootstrap("gui/501", "gateway.plist", "ai.hermes.gateway", deadline=0)
    else:
        assert gateway_cli._retry_launchctl_bootstrap_until_registered(
            "gui/501", "gateway.plist", "ai.hermes.gateway", deadline=0,
        ) is False
    run.assert_not_called()
    assert clock.sleeps == []


@pytest.mark.parametrize("spent", [9, 10])
def test_retry_bounds_supervision_probe_by_remaining_time(monkeypatch, clock, spent):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd[1], kwargs["timeout"]))
        if cmd[1] == "bootstrap":
            clock.now += spent
        return SimpleNamespace(returncode=0, stdout='"PID" = 4242;', stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert gateway_cli._retry_launchctl_bootstrap_until_registered(
        "gui/501", "gateway.plist", "ai.hermes.gateway", deadline=10,
    ) is (spent < 10)
    assert calls == ([("bootstrap", 10), ("list", 1)] if spent == 9 else [("bootstrap", 10)])
    assert clock.sleeps == []


def test_retry_forwards_deadline_and_caps_final_sleep(monkeypatch, clock):
    bootstrap = Mock(side_effect=subprocess.CalledProcessError(1, ["launchctl", "bootstrap"]))
    monkeypatch.setattr(gateway_cli, "_launchctl_bootstrap", bootstrap)

    assert gateway_cli._retry_launchctl_bootstrap_until_registered(
        "gui/501", "gateway.plist", "ai.hermes.gateway", deadline=0.5,
    ) is False
    assert clock.sleeps == [0.5]
    bootstrap.assert_called_once_with(
        "gui/501", "gateway.plist", "ai.hermes.gateway", timeout=30, deadline=0.5,
    )


@pytest.mark.parametrize("code", [1, 5, 125])
def test_bootstrap_preserves_terminal_error_for_native_callers(monkeypatch, clock, code):
    calls = []
    failure = subprocess.CalledProcessError(code, ["launchctl", "bootstrap"], stderr="diagnostic")

    def run(cmd, **kwargs):
        calls.append(cmd[1])
        if cmd[1] == "bootstrap":
            raise failure
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        gateway_cli._launchctl_bootstrap("gui/501", "gateway.plist", "ai.hermes.gateway")
    assert caught.value is failure
    assert caught.value.stderr == "diagnostic"
    assert calls == (["bootstrap", "bootout", "bootstrap"] if code == 5 else ["bootstrap"])


def test_bootstrap_stops_recovery_when_bootout_uses_remaining_budget(monkeypatch, clock):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd[1], kwargs["timeout"]))
        if cmd[1] == "bootstrap" and len(calls) == 1:
            clock.now += 29
            raise subprocess.CalledProcessError(5, cmd)
        clock.now += 1
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        gateway_cli._launchctl_bootstrap("gui/501", "gateway.plist", "ai.hermes.gateway")
    assert calls == [("bootstrap", 30), ("bootout", 1)]
