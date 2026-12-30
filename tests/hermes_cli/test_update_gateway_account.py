"""``hermes update`` restarts a manually started gateway only when it runs as the updater's account.

A real process stands in for the gateway and goes through the real process scan, home check and stop;
only the ids psutil reports for it are replaced, since a test runner cannot start another account's
process.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest

from gateway.status import get_process_start_time
from gateway.webapp_listener import _OWNER_MARKER
from hermes_cli import (
    gateway as gw, process_identity, update_cmd_fleet as fleet, update_cmd_fleet_verify as verify, update_cmd_posix_pause as pause,
    update_inventory, update_pause_record, update_receipt,
)

ME = os.geteuid() if hasattr(os, "geteuid") else 0


def _lookalike(test):
    return pytest.mark.platforms("posix")(pytest.mark.spawns_gateway_lookalike(test))


def _linux_lookalike(test):
    """The test may say how Linux recorded the start of a process."""
    return pytest.mark.platforms("linux")(pytest.mark.spawns_gateway_lookalike(test))


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """A live ``hermes -p default gateway run`` on the updating home, not under any service."""
    home = tmp_path / "home" / ".hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("webapp:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home.parent))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(update_receipt, "_profile_homes", lambda: [("default", home)])
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=False: set())
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_drain_budget", lambda: 10.0)
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    script = tmp_path / "bin" / "hermes"
    script.parent.mkdir()
    script.write_text("import time\nprint('up', flush=True)\ntime.sleep(120)\n", encoding="utf-8")
    argv = [sys.executable, str(script), "-p", "default", "gateway", "run"]
    env = {"PATH": os.environ["PATH"], "HOME": str(home.parent), "HERMES_HOME": str(home)}
    proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "up"
        yield SimpleNamespace(proc=proc, pid=proc.pid, home=home, argv=argv)
    finally:
        proc.kill()
        proc.wait(timeout=10)
        proc.stdout.close()


def _report_ids(monkeypatch, pid: int, ids) -> None:
    """psutil answers ``ids()`` for *pid* (an exception is raised) and the truth for every other process."""
    real = psutil.Process.uids

    def uids(self):
        if self.pid != pid:
            return real(self)
        answer = ids()
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(real=answer[0], effective=answer[1], saved=answer[2])

    monkeypatch.setattr(psutil.Process, "uids", uids)


def _outcome():
    return fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )


def _restart_phase(monkeypatch):
    """The whole post-update restart phase, with no service manager to restart anything through."""
    monkeypatch.setattr(fleet, "_restart_systemd_gateway_units", lambda *_a, **_kw: None)
    monkeypatch.setattr(fleet, "_restart_macos_launchd_gateways", lambda *_a, **_kw: None)
    monkeypatch.setattr(fleet, "_gateway_drain_budget", lambda: 5.0)
    monkeypatch.setattr("hermes_cli.update_host_obligation.mark_host_restart_completed", lambda *_a: None)
    return fleet._restart_gateway_fleet_after_update(None, gateway_mode=False)


@_lookalike
@pytest.mark.parametrize("ids, named", [
    ((ME + 1, ME + 1, ME + 1), "another account"),
    ((ME + 1, ME, ME), "another account"),
    ((ME, ME, ME + 1), "another account"),
    (psutil.AccessDenied(), "an account that could not be read"),
], ids=["every_id_differs", "only_real_id_differs", "only_saved_id_differs", "ids_unreadable"])
def test_gateway_of_another_account_keeps_running_and_is_named_once(gateway, monkeypatch, capsys, ids, named):
    _report_ids(monkeypatch, gateway.pid, lambda: ids)
    update_receipt.begin_update_receipt()

    assert pause.pause_at_commit_point() is None
    assert pause._RUN["unmapped"] == []

    # The restart phase finds it as well, here through the home's PID file.
    monkeypatch.setattr(gw, "find_profile_gateway_processes", lambda **_kw: [
        gw.ProfileGatewayProcess(profile="default", path=gateway.home, pid=gateway.pid)])
    monkeypatch.setattr(gw, "_prepare_profile_gateway_update_restart",
                        lambda *_a: pytest.fail("a restart was armed for a gateway left alone"))
    out = _restart_phase(monkeypatch)
    assert out.killed_pids == set() and out.incomplete is False
    assert gateway.pid not in fleet._surviving_gateway_pids_after_failed_restart()

    # Its older code is not a restart this update still owes, and nothing signals it for that.
    (gateway.home / "gateway_state.json").write_text(json.dumps({
        "gateway_state": "running", "kind": "hermes-gateway", "pid": gateway.pid, "argv": gateway.argv,
        "code_sha": "f" * 40, "code_version": "0.0.1"}), encoding="utf-8")
    monkeypatch.setattr("gateway.status.live_gateway_pid_for_home", lambda _home: gateway.pid)
    monkeypatch.setattr("hermes_cli.version_info.get_code_identity",
                        lambda refresh=False: {"sha": "a" * 40, "version": "1.0"})
    rows = update_receipt.collect_fleet_versions()
    assert [row["pid"] for row in rows] == [gateway.pid] and update_receipt.row_is_external(rows[0])
    assert update_receipt.print_fleet_version_matrix(rows) is False

    assert gateway.proc.poll() is None, "the gateway was stopped"
    text = capsys.readouterr().out
    assert text.count(f"↷ PID {gateway.pid}: gateway process of {named} — left alone") == 1, text
    assert "restart it from its own account" in text


@_lookalike
def test_current_gateway_of_another_account_is_not_owed_on_catch_up(gateway, monkeypatch):
    """A stale sibling prevents the all-current fast path, then restarts successfully."""
    _report_ids(monkeypatch, gateway.pid, lambda: (ME + 1,) * 3)
    sha = "a" * 40
    monkeypatch.setattr(update_receipt, "_socket_identity", lambda home: (gateway.pid, {"code_sha": sha}))
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kw: {"sha": sha})
    monkeypatch.setattr(verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: [])
    monkeypatch.setattr(fleet, "_write_fleet_restart_pending_marker", lambda **kw: True)
    monkeypatch.setattr(fleet, "_clear_fleet_restart_pending_marker", lambda: None)
    monkeypatch.setattr(verify, "_named_gateways_still_owed", lambda: False)
    plan = update_inventory.UpdatePlan(runtimes=[
        update_inventory.RuntimeRecord("gateway", "default", gateway.pid, code_sha=sha),
        update_inventory.RuntimeRecord("gateway", "work", 123, code_sha="b" * 40),
    ])
    out = _outcome()
    out.relaunched_profiles.append("work")
    update_receipt.begin_update_receipt()
    receipt = update_receipt._current.get()
    verify._verify_fleet_after_update(out, _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=False)
    assert [row["outcome"] for row in receipt.data["runtime_outcomes"]] == ["external", "restarted"]
    assert not out.incomplete
    # The gateway does run this checkout: the pending-restart checks still see it as current.
    row = update_receipt.collect_fleet_versions()[0]
    assert row["state"] == "current" and not update_receipt.row_is_external(row)


@pytest.mark.platforms("posix")
def test_service_managers_are_asked_once_per_fleet_snapshot(tmp_path, monkeypatch):
    """Whatever the number of rows, and after the last one was read; the next snapshot asks again."""
    pids = {"one": 4000001, "two": 4000002, "three": 4000003, "service": 4000004, "unverified": 4000005}
    asked = []

    def identity(home):
        asked.append("row")
        return None if home.name == "unverified" else (pids[home.name], {"code_sha": "b" * 40})

    monkeypatch.setattr(update_receipt, "_profile_homes", lambda: [(name, tmp_path / name) for name in pids])
    monkeypatch.setattr(update_receipt, "_socket_identity", identity)
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kw: {"sha": "a" * 40})
    monkeypatch.setattr(update_receipt, "_gateway_code_root", lambda pid, home: None)
    monkeypatch.setattr("gateway.status.read_runtime_status", lambda path: {"pid": pids[path.parent.name]})
    monkeypatch.setattr("gateway.status.live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr("gateway.status.runtime_status_pid_is_live", lambda record: True)
    monkeypatch.setattr(process_identity, "process_account", lambda pid: "other")
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=False: asked.append("services") or {pids["service"]})

    for _snapshot in range(2):
        asked.clear()
        states = {row["profile"]: row["state"] for row in update_receipt.collect_fleet_versions()}
        assert states == dict.fromkeys(("one", "two", "three"), "other_account") | {"service": "stale", "unverified": "unknown"}
        assert asked == ["row"] * 5 + ["services"]


@_lookalike
def test_other_account_isolated_owner_protects_checkout_without_replay(gateway, monkeypatch):
    _report_ids(monkeypatch, gateway.pid, lambda: (ME + 1,) * 3)
    (gateway.home / _OWNER_MARKER).write_text(
        json.dumps({"pid": gateway.pid, "ct": get_process_start_time(gateway.pid)}), encoding="utf-8")
    refusal = pause.pause_at_commit_point()
    assert gateway.proc.poll() is None and not pause._RUN["unmapped"]
    assert refusal and "Checkout unchanged" in refusal


@_lookalike
@pytest.mark.parametrize("recorded", [False, True], ids=["only_its_environment_names_the_home", "home_records_its_pid"])
def test_configured_isolation_guards_only_a_gateway_the_home_records(gateway, monkeypatch, recorded):
    """The setting alone says nothing about a process of another account: the home must name it."""
    _report_ids(monkeypatch, gateway.pid, lambda: (ME + 1,) * 3)
    monkeypatch.setattr("gateway.webapp_listener.webapp_settings", lambda _home: SimpleNamespace(isolate_listener=True))
    if recorded:
        (gateway.home / "gateway.pid").write_text(json.dumps({
            "pid": gateway.pid, "kind": "hermes-gateway", "argv": gateway.argv,
            "start_time": get_process_start_time(gateway.pid), "hermes_home": str(gateway.home)}), encoding="utf-8")
    assert bool(pause.pause_at_commit_point()) is recorded
    assert gateway.proc.poll() is None and not pause._RUN["unmapped"]


@_lookalike
def test_undecodable_cgroup_name_does_not_abort_the_restart(gateway, monkeypatch, tmp_path):
    _report_ids(monkeypatch, gateway.pid, lambda: (ME + 1,) * 3)
    sample, path = tmp_path / "cgroup", pause.Path
    sample.write_bytes(b"0::/zz\xff.service\n")
    monkeypatch.setattr(pause, "Path", lambda name: sample if name == f"/proc/{gateway.pid}/cgroup" else path(name))
    monkeypatch.setattr(fleet, "_recover_after_restart_phase_abort",
                        lambda exc, plan, out, **kw: out.phase_errors.append(str(exc)))
    assert _restart_phase(monkeypatch).phase_errors == []

    # The unit's own part of the path stays readable, so the process still counts as inside it.
    sample.write_bytes(b"0::/system.slice/hermes-gateway.service/zz\xff\n")
    assert pause._inside(pause._pid_cgroup(gateway.pid), "/system.slice/hermes-gateway.service")


@contextlib.contextmanager
def _shell(tmp_path, gateway, script: str, *argv: str, set_user_id: bool = False):
    """A shell that runs *script* with *argv*; yields it and its first line. *set_user_id*: it counts as
    started with set-user-ID permissions, which a test runner cannot give to a program."""
    program, path = shutil.which("sh"), tmp_path / argv[0]
    path.parent.mkdir(exist_ok=True)
    path.write_text(script, encoding="utf-8")
    env = {"PATH": os.environ["PATH"], "HOME": str(gateway.home.parent), "HERMES_HOME": str(gateway.home)}
    proc = subprocess.Popen([program, str(path), *argv[1:]], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    children = []
    try:
        line = proc.stdout.readline().strip()
        children = psutil.Process(proc.pid).children(recursive=True)
        with pytest.MonkeyPatch.context() as patched:
            if set_user_id:
                real = process_identity._program_start
                patched.setattr(process_identity, "_program_start", lambda pid: (b"", True) if pid == proc.pid else real(pid))
            yield proc, line
    finally:
        for running in (*children, proc):
            with contextlib.suppress(psutil.NoSuchProcess):
                running.kill()
        proc.communicate()


@contextlib.contextmanager
def _wrapped_gateway(tmp_path, gateway, set_user_id: bool):
    """``<wrapper> -u svc -- hermes -p default gateway run``: passes a stop on to the gateway it started."""
    script = 'shift 3; "$@" >/dev/null & child=$!; trap "kill $child; wait $child; exit 0" TERM; echo $child; wait'
    with _shell(tmp_path, gateway, script, "wrapper", "-u", "svc", "--", *gateway.argv,
                set_user_id=set_user_id) as (wrapper, line):
        assert {wrapper.pid, int(line)} <= set(gw.find_gateway_pids(all_profiles=True)), "the scan matches both"
        yield wrapper, psutil.Process(int(line))


def _belongs_to_another_account(monkeypatch, *pids: int) -> None:
    real = psutil.Process.uids
    monkeypatch.setattr(psutil.Process, "uids", lambda self: SimpleNamespace(
        real=ME + 1, effective=ME + 1, saved=ME + 1) if self.pid in pids else real(self))


@_linux_lookalike
@pytest.mark.parametrize("set_user_id", [False, True], ids=["ordinary_wrapper", "set_user_id_wrapper"])
def test_wrapped_gateway_of_another_account_stays_up_and_is_named_once(gateway, tmp_path, monkeypatch, capsys, set_user_id):
    """Stopping the wrapper would take the other account's gateway down, so both are left running."""
    with _wrapped_gateway(tmp_path, gateway, set_user_id) as (wrapper, child):
        _belongs_to_another_account(monkeypatch, child.pid)
        update_receipt.begin_update_receipt()
        assert pause.pause_at_commit_point() is None
        assert [entry["pid"] for entry in pause._RUN["unmapped"]] == [gateway.pid], "this account's own is paused"
        out = _restart_phase(monkeypatch)
        assert not {wrapper.pid, child.pid} & out.killed_pids and out.incomplete is False
        assert wrapper.poll() is None and child.is_running()
        text = capsys.readouterr().out
        assert text.count(f"PID {child.pid}: gateway process of another account") == 1, text
        assert f"PID {wrapper.pid}" not in text
        update_pause_record.sync(pause._RUN)


@_linux_lookalike
def test_own_gateway_behind_a_set_user_id_wrapper_restarts_from_its_own_command_line(gateway, tmp_path, monkeypatch, capsys):
    gateway.proc.kill()
    gateway.proc.wait(timeout=10)
    with _wrapped_gateway(tmp_path, gateway, True) as (wrapper, child):
        argv = child.cmdline()
        update_receipt.begin_update_receipt()
        assert pause.pause_at_commit_point() is None
        assert [(entry["pid"], entry["argv"]) for entry in pause._RUN["unmapped"]] == [(child.pid, argv)]
        wrapper.wait(timeout=10)
        _restart_phase(monkeypatch)
        assert f"PID {wrapper.pid}" not in capsys.readouterr().out
        update_pause_record.sync(pause._RUN)


@_linux_lookalike
def test_gateway_that_started_one_of_another_account_is_still_handled(gateway, tmp_path, monkeypatch):
    """The home records its own gateway, which is therefore no wrapper."""
    with _wrapped_gateway(tmp_path, gateway, False) as (wrapper, child):
        _belongs_to_another_account(monkeypatch, child.pid)
        assert fleet._scoped_manual_gateway_pids([wrapper.pid]) == []
        (gateway.home / "gateway.pid").write_text(json.dumps({
            "pid": wrapper.pid, "kind": "hermes-gateway", "start_time": get_process_start_time(wrapper.pid),
            "hermes_home": str(gateway.home)}), encoding="utf-8")
        assert fleet._scoped_manual_gateway_pids([wrapper.pid]) == [wrapper.pid]


@_linux_lookalike
def test_program_with_set_user_id_permissions_is_left_running_and_named(gateway, tmp_path, monkeypatch, capsys):
    """Its ids are all this account's, but it is not restarted from its recorded command line."""
    with _shell(tmp_path, gateway, "echo up; read line", "app/hermes", "gateway", "run", set_user_id=True) as (proc, _line):
        update_receipt.begin_update_receipt()
        assert pause.pause_at_commit_point() is None
        assert [entry["pid"] for entry in pause._RUN["unmapped"]] == [gateway.pid]
        out = _restart_phase(monkeypatch)
        assert proc.pid not in out.killed_pids and proc.poll() is None
        text = capsys.readouterr().out
        assert text.count(f"PID {proc.pid}: gateway process of a program started with set-user-ID") == 1, text
        update_pause_record.sync(pause._RUN)


@_lookalike
def test_gateway_of_the_updating_account_is_paused_and_restarted(gateway, monkeypatch):
    assert pause.pause_at_commit_point() is None
    gateway.proc.wait(timeout=10)
    replayed = []
    monkeypatch.setattr(pause, "_relaunch_bare", lambda entry: replayed.append(entry["argv"]) or os.getpid())
    pause.resume_paused_set(pause._RUN)
    assert replayed == [gateway.argv]
    update_pause_record.sync(pause._RUN)


@_lookalike
def test_command_line_is_kept_only_for_the_process_that_was_checked(gateway, monkeypatch):
    """The ids are read again after the command line, so a change in between is seen."""
    ids = [(ME, ME, ME)]
    _report_ids(monkeypatch, gateway.pid, lambda: ids[0])
    capture = gw._capture_gateway_argv

    def capture_then_change(pid):
        argv = capture(pid)
        if pid == gateway.pid:
            ids[0] = (ME + 1, ME, ME)
        return argv

    monkeypatch.setattr(gw, "_capture_gateway_argv", capture_then_change)
    assert pause._discover_bare(set())[0] == [
        {"pid": gateway.pid, "home": str(gateway.home), "unpausable": True, "other_account": True}]


@_lookalike
def test_service_gateway_of_another_account_is_still_tracked(gateway, monkeypatch, capsys):
    """A service runs as the account its unit names: known to the pause as unpausable, and still
    counted by the probe that asks what survived a failed restart."""
    _report_ids(monkeypatch, gateway.pid, lambda: (ME + 1, ME + 1, ME + 1))
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=False: {gateway.pid})
    entries, _notices = pause._discover_bare(set())
    assert entries == [{"pid": gateway.pid, "home": str(gateway.home), "unpausable": True}]
    assert gateway.pid in fleet._surviving_gateway_pids_after_failed_restart()
    assert "of another account" not in capsys.readouterr().out
