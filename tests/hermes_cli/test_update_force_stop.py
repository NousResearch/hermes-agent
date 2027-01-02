"""``hermes update --force`` stops the update's gateways at once instead of draining them."""

import json
import signal
import subprocess
import sys
import time

import pytest

from hermes_cli import update_cmd_force_stop as force_stop
from hermes_cli import update_cmd_posix_pause as posix_pause

pytestmark = pytest.mark.platforms("posix")


def _child(ignore_term: bool) -> subprocess.Popen:
    code = ("import signal, time\n"
            + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else "")
            + "print('ready', flush=True)\n"
            + "time.sleep(600)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"  # the SIGTERM disposition is set
    return proc


@pytest.fixture
def no_record(monkeypatch):
    from hermes_cli import update_pause_record
    monkeypatch.setattr(update_pause_record, "mark_stop_sent", lambda token, pid: None)


def test_force_pause_never_asks_for_a_drain_and_stops_within_the_bound(monkeypatch, tmp_path, no_record):
    """A live gateway that ignores SIGTERM (a turn the drain would wait 30 min on) is gone within
    the force bound, and the drain request is never sent."""
    proc = _child(ignore_term=True)
    try:
        monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 1.0)
        monkeypatch.setattr(posix_pause, "_ask_to_drain",
                            lambda entry: pytest.fail("--force must not request a drain"))
        monkeypatch.setattr(posix_pause, "_drain_budget", lambda: 1800.0)
        entry = {"pid": proc.pid, "home": str(tmp_path), "argv": ["x"], "ct": None}
        started = time.monotonic()
        posix_pause._stop_gateways({"force": True}, [entry])
        assert time.monotonic() - started < 10.0
        assert proc.wait(timeout=5) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()


def test_force_stop_names_what_it_interrupted(monkeypatch, tmp_path, capsys, no_record):
    proc = _child(ignore_term=False)
    try:
        monkeypatch.setattr(force_stop, "_live_work", lambda entry: [
            {"kind": "chat", "session": "agent:main:api_server:dm:s1", "current_tool": "terminal"},
            {"kind": "delegation", "delegation_id": "deleg_1", "goal": "child"}])
        force_stop.force_stop_gateways({}, [{"pid": proc.pid, "home": str(tmp_path), "ct": None}])
        assert proc.wait(timeout=5) == -signal.SIGTERM
        out = capsys.readouterr().out
        assert f"gateway PID {proc.pid}: stopped by --force, interrupting 2 unit(s)" in out
        assert "background delegation deleg_1" in out
    finally:
        if proc.poll() is None:
            proc.kill()


def test_force_kills_the_unit_when_its_stop_job_outlives_the_gateway(monkeypatch, tmp_path, no_record):
    """The gateway exits but its unit's stop job hangs on another process: the force deadline
    still kills the unit and waits for the job, instead of reporting failure (and rolling back)."""
    import threading
    released, kills = threading.Event(), []
    monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 0.5)
    monkeypatch.setattr(force_stop, "_live_work", lambda entry: [])
    monkeypatch.setattr(posix_pause, "_stop_at_once", lambda entry: released.wait(10))
    monkeypatch.setattr(force_stop, "_kill", lambda entry: (kills.append(entry["unit"]), released.set()))
    gone = {"pid": 2 ** 22 + 7, "home": str(tmp_path), "ct": None, "kind": "systemd", "scope": "user",
            "unit": "hermes-gateway.service"}
    force_stop.force_stop_gateways({}, [gone])
    assert kills == ["hermes-gateway.service"]


def _sleeper() -> subprocess.Popen:
    """A background tool process the gateway left behind: its own session, as a scope would be."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"],
                            stdin=subprocess.DEVNULL, start_new_session=True)


def test_force_sweeps_the_background_processes_a_killed_gateway_left_behind(monkeypatch, tmp_path, capsys,
                                                                            no_record):
    """A SIGKILLed gateway never runs ``process_registry.kill_all``: the processes its checkpoint
    names are stopped for it, and a recorded PID now held by another process is never signalled."""
    from gateway.status import get_process_start_time
    from tests.waiting import wait_until
    gateway, left, stranger = _child(ignore_term=True), _sleeper(), _sleeper()
    try:
        wait_until(lambda: get_process_start_time(left.pid) and get_process_start_time(stranger.pid))
        (tmp_path / "processes.json").write_text(json.dumps([
            {"session_id": "proc_left", "pid": left.pid, "pid_scope": "host", "systemd_unit": "",
             "host_start_time": get_process_start_time(left.pid), "persist_on_release": True,
             "owner_pid": gateway.pid,
             "command": "sleep 900"},
            {"session_id": "proc_recycled", "pid": stranger.pid, "pid_scope": "host", "systemd_unit": "",
             "host_start_time": get_process_start_time(stranger.pid) + 1, "owner_pid": gateway.pid,
             "command": "sleep 900"}]))
        monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 0.5)
        monkeypatch.setattr(force_stop, "_live_work", lambda entry: [])
        force_stop.force_stop_gateways({}, [{"pid": gateway.pid, "home": str(tmp_path), "ct": None}])
        assert gateway.wait(timeout=5) == -signal.SIGKILL
        wait_until(lambda: left.poll() is not None, timeout=10, what="the left-behind process to be stopped")
        assert stranger.poll() is None, "a recycled PID (start time mismatch) was signalled"
        assert f"gateway PID {gateway.pid}: also stopped 1 background process(es) it left behind" \
            in capsys.readouterr().out
    finally:
        for proc in (gateway, left, stranger):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_an_unsettled_force_stop_aborts_before_the_checkout_moves(monkeypatch, tmp_path, no_record):
    """The unit's stop job outlives the force deadline and its kill: nothing may be started behind
    it, so the commit point refuses (no swap), nothing is resumed now, and the record stays owed."""
    import threading
    from hermes_cli import update_pause_record as pause_record
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    released = threading.Event()
    unit = {"kind": "systemd", "scope": "user", "unit": "hermes-gateway.service", "pid": 2 ** 22 + 9,
            "home": str(tmp_path), "cgroup": None}
    monkeypatch.setattr(posix_pause, "_discover_systemd", lambda: [dict(unit)])
    monkeypatch.setattr(posix_pause, "_discover_launchd", list)
    monkeypatch.setattr(posix_pause, "_left_running", lambda units, jobs: (units, jobs, []))
    monkeypatch.setattr(posix_pause, "_discover_bare", lambda service_pids: ([], []))
    monkeypatch.setattr(posix_pause, "_stop_at_once", lambda entry: released.wait(30))
    monkeypatch.setattr(posix_pause, "resume_paused_set",
                        lambda token: pytest.fail("a start was queued behind a stop still running"))
    monkeypatch.setattr(force_stop, "_kill", lambda entry: None)
    monkeypatch.setattr(force_stop, "_live_work", lambda entry: [])
    monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 0.2)
    monkeypatch.setattr(force_stop, "_STOP_JOB_SETTLE_S", 0.2)
    token = {**posix_pause._empty_token(), "force": True}
    monkeypatch.setattr(posix_pause, "_RUN", token)
    try:
        refused = posix_pause.pause_at_commit_point()
    finally:
        released.set()
    assert refused and "hermes-gateway.service" in refused, f"no refusal naming the unit: {refused!r}"
    assert not token["resume_needed"], "this process would start the unit behind its stop job at exit"
    owed = pause_record.read()
    assert owed and owed["token"]["resume_needed"], "the stopped unit is no longer owed a restart"
    assert [u["unit"] for u in owed["token"]["posix_units"]] == ["hermes-gateway.service"]


def test_the_sweep_never_touches_a_process_another_interpreter_recorded(monkeypatch, tmp_path, no_record):
    """``processes.json`` is shared by every interpreter on the home (an ACP editor's background
    commands too): the sweep stops only what the killed gateway recorded, never another's job."""
    import os
    from gateway.status import get_process_start_time
    from tests.waiting import wait_until
    gateway, foreign = _child(ignore_term=True), _sleeper()
    try:
        wait_until(lambda: get_process_start_time(foreign.pid))
        (tmp_path / "processes.json").write_text(json.dumps([
            {"session_id": "proc_acp", "pid": foreign.pid, "pid_scope": "host", "systemd_unit": "",
             "host_start_time": get_process_start_time(foreign.pid), "owner_pid": os.getpid(),
             "command": "npm run dev"}]))
        monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 0.5)
        monkeypatch.setattr(force_stop, "_live_work", lambda entry: [])
        force_stop.force_stop_gateways({}, [{"pid": gateway.pid, "home": str(tmp_path), "ct": None}])
        assert gateway.wait(timeout=5) == -signal.SIGKILL
        assert foreign.poll() is None, "the sweep killed a background process the gateway did not own"
    finally:
        for proc in (gateway, foreign):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_a_worker_scope_that_will_not_stop_aborts_the_update(monkeypatch, tmp_path, no_record):
    """The killed gateway's worker scope holds a child ignoring SIGTERM and its stop fails even
    after the scope is SIGKILLed: that is an unsettled stop naming the scope, never a clean sweep."""
    from gateway import systemd_scope
    gateway, killed = _child(ignore_term=True), []
    try:
        (tmp_path / "processes.json").write_text(json.dumps([
            {"session_id": "proc_w", "pid": None, "pid_scope": "host", "host_start_time": None,
             "systemd_unit": "hermes-worker-proc_w.scope", "owner_pid": gateway.pid, "command": "x"}]))
        monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda unit: False)
        monkeypatch.setattr(force_stop, "_kill_scope", killed.append, raising=False)
        monkeypatch.setattr(force_stop, "FORCE_KILL_AFTER_S", 0.5)
        monkeypatch.setattr(force_stop, "_live_work", lambda entry: [])
        with pytest.raises(posix_pause.StopUnsettled, match="hermes-worker-proc_w.scope"):
            force_stop.force_stop_gateways({}, [{"pid": gateway.pid, "home": str(tmp_path), "ct": None}])
        assert killed == ["hermes-worker-proc_w.scope"], "the scope was not SIGKILLed before giving up"
    finally:
        if gateway.poll() is None:
            gateway.kill()
            gateway.wait(timeout=5)


def test_recovery_never_starts_a_unit_whose_force_stop_is_still_running(monkeypatch, tmp_path):
    """An aborted ``--force`` left the unit's stop job running after its gateway PID exited: the
    next launch's recovery holds the unit (still owed) instead of queueing a start behind it."""
    from hermes_cli import update_cmd_fleet_unit_budget as budget
    from hermes_cli import update_pause_record as pause_record
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    unit = {"kind": "systemd", "scope": "user", "unit": "hermes-gateway.service", "pid": 2 ** 22 + 11,
            "home": str(tmp_path), "ct": None}
    token = pause_record.record_pause({**posix_pause._empty_token(), "resume_needed": True,
                                       "posix_units": [unit], "identities": {}}, None, [])
    posix_pause._abort_unsettled(token, "systemd's stop job for hermes-gateway.service is still stopping")
    body = pause_record.read()
    pause_record._atomic_write(pause_record.record_path(), {**body, "owner": pause_record.UNOWNED})  # updater exited
    monkeypatch.setattr(budget, "unit_job_state",
                        lambda scope, name: {"ActiveState": "deactivating", "SubState": "stop-sigterm", "Job": "42"})
    monkeypatch.setattr(posix_pause, "_start_unit", lambda entry: pytest.fail("started behind its stop job"))
    pause_record.recover(["status"])
    [claim] = pause_record._claims(pause_record.record_path())
    owed = pause_record.read(claim)["token"]
    assert [u["unit"] for u in owed["posix_units"]] == ["hermes-gateway.service"], "the unit's restart was dropped"


@pytest.mark.parametrize(("token", "events"), [
    ({"force": True}, ["forced stop", "started again", "fleet restart"]),
    ({}, ["fleet restart"]),
    ({"force": True, "posix_pause_verdict": None}, ["fleet restart"]),  # the commit point already stopped them
])
def test_force_stops_gateways_before_a_restart_that_moved_no_checkout(monkeypatch, tmp_path, token, events):
    """An update that finds nothing to pull runs no commit point, so the owed fleet restart waited for
    every gateway's work under ``--force`` too (#177810). Without the flag that wait stays."""
    from hermes_cli import source_stamp, update_cmd, update_finish

    seen = []

    def pause(paused):
        assert paused["force"] is True
        paused["resume_needed"] = True
        seen.append("forced stop")

    def resume(paused):
        if paused.pop("resume_needed", False):
            seen.append("started again")

    monkeypatch.setattr(posix_pause, "_pause", pause)
    monkeypatch.setattr(update_cmd, "_resume_windows_gateways_after_update", resume)
    monkeypatch.setattr(update_cmd, "_run_post_update_maintenance", lambda **kwargs: True)
    monkeypatch.setattr(source_stamp, "write_source_stamp", lambda root: None)
    monkeypatch.setattr(update_cmd, "_restart_gateway_fleet_after_update", lambda *args: seen.append("fleet restart"))
    monkeypatch.setattr(update_cmd, "_resume_windows_gateways_and_merge_outcome", lambda *args: None)
    monkeypatch.setattr(update_cmd, "_verify_fleet_after_update", lambda *args, **kwargs: None)
    update_finish.finish_update(
        root=tmp_path, assume_yes=True, gateway_mode=False, pre_update_snapshot_id=None,
        had_desktop_app_before_update=False, pre_update_version=None, plan=None,
        windows_resume={"platform": "posix", **token})
    assert seen == events


def test_force_leaves_a_gateway_already_on_the_checkout_alone(monkeypatch, tmp_path, capsys):
    """Desktop's backend or one stale gateway makes a restart owed for the whole fleet; ``--force`` then cut off
    the chats of gateways that already ran the checkout. Only the stale one is stopped; the current one is
    neither stopped nor drained, and nothing is owed for it."""
    from hermes_cli import update_cmd_fleet, update_cmd_fleet_verify, update_receipt
    from hermes_cli import gateway as gateway_cli
    from hermes_cli.update_inventory import RuntimeRecord

    current, stale = 990001, 990002
    stopped, drained = [], []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(posix_pause, "_RESTARTED", {"units": set(), "labels": set(), "pids": set()})
    fleet = [{"profile": "default", "pid": current, "state": "current"}, {"profile": "work", "pid": stale, "state": "stale"}]
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kwargs: fleet)
    entries = [{"pid": pid, "home": str(tmp_path), "argv": ["hermes", "gateway", "run"]} for pid in (current, stale)]
    monkeypatch.setattr(posix_pause, "_pause_targets", lambda force: ([], entries, []))
    monkeypatch.setattr(posix_pause, "_stop_gateways", lambda token, attempt: stopped.extend(e["pid"] for e in attempt))
    monkeypatch.setattr(posix_pause, "_relaunch_bare", lambda entry: entry["pid"] + 10)
    force_stop.force_restart_unpaused({**posix_pause._empty_token(), "force": True})
    assert stopped == [stale]

    unit = "UNIT LOAD ACTIVE SUB\nhermes-gateway.service loaded active running x\n"
    monkeypatch.setattr(update_cmd_fleet, "_systemd_gateway_unit_listings",
                        lambda *args: [("user", ["systemctl", "--user"], subprocess.CompletedProcess([], 0, unit, ""))])
    monkeypatch.setattr(update_cmd_fleet, "_unit_main_pid", lambda scope_cmd, name: current)
    monkeypatch.setattr(update_cmd_fleet, "_restart_one_systemd_gateway_unit", lambda name, **kwargs: drained.append(name))
    update_cmd_fleet._restart_systemd_gateway_units([], [], set(), 1800.0, set(), set())
    monkeypatch.setattr(gateway_cli, "_get_service_pids", lambda **kwargs: set())
    monkeypatch.setattr(gateway_cli, "find_gateway_pids",
                        lambda exclude_pids=(), **kwargs: [pid for pid in (current, stale + 10) if pid not in exclude_pids])
    monkeypatch.setattr(gateway_cli, "find_profile_gateway_processes", lambda **kwargs: [])
    monkeypatch.setattr(update_cmd_fleet, "_scoped_manual_gateway_pids", lambda pids, **kwargs: drained.extend(pids) or [])
    update_cmd_fleet._restart_manual_gateways(
        update_cmd_fleet._GatewayRestartOutcome(False, [], [], [], [], [], [], set()), 1800.0)
    assert drained == []

    for state, outcome in (("current", "current"), ("stale", "unaccounted")):
        rows = [{"outcome": "unaccounted"}]
        update_cmd_fleet_verify._settle_left_on_current_code(
            [{"pid": current, "state": state}], [RuntimeRecord("gateway", "default", current, "manual", "manual")], rows)
        assert rows == [{"outcome": outcome}]
