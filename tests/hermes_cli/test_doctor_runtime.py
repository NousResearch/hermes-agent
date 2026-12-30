"""``hermes doctor`` must not give the all-clear while the gateway serving this profile is down, wedged,
disconnected or restarting in a loop, nor fail a CLI-only, stopped or still-connecting setup."""
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from gateway.status import _get_process_start_time
from hermes_cli.config import load_config

ME = os.getpid()
BORN = _get_process_start_time(ME)
TOKEN = "123456:fake-token-for-doctor-tests"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A default home on a host with no service manager and no gateway; tests add what they need."""
    root = tmp_path / ".hermes"
    root.mkdir()
    (tmp_path / "locks").mkdir()
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.gateway.supports_systemd_services", lambda: False)
    monkeypatch.setattr("hermes_cli.gateway._is_service_installed", lambda: False)
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", list)
    use_home(monkeypatch, root)
    return root


def use_home(monkeypatch, home, *, telegram=True):
    from cron import jobs

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(jobs, "CRON_DIR", home / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", home / "cron/jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", home / "cron/output")
    if telegram:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    else:
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)


def run_gateway(monkeypatch, home, *argv):
    """Make this test process ``home``'s live gateway, by the identity checks the real probes use."""
    (home / "gateway.pid").write_text(json.dumps({"pid": ME, "argv": ["hermes", "gateway", "run", *argv]}))
    monkeypatch.setattr("gateway.status.is_gateway_runtime_lock_active",
                        lambda lock_path=None: lock_path in (None, home / "gateway.lock"))
    monkeypatch.setattr("gateway.status._read_process_cmdline", lambda pid: "hermes gateway run")


def record(home, *, age=0, **fields):
    (home / "gateway_state.json").write_text(json.dumps({
        "pid": ME, "gateway_state": "running",
        "updated_at": (datetime.now(UTC) - timedelta(seconds=age)).isoformat(), **fields}))


def run_doctor(monkeypatch, capsys, *, fix=False):
    """The user's view of the registered runtime check: ``(exit status, report)``."""
    from hermes_cli import doctor
    from hermes_cli.main import cmd_doctor

    monkeypatch.setattr(doctor, "DOCTOR_CHECKS",
                        tuple(entry for entry in doctor.DOCTOR_CHECKS if entry[0] == "Gateway Runtime"))
    status = cmd_doctor(SimpleNamespace(fix=fix, ack=None, live=False))
    out = capsys.readouterr().out
    assert ("All checks passed" in out) == (status == 0)
    return status, out


@pytest.mark.parametrize("telegram,state,expected,text", [
    (True, None, 1, "Gateway is not running"),
    (True, {"pid": 0}, 1, "likely an ungraceful shutdown"),
    (True, {"gateway_state": "stopped"}, 1, "Gateway is not running"),
    (True, {"gateway_state": "stopped", "desired_state": "stopped"}, 0, "stopped on purpose"),
    (False, None, 0, "no messaging platform"),
    (False, {"pid": 0}, 0, "no messaging platform"),
    (False, {"gateway_state": "startup_failed", "exit_reason": "port in use"}, 1, "port in use"),
    (False, {"pid": 0, "gateway_state": "degraded", "exit_reason": "loop_liveness_watchdog"}, 1,
     "event loop stopped dispatching"),
], ids=["never-ran", "killed", "stopped", "stopped-on-purpose", "cli-only", "cli-only-killed", "startup-failed",
        "watchdog-exit"])
def test_a_down_gateway_is_a_problem_only_when_it_is_needed_or_failed(
        root, monkeypatch, capsys, telegram, state, expected, text):
    use_home(monkeypatch, root, telegram=telegram)
    if state is not None:
        record(root, **state)
    before = {path: path.read_bytes() for path in root.rglob("gateway*")}
    status, out = run_doctor(monkeypatch, capsys, fix=True)
    assert (status, text in out) == (expected, True), out
    assert {path: path.read_bytes() for path in root.rglob("gateway*")} == before


@pytest.mark.parametrize("fields,expected,text", [
    ({"platforms": {"telegram": {"state": "connected"}, "coder:telegram": {"state": "fatal"}}}, 0,
     "telegram connected"),
    ({"platforms": {"telegram": {"state": "connecting"}}}, 0, "telegram connecting"),
    ({"platforms": {"telegram": {"state": "retrying", "error_message": "timed out"}}}, 1, "timed out"),
    ({"platforms": {"telegram": {"state": "fatal", "error_message": "token rejected"}}}, 1, "token rejected"),
    ({"platforms": {"telegram": {"state": "disconnected"}}}, 1, "telegram is disconnected"),
    ({"platforms": {"coder:telegram": {"state": "connected"}}}, 1, "does not report it"),
    ({"platforms": {"telegram": {"state": "connected", "writer_pid": ME + 1}}}, 1, "does not report it"),
    ({"start_time": BORN, "platforms": {"telegram": {
        "state": "connected", "writer_pid": ME, "writer_start_time": BORN - 1}}}, 1, "does not report it"),
    ({"start_time": BORN, "platforms": {"telegram": {
        "state": "connected", "writer_pid": ME, "writer_start_time": BORN}}}, 0, "telegram connected"),
    ({"start_time": BORN - 1, "platforms": {"telegram": {"state": "connected"}}}, 1, "runtime status is unavailable"),
    ({"gateway_state": "starting", "platforms": {}}, 0, "has not reported yet"),
    ({"gateway_state": "degraded", "exit_reason": "shutdown_watchdog",
      "platforms": {"telegram": {"state": "connected"}}}, 1, "shutdown drain wedged"),
    ({"gateway_state": "stopped", "platforms": {"telegram": {"state": "connected"}}}, 1, "recorded state is stopped"),
    ({"gateway_state": "exited", "platforms": {"telegram": {"state": "connected"}}}, 1, "recorded state is exited"),
    ({"gateway_state": None, "platforms": {"telegram": {"state": "connected"}}}, 1, "recorded state is missing"),
    ({"gateway_state": "draining", "platforms": {"telegram": {"state": "disconnected"}}}, 0, "draining before"),
    ({"gateway_state": "starting", "platforms": {"telegram": {"state": "connected"}}}, 0, "Gateway is starting"),
    ({"age": 600, "platforms": {"telegram": {"state": "connected"}}}, 1, "heartbeat is stale"),
    (None, 1, "runtime status is unavailable"),
], ids=["connected", "connecting", "retrying", "fatal", "disconnected", "unreported", "earlier-process",
        "recycled-pid-entry", "own-entry", "recycled-pid-record", "starting", "watchdog", "stopped", "exited",
        "stateless", "draining", "starting-connected", "wedged", "no-status"])
def test_a_live_gateway_is_healthy_only_when_this_profiles_platforms_are(
        root, monkeypatch, capsys, fields, expected, text):
    run_gateway(monkeypatch, root)
    if fields is not None:
        record(root, **fields)
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, text in out) == (expected, True), out


@pytest.mark.parametrize("served,own_state,default_state,parked,expected,text", [
    (True, "connected", "fatal", False, 0, "telegram connected"),
    (True, "fatal", "connected", False, 1, "telegram is fatal"),
    (False, "connected", "connected", False, 1, "No running gateway serves profile 'coder'"),
    (False, "connected", "connected", True, 0, "stopped on purpose"),
], ids=["served", "served-fatal", "unserved", "parked"])
def test_a_named_profile_is_judged_by_the_host_gateway_that_serves_it(
        root, monkeypatch, capsys, served, own_state, default_state, parked, expected, text):
    from hermes_cli.profiles import parked_marker_path

    home = root / "profiles" / "coder"
    home.mkdir(parents=True)
    run_gateway(monkeypatch, root)
    record(root, served_profiles=["default", "coder"] if served else ["default"],
           platforms={"telegram": {"state": default_state}, "coder:telegram": {"state": own_state}})
    # What the profile's retired standalone gateway left behind says nothing about it today.
    record(home, pid=0, gateway_state="startup_failed", exit_reason="old news", desired_state="stopped")
    if parked:
        parked_marker_path(home).touch()
    use_home(monkeypatch, home)
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, text in out) == (expected, True), out
    assert "old news" not in out
    if expected:
        assert "hermes --profile default gateway restart" in out
        assert "--profile coder gateway" not in out


@pytest.mark.parametrize("count,age,limit,expected", [
    (6, 5, None, 1), (5, 5, None, 0), (6, 900, None, 0), (6, 5, 10, 0), (6, 5, 0, 0),
], ids=["burst", "at-limit", "old-burst", "raised-limit", "breaker-off"])
def test_only_a_recent_burst_of_starts_is_reported(root, monkeypatch, capsys, count, age, limit, expected):
    run_gateway(monkeypatch, root)
    record(root, platforms={"telegram": {"state": "connected"}})
    if limit is not None:
        (root / "config.yaml").write_text(f"gateway:\n  respawn_storm:\n    max_starts: {limit}\n")
    latest = time.time() - age
    (root / "gateway-starts.log").write_text("torn line\n" + "".join(f"{latest - i}\n" for i in range(count)))
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, "possible restart loop" in out) == (expected, bool(expected)), out


@pytest.mark.parametrize("scheduler,expected,text", [
    ("none", 1, "Cron scheduler is not ready"),
    ("sessions-only", 1, "Cron scheduler is not ready"),
    ("unknown", 1, "Cron scheduler state could not be determined"),
    ("in-process", 0, "A scheduler serves"),
    ("external", 0, "'managed-test' scheduler"),
    ("paused-job", 0, "no messaging platform"),
])
def test_active_cron_jobs_need_a_ready_scheduler_whatever_the_gateway_does(
        root, monkeypatch, capsys, scheduler, expected, text):
    from cron import jobs

    use_home(monkeypatch, root, telegram=False)
    job = jobs.create_job(prompt="probe", schedule="every 1h")
    arrange = {
        "paused-job": lambda: jobs.pause_job(job["id"]),
        "sessions-only": lambda: run_gateway(monkeypatch, root, "--sessions-only"),
        "in-process": lambda: jobs.record_ticker_heartbeat(success=True),
        "external": lambda: monkeypatch.setattr("hermes_cli.cron._active_cron_provider_name", lambda: "managed-test"),
        "unknown": lambda: monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda: 1 / 0),
    }
    arrange.get(scheduler, lambda: None)()
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, text in out) == (expected, True), out


@pytest.mark.parametrize("text,expected,shown", [
    ('[{"id": "a", "enabled": true}, {"id": "b", "enabled": false}]', 1, "(1 active job(s))"),
    ('{"jobs": {"a": {"schedule": "every 1h"}, "b": {"state": "paused"}, "junk": 3}}', 1, "(1 active job(s))"),
    ('{"jobs": [{"id": "a", "prompt": "tab\there"}]}', 1, "(1 active job(s))"),
    ('[]', 0, "no messaging platform"),
    ('{"jobs": [{"id": "a"', 1, "Cron jobs cannot be read"),
    ('{"jobs": "lost"}', 1, "Cron jobs cannot be read"),
], ids=["bare-list", "id-keyed", "control-characters", "empty", "torn", "no-list"])
def test_reading_the_cron_store_never_repairs_it(root, monkeypatch, capsys, text, expected, shown):
    use_home(monkeypatch, root, telegram=False)
    load_config()  # lays out the home as every command does, so only the check's own writes can show up
    (root / "cron").mkdir(exist_ok=True)
    (root / "cron/jobs.json").write_text(text)
    before = {path: path.is_file() and path.read_bytes() for path in root.rglob("*")}
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, shown in out) == (expected, True), out
    assert {path: path.is_file() and path.read_bytes() for path in root.rglob("*")} == before


def test_a_sessions_only_gateway_does_not_connect_configured_platforms(root, monkeypatch, capsys):
    run_gateway(monkeypatch, root, "--sessions-only")
    record(root, platforms={"telegram": {"state": "connected"}})  # merged from an earlier full gateway
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, "Gateway runs sessions only" in out) == (1, True), out


@pytest.mark.parametrize("props,restarting,expected,text", [
    ({"ActiveState": "failed", "Result": "exit-code", "ExecMainStatus": "1"}, False, 1, "Result=exit-code"),
    ({"ActiveState": "failed", "Result": "start-limit-hit"}, False, 1, "stopped relaunching"),
    ({"ActiveState": "activating", "SubState": "auto-restart", "Result": "exit-code"}, False, 1, "waiting to relaunch"),
    ({"ActiveState": "activating", "SubState": "auto-restart", "Result": "exit-code"}, True, 0, "as requested"),
], ids=["failed", "start-limited", "crash-relaunch", "planned-restart"])
def test_a_failing_systemd_service_is_reported_but_a_planned_restart_is_not(
        root, monkeypatch, capsys, props, restarting, expected, text):
    monkeypatch.setattr("hermes_cli.gateway._systemd_unit_installed", lambda: True)
    monkeypatch.setattr("hermes_cli.gateway._is_service_installed", lambda: True)
    monkeypatch.setattr("hermes_cli.gateway._read_systemd_unit_properties", lambda system=False: props)
    use_home(monkeypatch, root, telegram=restarting)
    if restarting:
        record(root, pid=0, gateway_state="draining", restart_requested=True)
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, text in out) == (expected, True), out


def test_an_unexpected_error_is_not_an_all_clear(root, monkeypatch, capsys):
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: 1 / 0)
    status, out = run_doctor(monkeypatch, capsys)
    assert (status, "Gateway runtime could not be checked" in out) == (1, True), out
