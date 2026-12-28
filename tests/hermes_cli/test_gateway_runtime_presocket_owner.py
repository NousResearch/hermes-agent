"""A gateway older than the control socket (releases up to v2026.8.19) is replaced, not waited for.

It holds the runtime lock like a gateway that is still booting, but its socket never comes: ensure read
it as ``starting`` and gave up at the deadline, on every launch of a Desktop installed over it.
"""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import plistlib
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli import gateway_runtime_service as service
from hermes_cli.gateway_runtime_service_identity import SYSTEMD_IDENTITY_PROPERTIES
from tests.waiting import wait_until

pytestmark = pytest.mark.spawns_gateway_lookalike  # a stub that only holds the lock; reaped by its fixture

# The lifecycle of v2026.6.19: the lock, no socket, and exit 0 only for a planned stop. The first SIGTERM
# takes the marker, so a second one reads as unplanned. Its reading of its own start time has moved since
# it wrote its records (macOS, after a wall clock step).
_OLD_GATEWAY = """
import fcntl, json, os, pathlib, signal, sys, time
home = pathlib.Path(os.environ["HERMES_HOME"])
lock = open(home / "gateway.lock", "a+")
fcntl.flock(lock, fcntl.LOCK_EX)

def stop(signum, frame):
    path = home / ".gateway-planned-stop.json"
    if not path.exists():
        os._exit(1)
    marker = json.loads(path.read_text())
    path.unlink()
    own_start = json.loads((home / "gateway.pid").read_text())["start_time"] + 300
    planned = marker["target_pid"] == os.getpid() and marker["target_start_time"] in (None, own_start)
    time.sleep(0.3)
    os._exit(0 if planned else 1)

signal.signal(signal.SIGTERM, stop)
(home / "argv.tmp").write_text(json.dumps(sys.argv))
(home / "argv.tmp").rename(home / "argv")
time.sleep(60)
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    import pwd
    home = (tmp_path / ".hermes").resolve()
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # No account default home, so its launchd label is not the one a developer's own gateway has.
    account = SimpleNamespace(pw_dir=str(tmp_path / "account"), pw_name="owner")
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    monkeypatch.setattr(runtime, "_update_fenced", lambda homes: False)
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    return home


@pytest.fixture
def started(monkeypatch):
    """What ensure starts, a home with its mode or a service. The start itself is not made."""
    from hermes_cli import gateway_runtime_start as start
    starts = []

    def start_service(found, deadline):
        starts.append(found)
        raise service.RuntimeStartError("service_start_failed")  # or ensure waits for the gateway it brings

    monkeypatch.setattr(start, "stdio_log_size", lambda h: 0)
    monkeypatch.setattr(start, "spawn_unmanaged_gateway", lambda h, deadline, **mode: (
        starts.append((h, mode)) or SimpleNamespace(poll=lambda: 1, pid=1)))
    monkeypatch.setattr(service, "start_existing_gateway_service", start_service)
    return starts


@pytest.fixture
def run_old_gateway(tmp_path):
    """Start the stub on a home from ``old-checkout``, leading its own process group as a launchd job does."""
    package = tmp_path / "old-checkout" / "hermes_cli"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "main.py").write_text(_OLD_GATEWAY, encoding="utf-8")
    running = []

    def run(home: Path, *selector: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", *selector, "gateway", "run", "--replace"],
                                cwd=package.parent, env={"PATH": os.defpath, "HERMES_HOME": str(home)},
                                start_new_session=True)
        running.append(proc)
        wait_until(lambda: (home / "argv").exists(), what="the old gateway's lock")
        return proc

    yield run
    for proc in running:
        proc.kill()
        proc.wait()


@pytest.fixture
def old_gateway(home, run_old_gateway):
    return run_old_gateway(home)


def _publish(home: Path, owner: subprocess.Popen, later: tuple[str, ...] = (), **status) -> None:
    """The records v2026.6.19 leaves beside its lock once it runs, with the *later* releases' fields."""
    from gateway.status import get_process_start_time
    record = {"pid": owner.pid, "kind": "hermes-gateway", "start_time": get_process_start_time(owner.pid),
              "argv": json.loads((home / "argv").read_text(encoding="utf-8")),
              **{key: value for key, value in {"hermes_home": str(home), "pidns": None}.items() if key in later}}
    (home / "gateway.pid").write_text(json.dumps(record), encoding="utf-8")
    (home / "gateway_state.json").write_text(
        json.dumps({**record, "gateway_state": "running", "platforms": {}, **status}), encoding="utf-8")


def _installed(monkeypatch, found) -> None:
    """The home's installed service as discovery reports it: *found*, or the refusal it raises."""
    def discover(home, deadline):
        if isinstance(found, Exception):
            raise found
        return found
    monkeypatch.setattr(service, "discover_existing_gateway_service", discover)


def _table(db: Path, name: str, columns: str, *rows: tuple) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"CREATE TABLE {name} ({columns})")
        conn.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(rows[0]))})", rows)


def _cron_ledger(home: Path, *runs: tuple) -> None:
    """Each run is its status and pid, and for one that is over the two times too."""
    _table(home / "cron/executions.db", "executions", "status, pid, claimed_at, finished_at",
           *((*run, None, None)[:4] for run in runs))


def _sessions(home: Path, *sessions: tuple[str, float, float | None, str | None]) -> None:
    _table(home / "state.db", "sessions", "id, started_at, ended_at, title", *sessions)


# What a newer gateway that ran on this home leaves in the status record an older one then merges into.
_NEWER_RAN_HERE = {"session_store": {"status": "ok"}, "code_version": "1.0.3"}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("profile, records", [
    pytest.param(None, {}, id="root"),
    pytest.param("coder", {}, id="agent-it-serves"),
    # Its LaunchAgent started it again at the next login.
    pytest.param(None, _NEWER_RAN_HERE, id="after-a-newer-gateway"),
    pytest.param(None, {**_NEWER_RAN_HERE, "later": ("hermes_home",)}, id="v2026.8.18-after-a-newer-gateway"),
    pytest.param(None, {**_NEWER_RAN_HERE, "code_version": "0.20.5", "later": ("hermes_home",)},
                 id="v2026.8.19-after-a-newer-gateway"),
])
def test_ensure_stops_it_as_planned_and_starts_this_version(profile, records, home, old_gateway, started, monkeypatch):
    client = home / "profiles" / profile if profile else home
    client.mkdir(mode=0o700, parents=True, exist_ok=True)
    _publish(home, old_gateway, **records)
    _installed(monkeypatch, None)

    runtime.ensure_gateway_runtime(client, timeout=8)

    assert [target for target, _mode in started] == [home]
    assert old_gateway.wait(5) == 0


@pytest.mark.platforms("posix")
def test_a_sessions_only_client_does_not_turn_off_the_bots_and_cron_it_ran(home, old_gateway, started, monkeypatch):
    """``hermes dashboard`` asks for a sessions-only gateway when none runs. One this old is always a full one."""
    _publish(home, old_gateway)
    _installed(monkeypatch, None)
    runtime.ensure_gateway_runtime(home, timeout=8, idle_exit=True, sessions_only=True)
    assert started == [(home, {"idle_exit": True})]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("updated, older", [
    pytest.param(True, True, id="its-checkout-was-updated"),  # in place, without restarting it
    pytest.param(False, False, id="a-later-install-wrote-it"),
])
def test_a_service_that_starts_a_newer_release_takes_over(updated, older, home, old_gateway, started, tmp_path,
                                                          monkeypatch):
    if updated:
        (tmp_path / "old-checkout/gateway").mkdir()
        (tmp_path / "old-checkout/gateway/control_socket.py").touch()
    _publish(home, old_gateway)
    installed = service.ExistingService("systemd", ("true",), older=older)
    _installed(monkeypatch, installed)
    runtime.ensure_gateway_runtime(home, timeout=8)
    assert started == [installed]
    assert old_gateway.wait(5) == 0


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("profile, installed, reason", [
    pytest.param(None, service.RuntimeStartError("service_masked"), "service_masked", id="service-refuses"),
    pytest.param(None, service.RuntimeStartError("service_identity_unverified"), "gateway uninstall",
                 id="service-is-too-old-to-verify"),
    pytest.param("coder", None, "gateway migrate --multiplex", id="an-agents-own-gateway"),
])
def test_it_keeps_serving_when_nothing_would_take_over(profile, installed, reason, home, run_old_gateway, started,
                                                       monkeypatch):
    """The reason names what to do. A stop would only end its bots, again on every retry of a client."""
    client = home / "profiles" / profile if profile else home
    client.mkdir(mode=0o700, parents=True, exist_ok=True)
    owner = run_old_gateway(client, *(("-p", profile) if profile else ()))
    _publish(client, owner)
    _installed(monkeypatch, installed)

    result = runtime.ensure_gateway_runtime(client, timeout=8)

    assert reason in f"{result.reason_code} {result.detail}"
    assert (owner.poll(), started) == (None, [])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("status", [
    pytest.param({"gateway_state": "starting"}, id="still-booting"),
    pytest.param({"pid": 1}, id="status-left-by-another-gateway"),
    # The first status update of a boot merges into the record a gateway left on an unclean exit.
    pytest.param({"later": ("hermes_home", "pidns")}, id="this-version-booting"),
    pytest.param({"later": ("hermes_home",), "code_version": "0.20.6"}, id="first-release-with-a-socket-booting"),
    pytest.param({"later": ("hermes_home",), "code_version": "0.23.1"}, id="v0.23.1-booting"),
    pytest.param({"later": ("hermes_home",), "session_store": {"status": "unknown"}}, id="release-unknown"),
])
def test_a_gateway_that_may_still_open_its_socket_is_waited_for(status, home, old_gateway):
    _publish(home, old_gateway, **status)
    found = runtime.discover_gateway_endpoint(home)
    assert (found.state, found.reason_code) == ("starting", None)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("command, environment, refusal", [
    pytest.param("gateway run --replace", "", "owner_service_older", id="up-to-v2026.6.5"),
    pytest.param("gateway run", "", "owner_service_older", id="up-to-v2026.8.27"),
    pytest.param("gateway run", " HERMES_SUPERVISED_CHILD=1", None, id="since-v2026.8.31"),
])
def test_a_stopped_unit_shows_which_release_it_would_start(command, environment, refusal, home, old_gateway,
                                                          tmp_path, monkeypatch):
    """The old gateway was started by hand beside it. ``ensure`` starts the unit once that one is gone."""
    _publish(home, old_gateway)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    suffix = service.service_suffix(home)
    definition = tmp_path / ".config/systemd/user" / f"hermes-gateway{'-' + suffix if suffix else ''}.service"
    definition.parent.mkdir(parents=True)
    definition.touch()
    unit = {"LoadState": "loaded", "ActiveState": "inactive", "SubState": "dead", "UnitFileState": "enabled",
            **dict.fromkeys(SYSTEMD_IDENTITY_PROPERTIES, ""), "DynamicUser": "no",
            "Environment": f"HERMES_HOME={home}{environment}",
            "ExecStart": f"{{ path={sys.executable} ; argv[]={sys.executable} -m hermes_cli.main {command} ; "
                         "ignore_errors=no ; }"}

    def systemctl(argv, deadline, **kwargs):
        shown = unit if "--user" in argv else {"LoadState": "not-found"}
        text = "" if "show-environment" in argv else "\n".join(f"{key}={value}" for key, value in shown.items())
        return subprocess.CompletedProcess(argv, 0, text, "")

    monkeypatch.setattr(service, "_run", systemctl)
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 8) == refusal
    assert (old_gateway.poll() is None) == bool(refusal)


# A cron job of ten minutes, and the moment in it when a chat turn started or ended and the count was written.
_JOB, _COUNTED = ("2026-08-19T12:00:00+02:00", "2026-08-19T12:10:00+02:00"), "2026-08-19T10:05:00+00:00"

# What a gateway of an old release leaves on disk while it works.
_WORK = {
    "a-chat-turn": lambda home, pid: {"active_agents": 1, "updated_at": _COUNTED},
    "a-chat-turn-longer-than-a-cron-job": lambda home, pid: (
        _cron_ledger(home, ("completed", pid, *_JOB)) or {"active_agents": 2, "updated_at": _COUNTED}),
    "a-cron-job": lambda home, pid: _cron_ledger(home, ("completed", pid), ("running", pid)),
    "a-cron-job-of-an-agent-it-serves": lambda home, pid: _cron_ledger(home / "profiles/coder", ("claimed", pid)),
    "a-cron-job-before-the-ledger": lambda home, pid: _sessions(home, ("cron_1_20260619", time.time() + 1, None, None)),
}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("has_socket", [False, True])
@pytest.mark.parametrize("work", _WORK)
def test_an_older_gateway_is_not_stopped_while_it_works(work, has_socket, home, old_gateway, monkeypatch):
    """Nobody can be asked here, and ``hermes gateway stop`` asks before it ends a running task. Releases
    before v0.23.0 do not say what they run: they record a count of chat turns, as old as the start of the turn."""
    from gateway.status import get_process_start_time
    _publish(home, old_gateway, **(_WORK[work](home, old_gateway.pid) or {}))
    if has_socket:
        answer = {"kind": "hermes-gateway", "pid": old_gateway.pid, "hermes_home": str(home),
                  "start_time": get_process_start_time(old_gateway.pid)}
        monkeypatch.setattr(replace, "_identify", lambda h, timeout: (h, answer))

    refusal = replace.replace_incompatible_owner(home, deadline=time.monotonic() + 8)

    assert old_gateway.poll() is None
    assert "still working" in replace.REFUSAL_DETAIL[refusal or "owner_unreachable"]


@pytest.mark.platforms("posix")
def test_cron_jobs_that_ended_do_not_keep_it_running(home, old_gateway, monkeypatch):
    _publish(home, old_gateway, active_agents=1, updated_at=_COUNTED)  # the job was running then
    _installed(monkeypatch, None)
    _cron_ledger(home, ("completed", old_gateway.pid, *_JOB), ("running", os.getpid()))  # and one of `hermes cron run`
    soon = time.time() + 1
    _sessions(home, ("cron_1_done", soon, soon + 1, "report"), ("cron_2_continued_in_a_chat", soon, None, "report"),
              ("cron_3_cut_by_a_crash_before_it_started", 1.0, None, None), ("20260619_a_chat", soon, None, None))

    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 8) is None
    assert old_gateway.wait(5) == 0


@pytest.mark.platforms("posix")
def test_a_gateway_that_says_it_is_idle_is_believed(home, old_gateway, monkeypatch):
    """Releases since v0.23.0 answer for themselves: a ledger row left open does not keep one running."""
    _publish(home, old_gateway)
    _installed(monkeypatch, None)
    _cron_ledger(home, ("running", old_gateway.pid))
    monkeypatch.setattr("gateway.control_socket.query_gateway_control",
                        lambda *a, **k: {"active_agents": 0, "active_work": []})

    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 8) is None


# The LaunchAgent installers before v2026.8.31 wrote: bare, or (from v2026.8.16) behind the stderr-timestamp wrapper.
_BARE = [sys.executable, "-m", "hermes_cli.main", "gateway", "run", "--replace"]
_WRAPPED = [sys.executable, "-m", "hermes_cli.stderr_timestamp", "--error-log", "/tmp/gateway.error.log", "--",
            *_BARE, "--external-supervisor"]


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("gateway, command, plist", [
    pytest.param("run-by-the-job", _BARE, "deleted", id="run-by-the-job"),
    pytest.param("started-by-hand", _WRAPPED, "installed", id="started-by-hand"),
    pytest.param("failing-to-boot", _BARE, "installed", id="failing-to-boot"),
])
def test_its_launchd_job_is_unloaded_before_it_exits(gateway, command, plist, home, old_gateway, started, tmp_path,
                                                     monkeypatch):
    """launchd would start it again a tenth of a second later, and its ``--replace`` would kill the gateway
    started here. ``bootout`` signals the job's own process only, and returns at once."""
    label = f"ai.hermes.gateway-{service.service_suffix(home)}"
    job = f"gui/{os.getuid()}/{label}"
    definition = tmp_path / f"account/Library/LaunchAgents/{label}.plist"
    definition.parent.mkdir(parents=True)
    if plist == "installed":
        definition.write_bytes(plistlib.dumps({
            "Label": label, "ProgramArguments": command, "KeepAlive": True,
            "EnvironmentVariables": {"HERMES_HOME": str(home)}}))
    on_disk = [path.read_bytes() for path in definition.parent.iterdir()]
    arguments = "".join(f"\t\t{arg}\n" for arg in command)
    pid = f"\tpid = {old_gateway.pid}\n" if gateway == "run-by-the-job" else ""
    loaded = {job: f"{job} = {{\n\tprogram = {command[0]}\n\targuments = {{\n{arguments}\t}}\n"
                   f"\tenvironment = {{\n\t\tHERMES_HOME => {home}\n\t}}\n{pid}}}\n"}
    alive_at_bootout = []
    run = subprocess.run

    def launchctl(argv, **kwargs):
        if argv[0] != "launchctl":
            return run(argv, **kwargs)
        shown = loaded.get(argv[2])
        if argv[1] == "bootout" and loaded.pop(argv[2], None):
            alive_at_bootout.append(old_gateway.poll() is None)
            if gateway == "run-by-the-job":
                old_gateway.terminate()
        return subprocess.CompletedProcess(argv, 113 if shown is None else 0, shown or "", "")

    if gateway == "failing-to-boot":
        old_gateway.kill()
        old_gateway.wait()
    else:
        _publish(home, old_gateway)
    monkeypatch.setattr(subprocess, "run", launchctl)

    runtime.ensure_gateway_runtime(home, timeout=8)

    assert started == [(home, {"idle_exit": False})]
    assert alive_at_bootout == [gateway != "failing-to-boot"]
    assert old_gateway.wait(5) == (-9 if gateway == "failing-to-boot" else 0)
    assert [path.read_bytes() for path in definition.parent.iterdir()] == on_disk
