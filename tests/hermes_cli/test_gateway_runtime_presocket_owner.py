"""A gateway older than the control socket (releases up to v2026.8.19) is named to the user, not waited for.

It holds the runtime lock like a gateway that is still booting, but its socket never comes: ensure read
it as ``starting`` and gave up at the deadline, on every launch of a Desktop installed over it. It is not
ended either: an asynchronous API run or a background task it is in shows nowhere. An older gateway that has
the socket is replaced when it is idle.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import plistlib
import socket
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli import gateway_runtime_service as service
from tests.waiting import wait_until

pytestmark = pytest.mark.spawns_gateway_lookalike  # a stub that only holds the lock; reaped by its fixture

# The lifecycle of v2026.6.19: the lock, no socket, and exit 0 only for a planned stop. The first SIGTERM
# takes the marker, so a second one reads as unplanned.
_OLD_GATEWAY = """
import fcntl, json, os, pathlib, signal, socket, sys, threading, time
home = pathlib.Path(os.environ["HERMES_HOME"])
lock = open(home / "gateway.lock", "a+")
fcntl.flock(lock, fcntl.LOCK_EX)

def stop(signum, frame):
    path = home / ".gateway-planned-stop.json"
    if not path.exists():
        os._exit(1)
    marker = json.loads(path.read_text())
    path.unlink()
    own_start = json.loads((home / "gateway.pid").read_text())["start_time"]
    planned = marker["target_pid"] == os.getpid() and marker["target_start_time"] == own_start
    time.sleep(0.3)
    os._exit(0 if planned else 1)

signal.signal(signal.SIGTERM, stop)
api = socket.create_server(("127.0.0.1", 0))
(home / "port").write_text(str(api.getsockname()[1]))
clients = []

def accept():
    clients.append(api.accept())
    (home / "accepted").touch()

threading.Thread(target=accept, daemon=True).start()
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


def _publish(home: Path, owner: subprocess.Popen, *, pidns: bool = False, **status) -> None:
    """The records v2026.6.19 leaves beside its lock once it runs (*pidns*: a current release's lock record)."""
    from gateway.status import get_process_start_time
    record = {"pid": owner.pid, "kind": "hermes-gateway", "start_time": get_process_start_time(owner.pid),
              "argv": json.loads((home / "argv").read_text(encoding="utf-8-sig")), **({"pidns": None} if pidns else {})}
    (home / "gateway.pid").write_text(json.dumps(record), encoding="utf-8")
    (home / "gateway_state.json").write_text(
        json.dumps({**record, "gateway_state": "running", "platforms": {}, **status}), encoding="utf-8")


def _installed(monkeypatch, found=None) -> None:
    """The home's installed service as discovery reports it: *found*, or the refusal it raises."""
    def discover(home, deadline):
        if isinstance(found, Exception):
            raise found
        return found
    monkeypatch.setattr(service, "discover_existing_gateway_service", discover)


def _answers_on_a_socket(home: Path, owner: subprocess.Popen, monkeypatch) -> None:
    """Make *owner* one from v2026.8.27 or later: it says who it is, so a planned stop may end it."""
    from gateway.status import get_process_start_time
    answer = {"kind": "hermes-gateway", "pid": owner.pid, "hermes_home": str(home),
              "start_time": get_process_start_time(owner.pid)}
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, answer))


@pytest.mark.platforms("posix")
def test_an_idle_one_with_a_socket_is_replaced_by_a_full_gateway(home, old_gateway, started, monkeypatch):
    """Even when `hermes dashboard` asks for a sessions-only one: the bots and cron it ran must not end with it."""
    _publish(home, old_gateway)
    _answers_on_a_socket(home, old_gateway, monkeypatch)
    _installed(monkeypatch)

    runtime.ensure_gateway_runtime(home, timeout=8, idle_exit=True, sessions_only=True)

    assert started == [(home, {"idle_exit": True})]
    assert old_gateway.wait(5) == 0


def _row(db: Path, table: str, **row) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.execute(f"CREATE TABLE {table} ({', '.join(row)})")
    conn.execute(f"INSERT INTO {table} VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    conn.commit()
    conn.close()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", ["chat-turn", "cron-run", "api-client"])
def test_one_with_a_socket_is_not_stopped_while_it_works(case, home, old_gateway, started, monkeypatch, request):
    """Releases before v0.23.0 cannot be asked what they run."""
    _publish(home, old_gateway, active_agents=int(case == "chat-turn"))
    _answers_on_a_socket(home, old_gateway, monkeypatch)
    if case == "cron-run":
        _row(home / "profiles/coder/cron/executions.db", "executions", status="running", pid=old_gateway.pid)
    if case == "api-client":
        port = int((home / "port").read_text(encoding="utf-8-sig"))
        request.addfinalizer(socket.create_connection(("127.0.0.1", port)).close)
        # Until it is accepted, the connection is the kernel's and not one of the gateway's.
        wait_until(lambda: (home / "accepted").exists(), what="the old gateway to accept its client")

    result = runtime.ensure_gateway_runtime(home, timeout=8)

    assert "still working" in (result.detail or "")
    assert (old_gateway.poll(), started) == (None, [])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case, verdict", [
    ("looks-idle", "hermes gateway stop"),  # also what an API run looks like once its client has disconnected
    ("serves-the-agent", "hermes gateway stop"), ("service-refuses", "hermes gateway stop"),
    ("older-service", "hermes gateway uninstall"), ("own-agent-gateway", "hermes gateway migrate --multiplex"),
    ("booting", "deadline"), ("current-release-booting", "deadline"),
])
def test_one_without_a_socket_keeps_running_and_the_detail_names_the_way_out(case, verdict, home, run_old_gateway,
                                                                             started, monkeypatch):
    client = home / "profiles/coder" if case in {"own-agent-gateway", "serves-the-agent"} else home
    client.mkdir(mode=0o700, parents=True, exist_ok=True)
    own = case == "own-agent-gateway"
    owner = run_old_gateway(client if own else home, *(("-p", "coder") if own else ()))
    _publish(client if own else home, owner, pidns=case == "current-release-booting",
             gateway_state="starting" if case == "booting" else "running")
    _installed(monkeypatch, {"service-refuses": service.RuntimeStartError("service_masked"),
                             "older-service": service.ExistingService("systemd", ("true",), older=True)}.get(case))

    result = runtime.ensure_gateway_runtime(client, timeout=2)

    assert verdict in f"{result.reason_code} {result.detail}"
    if verdict != "deadline":
        assert "older Hermes gateway" in (result.detail or "")
    assert (owner.poll(), started) == (None, [])


# The LaunchAgent installers before v2026.8.31 wrote: bare, or (from v2026.8.16) behind the stderr-timestamp wrapper.
_BARE = [sys.executable, "-m", "hermes_cli.main", "gateway", "run", "--replace"]
_WRAPPED = [sys.executable, "-m", "hermes_cli.stderr_timestamp", "--error-log", "/tmp/gateway.error.log", "--",
            *_BARE, "--external-supervisor"]


def _load_job(home: Path, monkeypatch, command: list[str], old: subprocess.Popen, *,
              runs_it: bool, refuses: bool = False) -> list[bool]:
    """A stand-in launchctl with *home*'s older job loaded, which *runs_it* (*old*) or fails to boot. It keeps
    the job when it *refuses* to boot it out. Returns, per bootout, whether *old* was still alive."""
    job = f"gui/{os.getuid()}/ai.hermes.gateway-{service.service_suffix(home)}"  # windows-footgun: ok
    arguments = "".join(f"\t\t{arg}\n" for arg in command)
    pid = f"\tpid = {old.pid}\n" if runs_it else ""
    loaded = {job: f"{job} = {{\n\tprogram = {command[0]}\n\targuments = {{\n{arguments}\t}}\n"
                   f"\tenvironment = {{\n\t\tHERMES_HOME => {home}\n\t}}\n{pid}}}\n"}
    alive_at_bootout, run = [], subprocess.run

    def launchctl(argv, **kwargs):
        if argv[0] != "launchctl":
            return run(argv, **kwargs)
        shown = loaded.get(argv[2])
        if argv[1] == "bootout" and shown:
            alive_at_bootout.append(old.poll() is None)
            if refuses:
                return subprocess.CompletedProcess(argv, 5, "", "Boot-out failed: 5: Input/output error")
            del loaded[argv[2]]
            if runs_it:
                old.terminate()
        return subprocess.CompletedProcess(argv, 113 if shown is None else 0, shown or "", "")

    monkeypatch.setattr(subprocess, "run", launchctl)
    monkeypatch.setattr(sys, "platform", "darwin")  # os-marker: ok — launchctl is a stand-in; nothing else here is macOS
    return alive_at_bootout


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("gateway, command, plist", [
    pytest.param("run-by-the-job", _BARE, "deleted", id="run-by-the-job"),
    pytest.param("started-by-hand", _WRAPPED, "installed", id="started-by-hand"),
    pytest.param("failing-to-boot", _BARE, "installed", id="failing-to-boot"),
    pytest.param("failing-to-boot", _BARE, "deleted", id="failing-to-boot-no-plist"),
])
def test_its_launchd_job_is_unloaded_before_it_exits(gateway, command, plist, home, old_gateway, started, tmp_path,
                                                     monkeypatch):
    """launchd would start it again a tenth of a second later, and its ``--replace`` would kill the gateway
    started here. ``bootout`` signals the job's own process only, and returns at once."""
    label = f"ai.hermes.gateway-{service.service_suffix(home)}"
    definition = tmp_path / f"account/Library/LaunchAgents/{label}.plist"
    definition.parent.mkdir(parents=True)
    if plist == "installed":
        definition.write_bytes(plistlib.dumps({
            "Label": label, "ProgramArguments": command, "KeepAlive": True,
            "EnvironmentVariables": {"HERMES_HOME": str(home)}}))
    on_disk = [path.read_bytes() for path in definition.parent.iterdir()]
    if gateway == "failing-to-boot":
        old_gateway.kill()
        old_gateway.wait()
    else:
        _publish(home, old_gateway)
    alive_at_bootout = _load_job(home, monkeypatch, command, old_gateway, runs_it=gateway == "run-by-the-job")

    if gateway != "failing-to-boot":  # without a socket it is left to the user, job and all
        kept = runtime.ensure_gateway_runtime(home, timeout=8)
        assert "hermes gateway uninstall" in (kept.detail or "")
        assert (old_gateway.poll(), started, alive_at_bootout) == (None, [], [])
        _answers_on_a_socket(home, old_gateway, monkeypatch)

    runtime.ensure_gateway_runtime(home, timeout=8)

    assert started == [(home, {"idle_exit": False})]
    assert alive_at_bootout == [gateway != "failing-to-boot"]
    assert old_gateway.wait(5) == (-9 if gateway == "failing-to-boot" else 0)
    assert [path.read_bytes() for path in definition.parent.iterdir()] == on_disk


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("gateway", ["answering", "failing-to-boot"])
def test_nothing_is_started_beside_a_launchd_job_that_stays_loaded(gateway, home, old_gateway, started, monkeypatch):
    """Its KeepAlive and ``--replace`` would kill the gateway started here."""
    if gateway == "answering":
        _publish(home, old_gateway)
        _answers_on_a_socket(home, old_gateway, monkeypatch)
    else:
        old_gateway.kill()
        old_gateway.wait()
    asked = _load_job(home, monkeypatch, _BARE, old_gateway, runs_it=gateway == "answering", refuses=True)

    result = runtime.ensure_gateway_runtime(home, timeout=8)

    assert (started, len(asked)) == ([], 1)
    assert result.detail == replace.REFUSAL_DETAIL["owner_service_older"]
    assert (old_gateway.poll() is None) == (gateway == "answering")
    assert not (home / ".gateway-planned-stop.json").exists()
