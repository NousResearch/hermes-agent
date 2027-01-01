"""The packaged desktop app's update pause for the gateways that run from its MSIX package."""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import gateway.control_socket
import hermes_cli.gateway
from hermes_cli import windows_package_update_gateways as release

APPS = r"C:\Program Files\WindowsApps"
OLD = "NousResearch.HermesBundled_1.0.2.0_arm64__e60prshbsznhj"
PAYLOAD_PYTHON = rf"{APPS}\{OLD}\app\resources\agent-payload\tools\python\python.exe"


def _gateway(pid, profile, home):
    return SimpleNamespace(pid=pid, profile=profile, path=Path(home))


def test_pause_asks_only_this_packages_gateways_to_drain_and_records_them_for_the_waiter(tmp_path, monkeypatch):
    import gateway.control_socket
    import hermes_cli.gateway

    exes = {
        41: PAYLOAD_PYTHON,                                         # the gateway Desktop ensured
        42: r"C:\Users\me\AppData\Local\hermes\venv\Scripts\python.exe",  # a CLI install's gateway
        43: None,                                                   # exited before its exe was read
    }
    requests = []

    def pause(home, **kwargs):
        requests.append((Path(home).name, kwargs))
        return {"pausing": True, "pid": 41, "waiting_on": [{"kind": "turn"}], "force": False}

    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", exes.get)
    monkeypatch.setattr(release, "_process_started", lambda pid: 1000.0 + pid)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", tmp_path / "default"),
        _gateway(42, "work", tmp_path / "work"),
        _gateway(43, "gone", tmp_path / "gone"),
    ])
    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update", pause)
    record = tmp_path / "pause.json"

    release.pause(4242, record)

    # The ordinary update pause (restart when idle), never the force that stops live work.
    assert requests == [("default", {"timeout": gateway.control_socket.UPDATE_PAUSE_CLIENT_TIMEOUT})]
    assert json.loads(record.read_text(encoding="utf-8-sig")) == {
        "owner_pid": 4242,
        "package": OLD,
        "gateways": [{"pid": 41, "started": 1041.0, "profile": "default", "home": str(tmp_path / "default"),
                      "paused": True, "sessions_only": False, "idle_exit": False, "waiting_on": 1}],
    }


def test_active_work_names_only_what_the_pause_would_wait_for_and_pauses_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", {
        41: PAYLOAD_PYTHON, 42: r"C:\hermes\venv\Scripts\python.exe", 43: PAYLOAD_PYTHON}.get)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", tmp_path / "default"),
        _gateway(42, "work", tmp_path / "work"),
        _gateway(43, "stuck", tmp_path / "stuck"),
    ])
    # Python and the scan took 0.7 of the five seconds Desktop waits.
    monkeypatch.setattr(release, "_process_started", lambda pid: time.time() - 0.7)
    asked = []
    both = threading.Barrier(2, timeout=10)  # a gateway that never answers leaves the other its time

    def control(home, verb, *, timeout):
        asked.append((Path(home).name, verb))
        both.wait()
        assert timeout < 4.3
        if Path(home).name == "stuck" or timeout < 3.5:  # the busy one takes that long to answer
            return None
        return {"pid": 41, "active_work": [{"kind": "chat", "session": "local-1", "elapsed_s": 5, "pid": 41}]}

    monkeypatch.setattr(gateway.control_socket, "query_gateway_control", control)

    assert release.main(["active-work"]) == 0

    work = json.loads(capsys.readouterr().out)["active_work"]
    assert [(unit["kind"], unit["session_id"]) for unit in work] == [("chat", "local-1")]
    assert sorted(asked) == [("default", "active-work"), ("stuck", "active-work")]


def test_active_work_gives_a_lone_gateway_all_the_time_that_is_left(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: time.time() - 1.2)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", tmp_path / "default")])
    monkeypatch.setattr(gateway.control_socket, "query_gateway_control", lambda home, verb, *, timeout: {
        "pid": 41, "active_work": [{"kind": "chat", "session": "local-1", "pid": 41}]} if timeout > 3.5 else None)

    assert release.main(["active-work"]) == 0
    assert len(json.loads(capsys.readouterr().out)["active_work"]) == 1


def test_first_pause_survives_interruption_during_next_profile(tmp_path, monkeypatch):
    record = tmp_path / "pause.json"
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid: PAYLOAD_PYTHON)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", tmp_path / "default"),
        _gateway(42, "work", tmp_path / "work"),
    ])

    def pause(home, **_):
        if home.name == "work":
            raise TimeoutError
        return {"pausing": True, "pid": 41, "waiting_on": [{"kind": "turn"}]}

    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update", pause)
    with pytest.raises(TimeoutError):
        release.pause(4242, record)

    assert record.exists()
    saved = json.loads(record.read_text(encoding="utf-8-sig"))
    assert saved["owner_pid"] == 4242
    assert [(g["pid"], g["paused"]) for g in saved["gateways"]] == [(41, True)]


def test_cancel_lets_the_paused_gateways_keep_serving_and_drops_the_record(tmp_path, monkeypatch):
    import gateway.control_socket

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "home": str(tmp_path / "default"), "paused": True},
        {"pid": 42, "home": str(tmp_path / "work"), "paused": False},
    ]}), encoding="utf-8")
    cancelled = []
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause",
                        lambda home, **_: cancelled.append(Path(home).name) or {"cancelled": True})

    assert release.cancel(record) == {"gateways": [{"pid": 41, "cancelled": True}]}
    assert cancelled == ["default"]
    assert not record.exists()


def test_cancel_starts_again_a_gateway_whose_stop_had_already_begun(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "home": str(tmp_path / "default"), "paused": True},
        {"pid": 42, "home": str(tmp_path / "work"), "paused": True},
    ]}), encoding="utf-8")
    # default was idle and began exiting the moment it was paused; work was still draining.
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause",
                        lambda home, **_: {"cancelled": Path(home).name == "work"})

    def exited(pid):
        raise psutil.NoSuchProcess(pid)

    ensured = []
    monkeypatch.setattr(psutil, "Process", exited)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: ensured.append(Path(home).name) or SimpleNamespace(state="ready"))

    assert release.cancel(record) == {"gateways": [
        {"pid": 41, "cancelled": False, "restarted": True},
        {"pid": 42, "cancelled": True},
    ]}
    assert ensured == ["default"]
    assert not record.exists()


def test_store_rollback_does_not_cancel_or_wait_on_a_reused_pid(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime
    from hermes_cli import update_lock

    record = tmp_path / "pause.json"
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(update_lock, "update_marker_path", lambda: tmp_path / "marker")
    monkeypatch.setattr(release, "_process_exe", lambda pid: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_wait_for_release", lambda *args: [])
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes",
                        lambda: [_gateway(41, "default", tmp_path / "default")])
    requests = []

    def request(home, verb, **kwargs):
        requests.append(verb)  # The idle gateway exits before its ACK arrives.
        return {"pausing": True, "pid": 41}, True

    class Process:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 1000.25 if requests else 1000.0

        def wait(self, timeout=None):
            raise psutil.TimeoutExpired(timeout)

    ensured = []
    monkeypatch.setattr(gateway.control_socket, "query_gateway_control_checked", request)
    monkeypatch.setattr(psutil, "Process", Process)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: ensured.append(Path(home).name) or SimpleNamespace(state="ready"))

    release.pause(4242, record, wait_seconds=1)
    assert release.cancel(record) == {"gateways": [{"pid": 41, "cancelled": False, "restarted": True}]}
    assert requests == ["pause-for-update"]
    assert ensured == ["default"]


def test_a_failed_update_restarts_each_gateway_in_the_mode_it_ran_in(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    # A dashboard's sessions-only, idle-exit gateway and a full one, each with its own PID record.
    homes = {41: tmp_path / "default", 42: tmp_path / "work"}
    argvs = {41: ["hermes", "gateway", "run", "--sessions-only", "--idle-exit"], 42: ["hermes", "gateway", "run"]}
    for pid, home in homes.items():
        home.mkdir()
        (home / "gateway.pid").write_text(json.dumps({"pid": pid, "argv": argvs[pid]}), encoding="utf-8")
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: None)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", homes[41]), _gateway(42, "work", homes[42])])

    def pause(home, **_):  # both were idle: each exits at once and takes its PID record with it
        (Path(home) / "gateway.pid").unlink()
        return {"pausing": True, "waiting_on": []}

    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update", pause)
    record = tmp_path / "pause.json"
    release.pause(4242, record)

    saved = json.loads(record.read_text(encoding="utf-8-sig"))["gateways"]
    assert [(g["pid"], g["sessions_only"], g["idle_exit"]) for g in saved] == [(41, True, True), (42, False, False)]

    def exited(pid):
        raise psutil.NoSuchProcess(pid)

    ensured = []
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause", lambda home, **_: {"cancelled": False})
    monkeypatch.setattr(psutil, "Process", exited)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **kw: ensured.append((Path(home).name, kw.get("sessions_only", False),
                                                           kw.get("idle_exit", False))) or SimpleNamespace(state="ready"))

    release.cancel(record)

    assert ensured == [("default", True, True), ("work", False, False)]


def test_cancel_asks_every_paused_gateway_before_waiting_on_or_starting_any(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "home": str(tmp_path / "default"), "paused": True},
        {"pid": 42, "home": str(tmp_path / "work"), "paused": True},
    ]}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause",
                        lambda home, **_: calls.append(("cancel", Path(home).name))
                        or {"cancelled": Path(home).name == "work"})

    class Stopping:  # default's stop had begun: it is waited on until it exits
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 0.0

        def wait(self, timeout=None):
            calls.append(("wait", self.pid))

    monkeypatch.setattr(psutil, "Process", Stopping)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: calls.append(("ensure", Path(home).name)) or SimpleNamespace(state="ready"))

    assert release.cancel(record) == {"gateways": [
        {"pid": 41, "cancelled": False, "restarted": True},
        {"pid": 42, "cancelled": True},
    ]}
    assert calls == [("cancel", "default"), ("cancel", "work"), ("wait", 41), ("ensure", "default")]


def test_cancel_leaves_a_gateway_that_went_back_to_its_own_planned_restart(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "home": str(tmp_path / "default"), "paused": True},
    ]}), encoding="utf-8")
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause",
                        lambda home, **_: {"cancelled": False, "plan_restored": True})
    touched = []
    monkeypatch.setattr(psutil, "Process", lambda pid: touched.append(("process", pid)))
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: touched.append(("ensure", Path(home).name)))

    assert release.cancel(record) == {"gateways": [{"pid": 41, "cancelled": False, "plan_restored": True}]}
    assert touched == []
    assert not record.exists()


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Start a real process whose executable lies in this package's folder (a copy of ``sh``)."""
    folder = tmp_path / "pf" / "WindowsApps" / OLD
    folder.mkdir(parents=True)
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("sys.executable", str(folder / "python"))
    procs = []

    def _start(exe: str, seconds: float) -> subprocess.Popen:
        if not (folder / exe).exists():
            # A shell, not ``sleep``: the host's coreutils can be a multicall binary that
            # dispatches on the name it was EXECUTED under and refuses to start a copy
            # renamed to sit in the package folder ("Requested utility `sleep` does not
            # match executable name"). A shell runs the same command under any name, so
            # the fixture does not depend on how the host dispatches.
            shutil.copy(shutil.which("sh") or "/bin/sh", folder / exe)
        # ``sleep N; :`` keeps the shell the process the code under test looks at: a shell
        # that execs its last command would be replaced by that command.
        procs.append(
            subprocess.Popen(
                [str(folder / exe), "-c", f"sleep {seconds}; :"], stdin=subprocess.DEVNULL
            )
        )
        return procs[-1]

    yield _start
    for proc in procs:
        proc.kill()
        proc.wait()


@pytest.mark.platforms("posix")
def test_the_spawned_package_process_runs_the_copy_under_its_own_name(start):
    """The fixture's process must be the copy inside the package folder.

    The copy is renamed to sit in the package folder, and the host's coreutils may be a
    multicall binary that dispatches on the name it was EXECUTED under: a copy of
    ``sleep`` renamed to ``Hermes`` refuses to start ("Requested utility `sleep` does
    not match executable name"), so the process is gone before the update-wait can see
    it. The copy is a shell, which runs under any name.
    """
    import psutil

    app = start("Hermes", 600)

    assert app.poll() is None, "the spawned package process died immediately"
    assert psutil.Process(app.pid).exe().endswith(f"/{OLD}/Hermes")


@pytest.mark.platforms("posix")
def test_store_wait_returns_once_the_packages_other_processes_exit(tmp_path, start):
    app = start("Hermes", 600)
    start("Hermes", 600)  # the app's own helper processes share its executable and never block
    gateway = start("gateway", 1.5)

    result = release.pause(app.pid, tmp_path / "pause.json", wait_seconds=30)

    assert gateway.poll() is not None
    assert (result["all_exited"], result["remaining"]) == (True, [])


@pytest.mark.platforms("posix")
def test_store_counts_a_bundled_ancestor_above_desktop_but_not_the_helpers_launcher(start, monkeypatch):
    import psutil

    gateway, app, launcher = (start(name, 600) for name in ("gateway", "Hermes", "launcher"))
    with monkeypatch.context() as patch:
        patch.setattr(psutil.Process, "parents", lambda self: [launcher, app, gateway])
        assert release._package_processes(OLD, app.pid) == [{"pid": gateway.pid, "exe": "gateway"}]


@pytest.mark.platforms("posix")
def test_store_wait_fails_on_a_package_process_no_profile_scan_found(tmp_path, start):
    # A gateway of an unreadable profile: the profile scan never finds it, so it is never paused.
    app = start("Hermes", 600)
    stray = start("gateway", 600)

    result = release.pause(app.pid, tmp_path / "pause.json", wait_seconds=1)

    assert stray.poll() is None  # reported, never stopped
    assert (result["all_exited"], result["remaining"]) == (False, [{"pid": stray.pid, "exe": "gateway"}])


@pytest.mark.platforms("posix")
def test_store_wait_matches_the_package_whatever_the_case_of_its_folder_name(tmp_path, start, monkeypatch):
    # Windows names one folder however a path spells it: the helper's own path reporting the package
    # name lowercased must still find a process running from the folder as installed.
    app = start("Hermes", 600)
    stray = start("gateway", 600)
    monkeypatch.setattr("sys.executable", str(tmp_path / "pf" / "WindowsApps" / OLD.lower() / "python"))

    result = release.pause(app.pid, tmp_path / "pause.json", wait_seconds=1)

    assert (result["all_exited"], [entry["pid"] for entry in result["remaining"]]) == (False, [stray.pid])


@pytest.mark.platforms("posix")
def test_store_pause_holds_the_update_marker_for_the_app_until_cancel(tmp_path, start):
    from hermes_cli.gateway_windows_startup import _update_running
    from hermes_cli.update_lock import update_marker_path

    app = start("Hermes", 600)
    record = tmp_path / "pause.json"

    assert release.pause(app.pid, record, wait_seconds=1)["all_exited"] is True

    # The install runs after this helper exits: the claim names the app, so the Startup login item
    # does not relaunch (and ``gateway ensure`` does not start) a gateway the pause drained.
    marker = update_marker_path()
    assert marker.read_text(encoding="ascii").splitlines()[0] == str(app.pid)
    assert _update_running(marker)
    assert release.cancel(record) == {"gateways": []}
    assert not marker.exists()

    # Another update's live claim: nothing would keep the drained gateways down, so nothing is paused.
    from hermes_cli.update_lock import claim_marker_for

    assert claim_marker_for(app.pid) is not None
    other = start("Hermes", 600)
    assert release.pause(other.pid, record, wait_seconds=1) == {
        "owner_pid": other.pid, "package": OLD, "gateways": [], "all_exited": False,
        "error": "update_marker_unavailable"}
    assert not record.exists()


def test_cancel_keeps_the_record_of_a_gateway_it_could_not_start_again(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "home": str(tmp_path / "default"), "paused": True},
        {"pid": 42, "home": str(tmp_path / "work"), "paused": True},
    ]}), encoding="utf-8")
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause", lambda home, **_: {"cancelled": False})

    def exited(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", exited)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: SimpleNamespace(state="ready" if Path(home).name == "work" else "failed"))

    assert release.cancel(record)["gateways"][0] == {"pid": 41, "cancelled": False, "restarted": False}
    assert [g["pid"] for g in json.loads(record.read_text(encoding="utf-8-sig"))["gateways"]] == [41]


def test_cancel_of_an_unreadable_record_reports_the_marker_may_still_stand(tmp_path):
    record = tmp_path / "pause.json"
    record.mkdir()  # reads fail like a record another process holds open

    assert release.cancel(record)["marker_withdrawn"] is False
    assert release.cancel(tmp_path / "missing.json") == {"gateways": []}
