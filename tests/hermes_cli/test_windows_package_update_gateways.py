"""The packaged desktop app's update pause for the gateways that run from its MSIX package."""

import json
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
    assert requests == [("default", {})]
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "owner_pid": 4242,
        "package": OLD,
        "gateways": [{"pid": 41, "started": 1041.0, "profile": "default", "home": str(tmp_path / "default"),
                      "paused": True, "sessions_only": False, "idle_exit": False, "waiting_on": 1}],
    }


def test_first_pause_survives_interruption_during_next_profile(tmp_path, monkeypatch):
    record = tmp_path / "pause.json"
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid: PAYLOAD_PYTHON)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda: [
        _gateway(41, "default", tmp_path / "default"),
        _gateway(42, "work", tmp_path / "work"),
    ])

    def pause(home):
        if home.name == "work":
            raise TimeoutError
        return {"pausing": True, "pid": 41, "waiting_on": [{"kind": "turn"}]}

    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update", pause)
    with pytest.raises(TimeoutError):
        release.pause(4242, record)

    assert record.exists()
    saved = json.loads(record.read_text(encoding="utf-8"))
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


def test_cancel_does_not_wait_on_a_process_that_reused_the_gateways_pid(tmp_path, monkeypatch):
    import psutil

    import hermes_cli.gateway_runtime

    record = tmp_path / "pause.json"
    record.write_text(json.dumps({"owner_pid": 1, "gateways": [
        {"pid": 41, "started": 1000.0, "home": str(tmp_path / "default"), "paused": True},
    ]}), encoding="utf-8")
    monkeypatch.setattr(gateway.control_socket, "cancel_gateway_update_pause", lambda home, **_: {"cancelled": False})

    class Stranger:  # pid 41 now belongs to a long-lived process started after the gateway exited
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 5000.0

        def wait(self, timeout=None):
            raise psutil.TimeoutExpired(timeout)

    ensured = []
    monkeypatch.setattr(psutil, "Process", Stranger)
    monkeypatch.setattr(hermes_cli.gateway_runtime, "ensure_gateway_runtime",
                        lambda home, **_: ensured.append(Path(home).name) or SimpleNamespace(state="ready"))

    assert release.cancel(record) == {"gateways": [{"pid": 41, "cancelled": False, "restarted": True}]}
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

    def pause(home):  # both were idle: each exits at once and takes its PID record with it
        (Path(home) / "gateway.pid").unlink()
        return {"pausing": True, "waiting_on": []}

    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update", pause)
    record = tmp_path / "pause.json"
    release.pause(4242, record)

    saved = json.loads(record.read_text(encoding="utf-8"))["gateways"]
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


def test_pause_wait_seconds_waits_for_exits_and_ignores_reused_pids(tmp_path, monkeypatch):
    import psutil

    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid, *, strict=False: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: 1000.0 + pid)
    scans = [
        [_gateway(41, "default", tmp_path / "default"), _gateway(42, "work", tmp_path / "work")],
        [],
    ]
    strict_flags = []

    def fake_find(*, strict=False):
        strict_flags.append(strict)
        return scans.pop(0)

    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", fake_find)
    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update",
                        lambda home: {"pausing": True, "waiting_on": []})

    waited = []

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            # pid 41 matches the gateway's birth time; pid 42 was reused by an unrelated process.
            return 1041.0 if self.pid == 41 else 9999.0

        def wait(self, timeout=None):
            waited.append((self.pid, timeout))

    monkeypatch.setattr(psutil, "Process", FakeProc)
    record = tmp_path / "pause.json"

    out = release.pause(4242, record, wait_seconds=15.0)

    assert out["all_exited"] is True
    assert out["verified"] is True
    assert strict_flags == [True, True]
    assert [(g["pid"], g["exited"]) for g in out["gateways"]] == [(41, True), (42, True)]
    assert [pid for pid, _ in waited] == [41]
    assert waited[0][1] > 0
    # The on-disk pause record keeps the same schema for cancel/relaunch-waiter.
    saved = json.loads(record.read_text(encoding="utf-8"))
    assert "exited" not in saved["gateways"][0]


def test_pause_wait_seconds_reports_all_exited_false_when_a_gateway_stays_alive(tmp_path, monkeypatch):
    import psutil

    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid, *, strict=False: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: 1000.0 + pid)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda *, strict=False: [
        _gateway(41, "default", tmp_path / "default"),
    ])
    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update",
                        lambda home: {"pausing": True, "waiting_on": [{"kind": "turn"}]})

    class BusyProc:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 1041.0

        def wait(self, timeout=None):
            raise psutil.TimeoutExpired(timeout)

    monkeypatch.setattr(psutil, "Process", BusyProc)
    record = tmp_path / "pause.json"

    out = release.pause(4242, record, wait_seconds=2.0)

    assert out["all_exited"] is False
    assert out["verified"] is True
    assert [(g["pid"], g["exited"]) for g in out["gateways"]] == [(41, False)]


def test_pause_wait_seconds_blocks_when_a_replacement_gateway_starts_during_drain(tmp_path, monkeypatch):
    import psutil

    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_exe", lambda pid, *, strict=False: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: 1000.0 + pid)
    scans = [
        [_gateway(41, "default", tmp_path / "default"), _gateway(42, "work", tmp_path / "work")],
        [_gateway(99, "default", tmp_path / "default")],
    ]
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda *, strict=False: scans.pop(0))
    paused_homes = []
    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update",
                        lambda home: paused_homes.append(Path(home).name) or {"pausing": True, "waiting_on": []})

    class ExitingProc:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 1000.0 + self.pid

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(psutil, "Process", ExitingProc)
    record = tmp_path / "pause.json"

    out = release.pause(4242, record, wait_seconds=10.0)

    assert out["all_exited"] is False
    assert out["verified"] is True
    assert [(g["pid"], g["exited"]) for g in out["gateways"]] == [(41, True), (42, True)]
    assert out["remaining_gateways"] == [
        {"pid": 99, "profile": "default", "home": str(tmp_path / "default")}
    ]
    # Replacement is reported to block install without being paused or killed again.
    assert paused_homes == ["default", "work"]


def test_pause_wait_seconds_treats_discovery_or_exe_inspection_errors_as_unverified(tmp_path, monkeypatch):
    import psutil

    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    record = tmp_path / "pause.json"

    # Initial strict scan fails (e.g. unreadable profiles dir).
    def deny_discovery(*, strict=False):
        assert strict is True
        raise PermissionError("profiles directory unreadable")

    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", deny_discovery)
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["all_exited"] is False
    assert out["verified"] is False
    assert "profiles directory unreadable" in out["error"]

    # Post-wait strict scan fails after initial gateway exits.
    calls = {"n": 0}

    def fail_second_scan(*, strict=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return [_gateway(41, "default", tmp_path / "default")]
        raise RuntimeError("Could not inspect gateway PID for profile default")

    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", fail_second_scan)
    monkeypatch.setattr(release, "_process_exe", lambda pid, *, strict=False: PAYLOAD_PYTHON)
    monkeypatch.setattr(release, "_process_started", lambda pid: 1041.0)
    monkeypatch.setattr(gateway.control_socket, "pause_gateway_for_update",
                        lambda home: {"pausing": True, "waiting_on": []})

    class ExitingProc:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 1041.0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(psutil, "Process", ExitingProc)
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["all_exited"] is False
    assert out["verified"] is False
    assert "Could not inspect gateway PID" in out["error"]
    assert record.exists()

    # Live process exe inspection raises AccessDenied -> unverified (not treated as empty).
    monkeypatch.undo()
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda *, strict=False: [
        _gateway(41, "default", tmp_path / "default"),
    ])

    class DeniedProc:
        def __init__(self, pid):
            self.pid = pid

        def exe(self):
            raise psutil.AccessDenied(self.pid)

    monkeypatch.setattr(psutil, "Process", DeniedProc)
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["all_exited"] is False
    assert out["verified"] is False


def test_pause_wait_seconds_requires_known_package_and_passes_on_empty_or_unrelated_cli_gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    record = tmp_path / "pause.json"

    # Non-MSIX executable cannot prove MSIX package release when wait_seconds > 0.
    monkeypatch.setattr("sys.executable", r"C:\Users\me\AppData\Local\hermes\venv\Scripts\python.exe")
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["package"] is None
    assert out["all_exited"] is False
    assert out["verified"] is False

    # Passing controls: genuinely empty scan and unrelated CLI gateway only.
    monkeypatch.setattr("sys.executable", PAYLOAD_PYTHON)
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda *, strict=False: [])
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["all_exited"] is True
    assert out["verified"] is True

    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes", lambda *, strict=False: [
        _gateway(55, "cli", tmp_path / "cli"),
    ])
    monkeypatch.setattr(
        release,
        "_process_exe",
        lambda pid, *, strict=False: r"C:\Users\me\AppData\Local\hermes\venv\Scripts\python.exe",
    )
    out = release.pause(4242, record, wait_seconds=5.0)
    assert out["all_exited"] is True
    assert out["verified"] is True
    assert out["gateways"] == []


def test_cli_pause_forwards_wait_seconds(tmp_path, monkeypatch, capsys):
    seen = []

    def fake_pause(owner_pid, record, *, wait_seconds=0.0):
        seen.append((owner_pid, record, wait_seconds))
        return {"package": OLD, "gateways": [], "all_exited": True}

    monkeypatch.setattr(release, "pause", fake_pause)
    record = tmp_path / "pause.json"

    assert release.main(["pause", "--owner-pid", "77", "--record", str(record), "--wait-seconds", "60"]) == 0
    assert seen == [(77, record, 60.0)]
    assert json.loads(capsys.readouterr().out)["all_exited"] is True
