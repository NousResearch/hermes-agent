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
                      "paused": True, "waiting_on": 1}],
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
