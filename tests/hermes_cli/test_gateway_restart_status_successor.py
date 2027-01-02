"""The successor must answer /api/actions/gateway-restart/status for the original action PID.

The test owns a temporary home's real runtime lock. Only the restart command is replaced:
inert children run the PID/lock claim step and the HTTP routes, never a gateway or service.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.waiting import wait_until

pytest.importorskip("fastapi")

_CHILD_TIMEOUT = 120
NEVER_STARTED = {"pid": None, "running": False, "exit_code": None}


def _answer(body: dict) -> dict:
    return {key: body[key] for key in ("pid", "running", "exit_code")}


def _client():
    from starlette.testclient import TestClient
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def _status(client, name="gateway-restart") -> dict:
    response = client.get(f"/api/actions/{name}/status?lines=1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"name", "pid", "running", "exit_code", "lines"}
    return _answer(body)


def _replacement():
    """Fresh process: take the real startup claim, then optionally answer one or two polls."""
    out, mode, port = sys.argv[1:]
    if mode in ("child", "child-unpolled"):
        _wait_for_handover(int(port))
    from gateway.run_bootstrap import _start_gateway_claim_pid_file
    from gateway.status import release_gateway_runtime_lock

    assert _start_gateway_claim_pid_file()
    try:
        assert "hermes_cli.web_server" not in sys.modules
        answers = {}
        if mode not in ("unpolled", "child-unpolled"):
            client = _client()
            if mode == "supervised":
                answers["waiting"] = _status(client)
                _wait_for_handover(int(port))
            answers["restart"] = _status(client)
            answers["other"] = _status(client, "gateway-migrate")
        Path(out).write_text(json.dumps(answers), encoding="utf-8")
    finally:
        release_gateway_runtime_lock()


def _replacement_argv(out: Path, mode="poll", port=0) -> list[str]:
    return ["-c", "from tests.hermes_cli.test_gateway_restart_status_successor import _replacement; _replacement()",
            str(out), mode, str(port)]


def _run_replacement(out: Path, mode="poll") -> dict:
    subprocess.run([sys.executable, *_replacement_argv(out, mode)], check=True, timeout=_CHILD_TIMEOUT,
                   cwd=Path(__file__).resolve().parents[2])
    return json.loads(out.read_text(encoding="utf-8"))


def _wait_for_handover(port: int):
    with socket.create_connection(("127.0.0.1", port), timeout=_CHILD_TIMEOUT) as gate:
        assert gate.recv(1) == b"g"


class Handover:
    """A loopback socket the replacement waits on until the old gateway released its lock."""

    def __init__(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.listener.settimeout(_CHILD_TIMEOUT)
        self.port = self.listener.getsockname()[1]

    def go(self, before_release=None) -> None:
        connection, _ = self.listener.accept()
        with connection:
            if before_release is not None:
                before_release()
            connection.sendall(b"g")
        self.listener.close()


@pytest.fixture()
def home(monkeypatch):
    from hermes_cli import web_server
    import hermes_cli.web_server_gateway as gw
    from hermes_constants import get_hermes_home

    home = get_hermes_home().resolve()
    monkeypatch.setattr(gw, "_ACTION_LOG_DIR", home / "logs")
    monkeypatch.setattr(web_server, "_LAST_GATEWAY_RESTART", None)
    monkeypatch.setattr(web_server, "GATEWAY_RESTART_COOLDOWN_SECONDS", 0.0)
    for name in ("_ACTION_PROCS", "_ACTION_RESULTS", "_ACTION_COMMANDS", "_ACTION_IDS", "_ACTION_LOG_STARTS"):
        monkeypatch.setattr(gw, name, {})
    return home


@pytest.fixture()
def client(home):
    return _client()


@pytest.fixture()
def old_gateway(home):
    """This test process holds the home's gateway runtime lock, as the running gateway does."""
    from gateway.status import acquire_gateway_runtime_lock, release_gateway_runtime_lock

    assert acquire_gateway_runtime_lock()
    yield release_gateway_runtime_lock
    release_gateway_runtime_lock()


def _stub_restart(monkeypatch, home):
    """The real restart spawn with the ``hermes gateway restart`` argv swapped for a stand-in."""
    import hermes_cli._launchers as launchers
    import hermes_cli.web_server_gateway as gw

    env = {**os.environ, "HERMES_HOME": str(home)}
    monkeypatch.setattr(gw, "_action_targets_system_gateway", lambda _subcommand: False)
    monkeypatch.setattr(gw, "_profile_action_environment", lambda _subcommand, _overrides=None: dict(env))
    child = {"argv": ["-c", "pass"], "env": env}
    monkeypatch.setattr(launchers, "runtime_command", lambda _root, _subcommand: [sys.executable, *child["argv"]])
    return child


@pytest.fixture()
def restart_child(monkeypatch, home):
    from hermes_cli import web_server

    yield _stub_restart(monkeypatch, home)
    recent = web_server._LAST_GATEWAY_RESTART
    if recent is not None and recent[1].poll() is None:
        recent[1].kill()
        recent[1].wait(timeout=10)


def _restart(client) -> int:
    response = client.post("/api/gateway/restart")
    assert response.status_code == 200, response.text
    return response.json()["pid"]


def _wait_for_child() -> int:
    from hermes_cli import web_server

    assert web_server._LAST_GATEWAY_RESTART is not None
    return web_server._LAST_GATEWAY_RESTART[1].wait(timeout=_CHILD_TIMEOUT)


def _waiting_child(port, exit_code=0):
    return ["-c", f"import socket; s = socket.create_connection(('127.0.0.1', {port}), timeout=120); "
                  f"s.recv(1); s.close(); raise SystemExit({exit_code})"]


def _restart_after_update(out: Path):
    # Boot cached the planned-notice module before the checkout changed. Neither
    # dashboard consumer can rely on a new name having appeared in that module.
    from gateway import restart_notice
    from gateway.status import acquire_gateway_runtime_lock, release_gateway_runtime_lock

    for name in ("track_restart", "restart_successor_result", "bind_restart_record"):
        vars(restart_notice).pop(name, None)
    assert "hermes_cli.web_server" not in sys.modules
    assert acquire_gateway_runtime_lock()
    try:
        client = _client()
        assert _status(client) == NEVER_STARTED
        with pytest.MonkeyPatch.context() as patch:
            _stub_restart(patch, Path(os.environ["HERMES_HOME"]))
            pid = _restart(client)
            assert _wait_for_child() == 0
            out.write_text(str(pid), encoding="utf-8")
    finally:
        release_gateway_runtime_lock()


def test_first_dashboard_import_after_update_can_hand_off_a_restart(tmp_path):
    out = tmp_path / "pid"
    script = ("from tests.hermes_cli.test_gateway_restart_status_successor import _restart_after_update; "
              "from pathlib import Path; import sys; _restart_after_update(Path(sys.argv[1]))")
    subprocess.run([sys.executable, "-c", script, str(out)], check=True, timeout=_CHILD_TIMEOUT,
                   cwd=Path(__file__).resolve().parents[2])
    pid = int(out.read_text(encoding="utf-8"))
    assert _run_replacement(tmp_path / "later.json")["restart"] == {"pid": pid, "running": False, "exit_code": 0}


def test_the_restart_child_that_became_the_gateway_reports_the_restart_finished(
        client, old_gateway, restart_child, tmp_path):
    handover, out = Handover(), tmp_path / "replacement.json"
    restart_child["argv"] = _replacement_argv(out, "child", handover.port)
    pid = _restart(client)
    assert _status(client) == {"pid": pid, "running": True, "exit_code": None}
    old_gateway()
    handover.go()
    assert _wait_for_child() == 0
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["restart"] == {"pid": pid, "running": False, "exit_code": 0}
    assert seen["other"] == NEVER_STARTED
    assert _run_replacement(out)["restart"] == NEVER_STARTED


def test_a_gateway_the_service_manager_started_after_the_child_reports_the_restart_finished(
        client, old_gateway, restart_child, tmp_path):
    # The newest spawn wins even if the previous action was never polled.
    older = _restart(client)
    assert _wait_for_child() == 0
    pid = _restart(client)
    assert pid != older
    assert _wait_for_child() == 0
    old_gateway()
    seen = _run_replacement(tmp_path / "replacement.json")
    assert seen["restart"] == {"pid": pid, "running": False, "exit_code": 0}


def test_a_replacement_answering_while_the_restart_child_waits_reports_it_running_then_finished(
        client, old_gateway, restart_child, tmp_path):
    child_gate, first_poll = Handover(), Handover()
    restart_child["argv"] = _waiting_child(child_gate.port)
    pid = _restart(client)
    old_gateway()

    def finish_child():
        child_gate.go()
        assert _wait_for_child() == 0

    out = tmp_path / "replacement.json"
    with subprocess.Popen([sys.executable, *_replacement_argv(out, "supervised", first_poll.port)],
                          cwd=Path(__file__).resolve().parents[2]) as replacement:
        first_poll.go(before_release=finish_child)
        assert replacement.wait(timeout=_CHILD_TIMEOUT) == 0
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["waiting"] == {"pid": pid, "running": True, "exit_code": None}
    assert seen["restart"] == {"pid": pid, "running": False, "exit_code": 0}


@pytest.mark.parametrize("exit_code", [0, 3])
def test_a_separate_dashboard_keeps_its_in_memory_answer(client, restart_child, exit_code, tmp_path):
    handover = Handover()
    restart_child["argv"] = _waiting_child(handover.port, exit_code)
    pid = _restart(client)
    assert _status(client) == {"pid": pid, "running": True, "exit_code": None}
    handover.go()
    assert _wait_for_child() == exit_code
    assert _status(client) == {"pid": pid, "running": False, "exit_code": exit_code}
    assert _run_replacement(tmp_path / "later.json")["restart"] == NEVER_STARTED


@pytest.mark.parametrize("polled", [True, False])
def test_a_failed_restart_is_never_later_certified(client, home, old_gateway, restart_child, tmp_path, polled):
    from hermes_cli import web_server

    restart_child["argv"] = ["-c", "raise SystemExit(1)"]
    pid = _restart(client)
    assert web_server._LAST_GATEWAY_RESTART is not None
    proc = web_server._LAST_GATEWAY_RESTART[1]
    wait_until(lambda: proc.returncode is not None, what="background reaper to collect the child")
    assert proc.returncode == 1
    wait_until(lambda: not _record(home).exists(), what="failed restart record to be removed")
    if polled:
        assert _status(client) == {"pid": pid, "running": False, "exit_code": 1}
    old_gateway()
    assert _run_replacement(tmp_path / "later.json")["restart"] == NEVER_STARTED


def test_another_profiles_restart_never_certifies_this_gateway(client, old_gateway, restart_child, tmp_path):
    restart_child["env"]["HERMES_HOME"] = str(tmp_path / "other")
    _restart(client)
    assert _wait_for_child() == 0
    old_gateway()
    assert _run_replacement(tmp_path / "later.json")["restart"] == NEVER_STARTED


@pytest.mark.parametrize("child", [True, False])
def test_an_unpolled_replacement_leaves_no_restart_for_a_later_gateway(
        client, old_gateway, restart_child, tmp_path, child):
    out = tmp_path / "first.json"
    if child:
        handover = Handover()
        restart_child["argv"] = _replacement_argv(out, "child-unpolled", handover.port)
        _restart(client)
        old_gateway()
        handover.go()
        assert _wait_for_child() == 0
    else:
        _restart(client)
        assert _wait_for_child() == 0
        old_gateway()
        _run_replacement(out, "unpolled")
    assert json.loads(out.read_text(encoding="utf-8")) == {}
    assert _run_replacement(tmp_path / "later.json")["restart"] == NEVER_STARTED


def _record(home: Path) -> Path:
    return home / "logs" / "gateway-restart.record.json"


def _identity(pid: int) -> list[int]:
    from gateway.status import get_process_start_time

    start = get_process_start_time(pid)
    assert start is not None
    return [pid, start]


@pytest.mark.parametrize("damage", [
    {"spawned_at": 10**400}, {"spawned_at": float("inf")},
    {"action": [10**400, 1]}, {"spawner": [1, 10**400]}, {"successor": [10**400, 1]},
    {"spawned_at": 0}, {"spawned_at": 2**52}, {"successor": None}, {"action": [1, 2**62]},
])
def test_invalid_or_stale_record_cannot_certify_a_restart(client, home, old_gateway, damage):
    # Prove the undamaged record qualifies before varying just one field.
    me = _identity(os.getpid())
    fields = {"action": me, "spawner": [1, 1], "spawned_at": time.time(), "successor": me}
    record = _record(home)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(fields), encoding="utf-8")
    assert _status(client) == {"pid": me[0], "running": False, "exit_code": 0}
    record.write_text(json.dumps({**fields, **damage}), encoding="utf-8")
    assert _status(client) == NEVER_STARTED


@pytest.mark.platforms("linux")
def test_unreaped_restart_child_is_finished(client, home, old_gateway, tmp_path):
    """The reparented CLI can be dead but still have a readable start time."""
    import psutil

    with subprocess.Popen([sys.executable, "-c", "pass"]) as proc:
        wait_until(lambda: psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE)
        record = _record(home)
        record.parent.mkdir(parents=True, exist_ok=True)
        fields = {"action": _identity(proc.pid), "spawner": _identity(os.getpid()), "spawned_at": time.time(),
                  "successor": None}
        record.write_text(json.dumps(fields), encoding="utf-8")
        old_gateway()
        seen = _run_replacement(tmp_path / "replacement.json")
        assert seen["restart"] == {"pid": proc.pid, "running": False, "exit_code": 0}


@pytest.mark.parametrize("damage", ["missing", "not json {", "corrupt-shape", "directory", "unreadable", "too deep"])
def test_an_unreadable_record_degrades_to_the_base_answer(client, home, old_gateway, damage):
    from gateway.action_handoff import bind_restart_record

    record = _record(home)
    record.parent.mkdir(parents=True, exist_ok=True)
    if damage == "directory":
        record.mkdir()
    elif damage == "unreadable":
        record.write_text(json.dumps({"action": [1, 1]}), encoding="utf-8")
        record.chmod(0)
    elif damage != "missing":
        text = {"corrupt-shape": json.dumps({"action": "x"}), "too deep": "[" * 100_000 + "]" * 100_000}
        record.write_text(text.get(damage, damage), encoding="utf-8")
    bind_restart_record()
    assert _status(client) == NEVER_STARTED


def test_a_separate_dashboard_never_touches_the_record_at_startup(client, home, old_gateway, restart_child):
    from gateway.action_handoff import bind_restart_record
    from hermes_cli import web_server_gateway as gw

    _restart(client)
    assert _wait_for_child() == 0
    old_gateway()
    gw._ACTION_PROCS.pop("gateway-restart")
    before = _record(home).read_bytes()
    assert "exit_code" not in json.loads(before)
    bind_restart_record()
    assert _status(client) == NEVER_STARTED
    assert _record(home).read_bytes() == before
