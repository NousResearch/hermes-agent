"""The cloud agent's authority over its imports (``web_routers/import_ops.py``).

The real import, restore and action-status routes; only the spawned ``hermes import`` is replaced,
by a fake that keeps the same books as ``_spawn_hermes_action``. The Python transfer client runs
against the same routes over HTTP.
"""

import json
import os
import threading
import zipfile

import pytest

from tests.loopback_ports import listen_port as _free_port
from tests.waiting import wait_until


class _Import:
    def __init__(self, pid):
        self.pid, self.code = pid, None

    def poll(self):
        return self.code


@pytest.fixture
def agent(tmp_path, monkeypatch):
    from fastapi import FastAPI

    import hermes_cli.web_server_gateway as gw
    from hermes_cli.web_routers import actions, ops, transfer

    home = tmp_path / "hermes"
    (home / "logs").mkdir(parents=True)
    (home / "config.yaml").write_text("model: {}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gw, "_ACTION_LOG_DIR", home / "logs")
    for table in (gw._ACTION_PROCS, gw._ACTION_IDS, gw._ACTION_RESULTS, gw._ACTION_LOG_STARTS):
        monkeypatch.delitem(table, "import", raising=False)
    spawned = []

    def spawn(subcommand, name, *, env_overrides=None, output=None):
        proc = _Import(4000 + len(spawned))
        spawned.append((subcommand, env_overrides["HERMES_ACTION_ID"]))
        gw._ACTION_PROCS[name], gw._ACTION_IDS[name] = proc, env_overrides["HERMES_ACTION_ID"]
        return proc

    monkeypatch.setattr(gw, "_spawn_hermes_action", spawn)
    app = FastAPI()
    for router in (ops.router, transfer.router, actions.status_router):
        app.include_router(router)
    return app, home, spawned, gw


@pytest.fixture
def http(agent):
    from fastapi.testclient import TestClient
    return TestClient(agent[0])


def _record(home, *entries):
    path = home / "backups" / "imports.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"pid": os.getpid(), "start_time": None, "keep_host": True, **entry}
                                for entry in entries]))


def _archive(home, name="undo.zip"):
    path = home / "backups" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("config.yaml", "model: {}\n")
    return str(path)


def _import(http, archive, **body):
    return http.post("/api/ops/import", json={"archive": archive, "force": True, **body})


def test_a_second_import_is_refused_while_one_runs_and_allowed_once_it_ended(agent, http):
    _app, home, spawned, gw = agent
    first = _import(http, _archive(home)).json()

    refused = _import(http, _archive(home))

    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "import_running"
    assert refused.json()["detail"]["action_id"] == first["action_id"]
    assert len(spawned) == 1
    gw._ACTION_PROCS["import"].code = 0
    _record(home, {"action_id": first["action_id"], "exit_code": 0})
    assert _import(http, _archive(home)).status_code == 200 and len(spawned) == 2


def test_an_import_still_running_after_the_dashboard_restarted_is_refused_too(agent, http):
    _app, home, spawned, _gw = agent
    _record(home, {"action_id": "c" * 32})  # this test process stands in for the live import

    refused = http.post("/api/ops/import", json={"archive": _archive(home), "force": True})

    assert refused.status_code == 409 and refused.json()["detail"]["action_id"] == "c" * 32
    assert spawned == []


def test_a_repeated_request_key_answers_with_the_import_it_started(agent, http):
    _app, home, spawned, gw = agent
    first = _import(http, _archive(home), request_key="k1").json()
    again = _import(http, _archive(home), request_key="k1").json()

    assert again["replayed"] is True and again["action_id"] == first["action_id"]
    assert len(spawned) == 1
    # ...also once it finished and the dashboard restarted: the record still knows the key's import.
    gw._ACTION_PROCS["import"].code = 0
    for table in (gw._ACTION_PROCS, gw._ACTION_IDS, gw._ACTION_RESULTS):
        table.pop("import", None)
    _record(home, {"action_id": first["action_id"], "exit_code": 0})
    assert _import(http, _archive(home), request_key="k1").json()["replayed"] is True
    assert len(spawned) == 1
    assert _import(http, _archive(home), request_key="k2").json().get("replayed") is None


def test_replacement_dashboard_sees_the_child_before_it_enters_import(agent, http, monkeypatch):
    from argparse import Namespace

    from hermes_cli import import_record
    from hermes_cli.web_routers import import_ops

    _app, home, spawned, _gw = agent
    archive = _archive(home)

    def spawn(argv, name, *, env_overrides):
        spawned.append(argv)
        monkeypatch.setenv("HERMES_ACTION_ID", env_overrides["HERMES_ACTION_ID"])
        return _Import(os.getpid())  # no dashboard-local registry survives the restart

    monkeypatch.setattr(import_ops, "_spawn_hermes_action", spawn)
    first = _import(http, archive, request_key="same").json()
    retry = _import(http, archive, request_key="same").json()
    assert retry["replayed"] and retry["action_id"] == first["action_id"]
    assert _import(http, archive, request_key="different").status_code == 409
    assert len(spawned) == 1
    assert _status(http, first["action_id"]).json()["running"]
    monkeypatch.setattr("hermes_cli.backup.run_import", lambda args: 0)
    assert import_record.run_recorded_import(Namespace()) == 0
    entry, = import_record.read_record(home)
    assert entry.action_id == first["action_id"] and entry.exit_code == 0


def test_undo_replay_precedes_supersession(agent, http):
    _app, home, spawned, _gw = agent
    archive = _archive(home)
    first = _import(http, archive, keep_host=True, request_key="undo").json()
    _record(home, {"undo_archive": archive, "exit_code": 0},
            {"undo_archive": _archive(home, "U.zip"), "action_id": first["action_id"]})
    retry = _import(http, archive, keep_host=True, request_key="undo").json()
    assert retry["replayed"] and retry["action_id"] == first["action_id"]
    assert len(spawned) == 1


def test_upload_replays_without_staging_another_copy(agent, http):
    from pathlib import Path

    _app, home, spawned, _gw = agent
    files = {"file": ("backup.zip", Path(_archive(home)).read_bytes())}

    def upload():
        return http.post("/api/ops/import-upload", files=files, data={"request_key": "upload"}).json()

    first = upload()
    retry = upload()
    assert retry["replayed"] and retry["action_id"] == first["action_id"]
    assert len(spawned) == 1
    assert list(Path(first["archive"]).parent.glob("dashboard-import-*.zip")) == [Path(first["archive"])]


def test_an_undo_a_later_restore_replaced_is_refused(agent, http):
    _app, home, spawned, _gw = agent
    older, newer = _archive(home, "A.zip"), _archive(home, "B.zip")
    _record(home, {"undo_archive": older, "exit_code": 0}, {"undo_archive": newer, "exit_code": 0})

    refused = _import(http, older, keep_host=True)

    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "undo_superseded"
    assert spawned == []
    assert _import(http, newer, keep_host=True).status_code == 200


def _status(http, action_id):
    return http.get("/api/actions/import/status", params={"action_id": action_id, "lines": 5})


def test_status_answers_for_one_import_after_a_restart_and_says_when_it_knows_none(agent, http):
    from hermes_cli.backup_keep_host import MESSAGING_OFF_LINE

    _app, home, _spawned, gw = agent
    (home / "logs" / "action-import.log").write_text(
        f"\n=== import started 2026-12-15 10:00:00 {'d' * 32} ===\n{MESSAGING_OFF_LINE}telegram\n"
        f"\n=== import started 2026-12-15 11:00:00 {'e' * 32} ===\nsomething else\n")
    _record(home, {"action_id": "d" * 32, "undo_archive": "/b/A.zip", "exit_code": 0},
            {"action_id": "e" * 32, "start_time": -1})

    done, interrupted, unknown = _status(http, "d" * 32), _status(http, "e" * 32), _status(http, "f" * 32)

    assert done.json()["exit_code"] == 0 and done.json()["undo_archive"] == "/b/A.zip"
    assert done.json()["messaging_off"] == ["telegram"]
    assert not any("something else" in line for line in done.json()["lines"])
    assert "something else" in interrupted.json()["lines"]
    gw._ACTION_RESULTS["import"] = {"action_id": "d" * 32, "pid": os.getpid(), "exit_code": 0}
    gw._ACTION_LOG_STARTS["import"] = (os.getpid(), 0)
    assert "messaging_off" not in _status(http, "e" * 32).json()
    assert interrupted.json()["running"] is False and interrupted.json()["interrupted"] is True
    assert unknown.status_code == 404 and unknown.json()["detail"]["code"] == "unknown_action"


def test_status_for_this_dashboards_own_import_keeps_answering_after_it_ended(agent, http):
    _app, home, _spawned, gw = agent
    started = _import(http, _archive(home)).json()
    assert _status(http, started["action_id"]).json()["running"] is True

    gw._ACTION_PROCS["import"].code = 1
    ended = _status(http, started["action_id"]).json()
    again = _status(http, started["action_id"]).json()  # the route moved it to the finished results

    assert ended["exit_code"] == again["exit_code"] == 1
    assert again["action_id"] == started["action_id"] and again["interrupted"] is False


# --- the Python transfer client against these routes ---------------------------------------------

@pytest.fixture
def served(agent, monkeypatch):
    """*agent* over HTTP. The first restore reply is lost after the import started."""
    import uvicorn
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from hermes_cli.cloud_agents import transfer

    app, home, spawned, gw = agent
    lost = {"restore": 0}

    @app.middleware("http")
    async def _lose_first_reply(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/api/ops/transfer/restore" and not lost["restore"]:
            lost["restore"] += 1
            return JSONResponse({"detail": "bad gateway"}, status_code=502)
        return response

    monkeypatch.setattr(transfer.agents, "mint_agent_token", lambda _id, rejected="": {"access_token": "pass"})
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started or not thread.is_alive(), timeout=15, what="cloud agent serving")
    yield transfer.AgentDashboard("a1", f"http://127.0.0.1:{port}"), home, spawned, gw
    server.should_exit = True
    thread.join(timeout=10)


def _upload(home):
    path = home / "backups" / f"transfer-upload-{'a' * 24}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("config.yaml", "model: {}\n")
    return path.stat().st_size, "a" * 24


def test_the_client_retries_a_restore_whose_reply_was_lost_and_the_agent_restores_once(served):
    from hermes_cli.cloud_agents import transfer

    dashboard, home, spawned, gw = served
    size, upload_id = _upload(home)

    def finish(_seconds):
        if gw._ACTION_PROCS.get("import") is not None:
            gw._ACTION_PROCS["import"].code = 1  # it fails: the client reports, not the exit code here

    with pytest.raises(transfer.TransferRestoreError):
        transfer.restore(dashboard, size, upload_id, lambda _line: None, sleep=finish, operations=True)

    assert len(spawned) == 1


def test_the_client_never_retries_a_restore_on_an_agent_without_import_authority(served):
    from hermes_cli.cloud_agents import transfer

    dashboard, home, spawned, _gw = served
    size, upload_id = _upload(home)

    with pytest.raises(transfer.TransferError):
        transfer.restore(dashboard, size, upload_id, lambda _line: None, sleep=lambda _s: None, operations=False)

    assert len(spawned) == 1  # one attempt: an older agent would have started a second import


def test_the_client_reports_an_interrupted_import_as_a_failure(served):
    from hermes_cli.cloud_agents import transfer

    dashboard, home, _spawned, _gw = served
    _record(home, {"action_id": "e" * 32, "start_time": -1})

    with pytest.raises(transfer.TransferError, match="stopped before it finished"):
        transfer.wait_for_action(dashboard, "import", lambda _line: None, sleep=lambda _s: None, action_id="e" * 32)
