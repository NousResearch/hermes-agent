"""Owner-bound worker occupancy survives the real heartbeat -> board API path."""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
from tools import kanban_tools as kt


@pytest.fixture
def setup(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
                 "HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB", "HERMES_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="worker", assignee="default")
        claimed = kb.claim_task(conn, tid)
        run_id = claimed.current_run_id
        kbd._set_worker_pid(conn, tid, os.getpid(), run_id=run_id, claim_lock=claimed.claim_lock)
    plugin_path = Path(__file__).resolve().parents[2] / "plugins/kanban/dashboard/plugin_api.py"
    spec = importlib.util.spec_from_file_location("kanban_context_plugin_api", plugin_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    app = FastAPI()
    app.include_router(module.router)
    return home, tid, run_id, claimed.claim_lock, TestClient(app)


def _publish(setup, monkeypatch, *, compressor=None, **overrides):
    home, tid, run_id, claim, _client = setup
    env = {"HERMES_KANBAN_TASK": tid, "HERMES_KANBAN_RUN_ID": str(run_id),
           "HERMES_KANBAN_CLAIM_LOCK": claim, "HERMES_KANBAN_BOARD": "default",
           "HERMES_KANBAN_DB": str(home / "kanban.db"), "HERMES_PROFILE": "default"}
    env.update(overrides)
    with monkeypatch.context() as m:
        for name, value in env.items():
            m.setenv(name, value)
        m.setattr(kt, "_auto_heartbeat_last_attempt", 0.0)
        if compressor is None:
            compressor = SimpleNamespace(last_prompt_tokens=41_818, last_real_prompt_tokens=40_000,
                                         context_length=200_000)
        return kt.heartbeat_current_worker_from_env(agent=SimpleNamespace(context_compressor=compressor))


def _read(setup, run_id=None, board="default", worker_pid=None):
    _home, tid, default_run, _claim, client = setup
    return client.get(f"/tasks/{tid}/context", params={"board": board, "run_id": run_id or default_run,
                                                               "worker_pid": worker_pid or os.getpid()})


def test_worker_context_published_through_heartbeat_and_returned_only_on_its_run(setup, monkeypatch):
    _home, _tid, run_id, _claim, client = setup
    assert _read(setup).json() == {"available": False}
    assert _publish(setup, monkeypatch)
    payload = _read(setup).json()
    assert payload == {"available": True, "context_used": 41_818, "context_max": 200_000,
                       "context_source": "local_estimate", "context_estimated": True,
                       "reported_at": payload["reported_at"]}
    assert _read(setup, run_id + 1).json() == {"available": False}
    assert _read(setup, worker_pid=os.getpid() + 1).json() == {"available": False}
    assert _read(setup, board=" ").status_code == 400
    assert client.get(f"/tasks/{_tid}/context").status_code == 422
    kb.create_board("other")
    assert _read(setup, board="other").status_code == 404
    response = client.get("/board", params={"board": "default", "cards": "compact"}).json()
    assert response["board_slug"] == "default"
    card = next(col["tasks"][0] for col in response["columns"] if col["name"] == "running")
    assert card["current_run_id"] == run_id
    assert card["worker_pid"] == os.getpid()


def test_compression_without_current_usage_invalidates_prior_report(setup, monkeypatch):
    assert _publish(setup, monkeypatch)
    compressor = SimpleNamespace(last_prompt_tokens=41_818, last_real_prompt_tokens=41_818,
                                context_length=200_000, awaiting_real_usage_after_compression=True)
    assert _publish(setup, monkeypatch, compressor=compressor)
    assert _read(setup).json() == {"available": False}


@pytest.mark.parametrize("overrides", [
    {"HERMES_PROFILE": "another-profile"},
    {"HERMES_KANBAN_CLAIM_LOCK": "foreign-claim"},
    {"HERMES_KANBAN_RUN_ID": "999999"},
])
def test_foreign_owner_cannot_publish_context_even_if_legacy_heartbeat_operates(setup, monkeypatch, overrides):
    _publish(setup, monkeypatch, **overrides)
    assert _read(setup).json() == {"available": False}


def test_inherited_delegate_does_not_publish(setup, monkeypatch):
    from agent.delegation_context import delegated_child_context
    with delegated_child_context("child"):
        assert not _publish(setup, monkeypatch)
    assert _read(setup).json() == {"available": False}


def test_stale_and_replaced_worker_reports_disappear(setup, monkeypatch):
    _home, tid, run_id, _claim, _client = setup
    assert _publish(setup, monkeypatch)
    with kbc.connect() as conn:
        conn.execute("UPDATE task_events SET created_at=? WHERE task_id=? AND run_id=? AND kind='heartbeat'",
                     (int(time.time()) - 121, tid, run_id))
        conn.commit()
    assert _read(setup).json() == {"available": False}
    assert _publish(setup, monkeypatch)
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET worker_started_at='replaced' WHERE id=?", (tid,))
        conn.execute("UPDATE task_runs SET worker_started_at='replaced' WHERE id=?", (run_id,))
        conn.commit()
    assert _read(setup).json() == {"available": False}

def test_assignment_change_cannot_relabel_an_old_worker_sample(setup, monkeypatch):
    _home, tid, _run_id, _claim, _client = setup
    assert _publish(setup, monkeypatch)
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET assignee='another-profile' WHERE id=?", (tid,))
        conn.commit()
    assert _read(setup).json() == {"available": False}


def test_named_worker_can_publish_own_numeric_usage_without_profile_store(setup, monkeypatch):
    home, tid, run_id, _claim, _client = setup
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET assignee='writer' WHERE id=?", (tid,))
        conn.execute("UPDATE task_runs SET profile='writer' WHERE id=?", (run_id,))
        conn.commit()
    assert _publish(setup, monkeypatch, HERMES_PROFILE="writer")
    assert _read(setup).json()["context_used"] == 41_818
    assert not (home / "profiles" / "writer" / "state.db").exists()


def test_a_different_process_cannot_publish_into_the_same_active_run(setup, monkeypatch):
    _home, tid, run_id, _claim, _client = setup
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (os.getpid() + 1, tid))
        conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (os.getpid() + 1, run_id))
        conn.commit()
    _publish(setup, monkeypatch)
    with kbc.connect() as conn:
        assert all("context_usage" not in (e.payload or {}) for e in kb.list_events(conn, tid))
