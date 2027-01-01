"""Regression tests for corrupt kanban_json and event payload handling (#174201)."""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor
from gateway.session_kanban import (
    _bound_worker_matches,
    _run_worker_turns,
    bind_worker_context,
    record_start_failure,
    record_worker_loss,
    run_task,
    worker_exit_code,
    worker_result,
)
from persistence.core.errors import AuthorityRefusal
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.mark.parametrize("bad_json", ["{bad", "[]", '"str"', "123"])
def test_worker_policy_readers_reject_malformed_kanban_json(bad_json):
    frame = {"policy": {"kanban_json": bad_json, "source": "kanban"}}

    with pytest.raises(ValueError, match="invalid_kanban_policy") as exc_info:
        bind_worker_context(frame)
    assert type(exc_info.value) is ValueError

    with pytest.raises(ValueError, match="invalid_kanban_policy") as exc_info:
        _run_worker_turns(object(), frame, [])
    assert type(exc_info.value) is ValueError

    with pytest.raises(ValueError, match="invalid_kanban_policy") as exc_info:
        record_start_failure(frame, RuntimeError("boom"))
    assert type(exc_info.value) is ValueError


@pytest.mark.parametrize("bad_json", ["{bad", "[]"])
def test_record_worker_loss_never_raises_on_malformed_kanban_json(bad_json):
    policy = SimpleNamespace(kanban_json=bad_json)
    record_worker_loss(policy, "lost", pid=1234, bound=True)


@pytest.mark.parametrize("bad_json", ["{bad", "[]"])
def test_run_task_saved_receipt_malformed_kanban_json_raises_authority_refusal(
    tmp_path, monkeypatch, bad_json
):
    store = storage_handle(tmp_path)
    actor = SessionActor("owner", str(tmp_path), frozenset({"session:create"}), "transport")
    authority = SimpleNamespace(profile_id=str(tmp_path), persistence=store)
    connection = SimpleNamespace(authority=authority, actor=actor, native_owner=True)

    monkeypatch.setattr(store.sessions, "get", lambda _sid: SimpleNamespace(session_id=_sid))
    monkeypatch.setattr(
        store.bindings,
        "receipt",
        lambda _sid: SimpleNamespace(policy={"kanban_json": bad_json}),
    )
    monkeypatch.setattr(
        "gateway.session_policy.restore_policy",
        lambda raw: SimpleNamespace(kanban_json=raw["kanban_json"]),
    )

    params = {"board": "owned", "task_id": "t1", "run_id": 1, "claim_lock": "lock"}
    with pytest.raises(AuthorityRefusal, match="invalid_kanban_policy"):
        asyncio.run(run_task(connection, params))


def test_corrupt_task_event_payloads_fail_closed(tmp_path):
    db_path = tmp_path / "board.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE task_events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "task_id TEXT, run_id INTEGER, kind TEXT, payload TEXT)"
        )
        conn.execute(
            "INSERT INTO task_events(task_id, run_id, kind, payload) VALUES(?, ?, ?, ?)",
            ("t1", 1, "worker_bound", "{bad"),
        )
        conn.execute(
            "INSERT INTO task_events(task_id, run_id, kind, payload) VALUES(?, ?, ?, ?)",
            ("t1", 1, "worker_result", "{bad"),
        )
        conn.commit()

        assert _bound_worker_matches(conn, {"task_id": "t1", "run_id": 1, "claim_lock": "lk"}) is False
    finally:
        conn.close()

    params = {"task_id": "t1", "run_id": 1, "claim_lock": "lk"}
    assert worker_result(db_path, params) == {}
    assert worker_exit_code(db_path, params) == 1
