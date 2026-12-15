"""Private-network Kanban feed contract for the separate HomeLab portal."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from hermes_cli.kanban_portal_feed import MAX_TASK_ID_CHARS, MAX_TASKS, build_snapshot, connect_readonly, _safe_evidence
from hermes_cli.web_routers.kanban_portal import router


PORTAL_IP = "172.17.10.3"


def _db(path: Path, count: int = 2) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT, body TEXT, status TEXT, priority INTEGER, "
        "created_at INTEGER, completed_at INTEGER, project_id TEXT, completion_contract TEXT);"
        "CREATE TABLE task_links (parent_id TEXT, child_id TEXT);"
        "CREATE TABLE task_events (id INTEGER PRIMARY KEY, task_id TEXT, kind TEXT, payload TEXT, created_at INTEGER);"
    )
    for i in range(count):
        conn.execute(
            "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (f"t_{i:04d}", f"Task {i}", "private body must not leave Hermes", "todo", i, 100 + i, None,
             "project-alpha" if i == 0 else None, "local-only"),
        )
    if count >= 2:
        conn.execute("INSERT INTO task_links VALUES ('t_0000', 't_0001')")
    conn.commit()
    return conn


def test_snapshot_is_allowlisted_and_groups_explicit_unassigned_tasks(tmp_path):
    conn = _db(tmp_path / "kanban.db")
    try:
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    assert snapshot["schema_version"] == 1
    assert snapshot["generated_at"] == 1234
    assert snapshot["truncated"] is False
    tasks = {task["id"]: task for task in snapshot["tasks"]}
    assert tasks["t_0000"]["project_id"] == "project-alpha"
    assert tasks["t_0001"]["project_id"] is None
    assert tasks["t_0000"]["children"] == ["t_0001"]
    assert tasks["t_0001"]["parents"] == ["t_0000"]
    assert "body" not in tasks["t_0000"]
    assert "private body" not in repr(snapshot)
    assert all(set(task) == {
        "id", "title", "status", "priority", "created_at", "completed_at", "project_id",
        "parents", "children", "evidence",
    } for task in snapshot["tasks"])


def test_snapshot_caps_tasks_and_reports_truncation(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=MAX_TASKS + 2)
    try:
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    assert len(snapshot["tasks"]) == MAX_TASKS
    assert snapshot["truncated"] is True


def test_snapshot_batches_graph_queries_under_low_sqlite_variable_limit(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=5)
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 17)
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    tasks = {task["id"]: task for task in snapshot["tasks"]}
    assert tasks["t_0000"]["children"] == ["t_0001"]
    assert tasks["t_0001"]["parents"] == ["t_0000"]


def test_snapshot_refuses_pathological_relation_batch_count(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=65)
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 17)
        with pytest.raises(sqlite3.OperationalError, match="batch limit"):
            build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()


def test_snapshot_tolerates_malformed_evidence_class_types(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=1)
    conn.execute(
        "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
        ("t_0000", "pr_acceptance", '{"pr_url":"https://github.com/o/r/pull/1","classification":[],"checks":[{"name":"ci","classification":{}}]}', 100),
    )
    conn.commit()
    try:
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    evidence = snapshot["tasks"][0]["evidence"]
    assert evidence["state"] == "unknown"
    assert evidence["checks"] == [{"name": "ci", "classification": "unknown"}]


def test_readonly_connection_refuses_missing_database_without_creating_it(tmp_path):
    path = tmp_path / "missing.db"

    with pytest.raises((FileNotFoundError, PermissionError)):
        connect_readonly(path)

    assert not path.exists()


def test_readonly_connection_is_query_only_and_preserves_database_and_wal(tmp_path):
    path = tmp_path / "kanban.db"
    writer = _db(path)
    try:
        assert Path(f"{path}-wal").exists()
        assert Path(f"{path}-shm").exists()
        sidecars_before = {item.name for item in tmp_path.iterdir() if item.name.endswith(("-wal", "-shm"))}
        before = {
            item.name: hashlib.sha256(item.read_bytes()).hexdigest()
            for item in (path, Path(f"{path}-wal"))
        }

        reader = connect_readonly(path)
        try:
            assert reader.execute("PRAGMA query_only").fetchone()[0] == 1
            assert reader.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 2
            with pytest.raises(sqlite3.OperationalError):
                reader.execute("UPDATE tasks SET status='done'")
        finally:
            reader.close()

        after = {
            item.name: hashlib.sha256(item.read_bytes()).hexdigest()
            for item in (path, Path(f"{path}-wal"))
        }
        assert after == before
        assert {item.name for item in tmp_path.iterdir() if item.name.endswith(("-wal", "-shm"))} == sidecars_before
    finally:
        writer.close()


def test_feed_route_requires_exact_private_peer_and_ignores_forwarded_ip(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setenv("KANBAN_PORTAL_READER_IP", PORTAL_IP)
    monkeypatch.setattr("hermes_cli.kanban_portal_feed.read_snapshot", lambda: {
        "schema_version": 1, "generated_at": 1234, "truncated": False, "tasks": [],
    })

    with TestClient(app, client=(PORTAL_IP, 50000)) as client:
        assert client.get("/api/kanban-portal/feed").status_code == 200
        assert client.post("/api/kanban-portal/feed").status_code == 405

    with TestClient(app, client=("172.17.4.9", 50000)) as client:
        response = client.get("/api/kanban-portal/feed", headers={"X-Forwarded-For": PORTAL_IP})
        assert response.status_code == 403


def test_feed_route_is_mounted_on_the_production_app_with_only_exact_path_public(monkeypatch):
    from hermes_cli.web_server import app

    monkeypatch.setenv("KANBAN_PORTAL_READER_IP", PORTAL_IP)
    monkeypatch.setattr("hermes_cli.kanban_portal_feed.read_snapshot", lambda: {
        "schema_version": 1, "generated_at": 1234, "truncated": False, "tasks": [],
    })

    with TestClient(app, client=(PORTAL_IP, 50000)) as client:
        response = client.get("/api/kanban-portal/feed")
        assert response.status_code == 200
        assert response.json()["schema_version"] == 1
        assert client.get("/api/kanban-portal/feed/extra").status_code == 401
        assert client.get("/api/plugins/kanban/board").status_code == 401


@pytest.mark.parametrize("configured_ip", ["127.0.0.1", "8.8.8.8", "::1", "not-an-ip"])
def test_feed_route_rejects_reader_ip_outside_private_ipv4(monkeypatch, configured_ip):
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setenv("KANBAN_PORTAL_READER_IP", configured_ip)

    with TestClient(app, client=(configured_ip if configured_ip != "not-an-ip" else "172.17.10.3", 50000)) as client:
        assert client.get("/api/kanban-portal/feed").status_code == 503


def test_evidence_with_oversized_payload_is_not_exposed():
    payload = '{"pr_url":"https://github.com/o/r/pull/1","extra":"' + ("x" * (64 * 1024)) + '"}'
    assert _safe_evidence(payload, 1234) is None


def test_evidence_rejects_oversized_pr_url():
    evidence = _safe_evidence('{"pr_url":"https://github.com/' + ("a" * 600) + '/r/pull/1"}', 1234)
    assert evidence is None


def test_snapshot_normalizes_malformed_priority_and_task_timestamps(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=1)
    conn.execute("UPDATE tasks SET priority='urgent', created_at=999999999999999999999")
    conn.commit()
    try:
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    assert snapshot["tasks"][0]["priority"] == 0
    assert snapshot["tasks"][0]["created_at"] is None


def test_snapshot_rejects_out_of_range_generated_timestamp(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=1)
    try:
        with pytest.raises(ValueError, match="generated_at"):
            build_snapshot(conn, generated_at=999999999999999999999)
    finally:
        conn.close()


def test_snapshot_omits_task_ids_outside_portal_contract(tmp_path):
    conn = _db(tmp_path / "kanban.db", count=1)
    conn.execute("INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 ("x" * (MAX_TASK_ID_CHARS + 1), "Bad ID", "body", "todo", 0, 1, None, None, None))
    conn.commit()
    try:
        snapshot = build_snapshot(conn, generated_at=1234)
    finally:
        conn.close()

    assert [task["id"] for task in snapshot["tasks"]] == ["t_0000"]
    assert snapshot["truncated"] is True


def test_feed_path_is_an_exact_public_auth_exception_only():
    from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS

    assert "/api/kanban-portal/feed" in PUBLIC_API_PATHS
    assert "/api/kanban-portal/feed/extra" not in PUBLIC_API_PATHS
    assert "/api/plugins/kanban/board" not in PUBLIC_API_PATHS
