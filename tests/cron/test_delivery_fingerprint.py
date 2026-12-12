"""Delivery rows keep an immutable content fingerprint across redaction."""

from __future__ import annotations

import hashlib
import sqlite3
from unittest.mock import Mock

import pytest


def _point_queue(monkeypatch, tmp_path):
    import cron.delivery_queue as queue

    monkeypatch.setattr(queue, "DELIVERY_DB", tmp_path / "deliveries.db")
    return queue


def test_terminal_redaction_keeps_fingerprint_and_drops_body(tmp_path, monkeypatch):
    queue = _point_queue(monkeypatch, tmp_path)
    body = "⚠ relay 可用性（relay-sh）\n第二行：详见 /tmp/x"
    queue.enqueue("exec-1", {"id": "job-1"}, body)

    queued = queue.get_status("exec-1")
    assert queued["job_id"] == "job-1"
    assert queued["content_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert queued["content_first_line"] == "⚠ relay 可用性（relay-sh）"
    assert queued["content_bytes"] == len(body.encode("utf-8"))

    assert queue.drain(Mock(return_value=None)) == 1
    done = queue.get_status("exec-1")

    # The redaction contract is unchanged ...
    assert done["content"] == ""
    assert done["job_json"] == "{}"
    # ... and the evidence survives it verbatim.
    assert done["job_id"] == "job-1"
    assert done["content_sha256"] == queued["content_sha256"]
    assert done["content_first_line"] == queued["content_first_line"]
    assert done["content_bytes"] == queued["content_bytes"]


def test_first_line_is_redacted_before_it_is_persisted(tmp_path, monkeypatch):
    queue = _point_queue(monkeypatch, tmp_path)
    body = "\n   \nAPI_KEY=supersecret1234567890 leaked\nsecond line"
    queue.enqueue("exec-secret", {"id": "job-secret"}, body)

    row = queue.get_status("exec-secret")
    assert "supersecret" not in (row["content_first_line"] or "")
    assert row["content_first_line"].startswith("API_KEY=***")
    # Hash/length still describe the exact queued body, not the redacted view.
    assert row["content_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert row["content_bytes"] == len(body.encode("utf-8"))


def test_first_line_is_capped_at_80_characters(tmp_path, monkeypatch):
    queue = _point_queue(monkeypatch, tmp_path)
    body = "x" * 200 + "\nnext"
    queue.enqueue("exec-long", {"id": "job-long"}, body)

    assert queue.get_status("exec-long")["content_first_line"] == "x" * 80


def test_retention_prune_keeps_fingerprints_on_surviving_rows(tmp_path, monkeypatch):
    queue = _point_queue(monkeypatch, tmp_path)
    monkeypatch.setattr(queue, "MAX_TERMINAL_DELIVERIES", 2, raising=False)
    for index in range(4):
        execution_id = f"exec-{index}"
        body = f"brief-{index}"
        queue.enqueue(execution_id, {"id": f"job-{index}"}, body)
        assert queue.claim_next()["execution_id"] == execution_id
        assert queue._finish(execution_id, error=None)

    survivors = [queue.get_status(f"exec-{i}") for i in range(2, 4)]
    for index, row in zip((2, 3), survivors):
        assert row is not None, "retention tombstone must answer for pruned rows"
        assert row["job_id"] == f"job-{index}"
        assert row["content_sha256"] == hashlib.sha256(
            f"brief-{index}".encode()
        ).hexdigest()
        assert row["content_first_line"] == f"brief-{index}"
        assert row["content_bytes"] == len(f"brief-{index}".encode())
        assert row["content"] == ""
        assert row["job_json"] == "{}"


def test_old_and_new_delivery_rows_coexist(tmp_path, monkeypatch):
    """A row written before the columns existed keeps NULLs; it is not invented."""
    queue = _point_queue(monkeypatch, tmp_path)
    path = tmp_path / "deliveries.db"
    raw = sqlite3.connect(path)
    raw.execute(
        """CREATE TABLE deliveries (
             execution_id TEXT PRIMARY KEY,
             job_json TEXT NOT NULL,
             content TEXT NOT NULL,
             for_failure INTEGER NOT NULL DEFAULT 0,
             status TEXT NOT NULL CHECK(status IN
               ('pending','delivering','delivered','failed','unknown','suppressed')),
             owner_process_id TEXT, owner_pid INTEGER, owner_started_at INTEGER,
             created_at TEXT NOT NULL, finished_at TEXT, error TEXT)"""
    )
    raw.execute(
        "INSERT INTO deliveries (execution_id, job_json, content, status, created_at)"
        " VALUES ('legacy', '{}', '', 'delivered', '2026-12-01T00:00:00+08:00')"
    )
    raw.commit()
    raw.close()

    queue.enqueue("exec-new", {"id": "job-new"}, "brief")
    columns = {
        row[1]
        for row in sqlite3.connect(path).execute("PRAGMA table_info(deliveries)")
    }
    assert {"job_id", "content_sha256", "content_first_line", "content_bytes"} <= columns

    legacy = sqlite3.connect(path).execute(
        "SELECT job_id, content_sha256, content_first_line, content_bytes"
        " FROM deliveries WHERE execution_id='legacy'"
    ).fetchone()
    assert legacy == (None, None, None, None)
    assert queue.get_status("exec-new")["job_id"] == "job-new"


def test_fingerprint_index_exists(tmp_path, monkeypatch):
    queue = _point_queue(monkeypatch, tmp_path)
    queue.enqueue("exec-1", {"id": "job-1"}, "brief")
    names = {
        row[1]
        for row in sqlite3.connect(tmp_path / "deliveries.db").execute(
            "PRAGMA index_list(deliveries)"
        )
    }
    assert "idx_deliveries_job_created" in names


def test_upgrade_from_pre_suppressed_schema_keeps_rows_and_adds_columns(
    tmp_path, monkeypatch
):
    """An old profile DB (no 'suppressed' disposition) upgrades in one open."""
    queue = _point_queue(monkeypatch, tmp_path)
    path = tmp_path / "deliveries.db"
    raw = sqlite3.connect(path)
    raw.execute(
        """CREATE TABLE deliveries (
             execution_id TEXT PRIMARY KEY,
             job_json TEXT NOT NULL,
             content TEXT NOT NULL,
             for_failure INTEGER NOT NULL DEFAULT 0,
             status TEXT NOT NULL CHECK(status IN
               ('pending','delivering','delivered','failed','unknown')),
             owner_process_id TEXT, owner_pid INTEGER, owner_started_at INTEGER,
             created_at TEXT NOT NULL, finished_at TEXT, error TEXT)"""
    )
    raw.execute(
        "INSERT INTO deliveries (execution_id, job_json, content, status, created_at)"
        " VALUES ('legacy', '{}', '', 'delivered', '2026-12-01T00:00:00+08:00')"
    )
    raw.commit()
    raw.close()

    assert queue.get_status("legacy")["status"] == "delivered"
    columns = {
        row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(deliveries)")
    }
    assert {"job_id", "content_sha256", "content_first_line", "content_bytes"} <= columns
    sql = sqlite3.connect(path).execute(
        "SELECT sql FROM sqlite_master WHERE name='deliveries'"
    ).fetchone()[0]
    assert "'suppressed'" in sql
    queue.enqueue("exec-new", {"id": "job-new"}, "brief")
    queue.drain(Mock(return_value=None))
    assert queue.get_status("exec-new")["status"] == "delivered"
