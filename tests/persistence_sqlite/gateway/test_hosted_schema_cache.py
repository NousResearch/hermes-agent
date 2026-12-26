"""Regression tests for hosted-room table_columns and driver schema-readiness caches (#173946)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from persistence.sqlite.gateway import _hosted_rooms_common as common
from persistence.sqlite.gateway import hosted_room_driver as driver


def _make_hosted_driver_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """CREATE TABLE hosted_rooms (
                room_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                members_json TEXT NOT NULL,
                authority_gateway_id TEXT NOT NULL,
                authority_epoch INTEGER NOT NULL DEFAULT 1,
                next_seq INTEGER NOT NULL DEFAULT 1,
                event_bytes INTEGER NOT NULL DEFAULT 0,
                revision INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                disbanded_at REAL
            )"""
        )
        driver._initialize_schema(conn)
        conn.commit()
    finally:
        conn.close()


def test_table_columns_cache_hits_and_invalidates_on_ddl_and_replace(tmp_path: Path) -> None:
    common.clear_table_columns_cache()
    db_path = tmp_path / "rooms.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, name TEXT)")
        conn.commit()

        cols1 = common.table_columns(conn, "sample")
        cols2 = common.table_columns(conn, "sample")
        assert cols1 == frozenset({"id", "name"})
        assert cols2 is cols1

        # ALTER TABLE bumps PRAGMA main.schema_version -> immediate invalidation.
        conn.execute("ALTER TABLE sample ADD COLUMN extra TEXT")
        conn.commit()
        cols3 = common.table_columns(conn, "sample")
        assert cols3 == frozenset({"id", "name", "extra"})
    finally:
        conn.close()

    # Replace file at the same path (different inode, potentially lower schema_version).
    replacement = tmp_path / "rooms_new.db"
    conn2 = sqlite3.connect(replacement)
    try:
        conn2.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, title TEXT)")
        conn2.commit()
    finally:
        conn2.close()
    os.replace(replacement, db_path)

    conn3 = sqlite3.connect(db_path)
    try:
        assert common.table_columns(conn3, "sample") == frozenset({"id", "title"})
    finally:
        conn3.close()


def test_table_columns_never_caches_in_memory_databases() -> None:
    common.clear_table_columns_cache()
    conn_a = sqlite3.connect(":memory:")
    conn_b = sqlite3.connect(":memory:")
    try:
        conn_a.execute("CREATE TABLE t (a INT)")
        conn_b.execute("CREATE TABLE t (b INT)")
        assert common.table_columns(conn_a, "t") == frozenset({"a"})
        assert common.table_columns(conn_b, "t") == frozenset({"b"})
    finally:
        conn_a.close()
        conn_b.close()


def test_driver_schema_ready_cache_hits_and_invalidates(tmp_path: Path, monkeypatch) -> None:
    driver.clear_driver_schema_cache()
    common.clear_table_columns_cache()
    db_path = tmp_path / "driver.db"
    _make_hosted_driver_db(db_path)

    calls = 0
    real_validate = driver._validate_schema

    def counting_validate(conn: sqlite3.Connection) -> None:
        nonlocal calls
        calls += 1
        real_validate(conn)

    monkeypatch.setattr(driver, "_validate_schema", counting_validate)

    conn = sqlite3.connect(db_path)
    try:
        assert driver._schema_ready(conn, db_path) is True
        assert driver._schema_ready(conn, db_path) is True
        assert calls == 1

        # Schema change invalidates cache and re-runs validation.
        conn.execute("DROP TABLE hosted_room_driver_tasks")
        conn.commit()
        assert driver._schema_ready(conn, db_path) is False
        assert calls == 1
    finally:
        conn.close()

    # Recreated file at same path re-validates automatically (different inode).
    db_path.unlink()
    _make_hosted_driver_db(db_path)
    calls = 0
    conn2 = sqlite3.connect(db_path)
    try:
        assert driver._schema_ready(conn2, db_path) is True
        assert calls == 1
    finally:
        conn2.close()
