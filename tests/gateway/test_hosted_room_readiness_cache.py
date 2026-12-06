"""Readiness probes must not repeat on every hosted-room read.

Each room-list cycle opens a fresh connection and every verb runs the schema
step's ``ready`` check, which fans out to one PRAGMA per table plus index and
import-marker selects. The positive outcome is cached per file identity, so a
ready store probes once; negatives stay uncached and a replaced file re-probes.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

gateway_schema = pytest.importorskip("gateway.hosted_rooms")
persistence_schema = pytest.importorskip(
    "persistence.sqlite.gateway._hosted_rooms_schema"
)

MODULES = [gateway_schema, persistence_schema]


class CountingConn:
    """A connection wrapper that records every statement it executes."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.statements: list[str] = []

    def execute(self, sql, *args):
        self.statements.append(str(sql))
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


@pytest.fixture(params=[m.__name__ for m in MODULES])
def schema_module(request):
    return {
        "gateway.hosted_rooms": gateway_schema,
        "persistence.sqlite.gateway._hosted_rooms_schema": persistence_schema,
    }[request.param]


def _ready_db(path: Path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def test_ready_store_probes_once_then_serves_from_cache(tmp_path, schema_module):
    db_path = tmp_path / "shared-state.db"
    conn = _ready_db(db_path)
    schema_module._initialize_store(conn, db_path)
    conn.commit()
    assert schema_module._store_ready(conn, db_path) is True

    probe = CountingConn(conn)
    for _ in range(10):
        assert schema_module._store_ready(probe, db_path) is True  # type: ignore[arg-type]
    table_probes = [s for s in probe.statements if "table_info" in s.lower()]
    # Only the single DDL-generation check may repeat; the per-table PRAGMAs,
    # PK probe and index/marker selects must not.
    assert table_probes == [], f"ready store re-ran table probes: {table_probes!r}"
    assert len(probe.statements) <= 10, (
        f"ready store re-probed: {len(probe.statements)} statements"
    )
    conn.close()


def test_replaced_file_is_not_served_from_stale_cache(tmp_path, schema_module):
    db_path = tmp_path / "shared-state.db"
    conn = _ready_db(db_path)
    schema_module._initialize_store(conn, db_path)
    conn.commit()
    assert schema_module._store_ready(conn, db_path) is True
    conn.close()

    db_path.unlink()
    fresh = _ready_db(db_path)
    try:
        # Same path, new inode: the cached positive must not leak across.
        assert schema_module._store_ready(fresh, db_path) is False
    finally:
        fresh.close()


def test_unready_store_is_observed_until_migrated(tmp_path, schema_module):
    db_path = tmp_path / "shared-state.db"
    conn = _ready_db(db_path)
    try:
        assert schema_module._store_ready(conn, db_path) is False
        # Negatives are never cached: a concurrent migration is still observed.
        schema_module._initialize_store(conn, db_path)
        conn.commit()
        assert schema_module._store_ready(conn, db_path) is True
    finally:
        conn.close()


def test_in_place_ddl_invalidates_the_cache(tmp_path, schema_module):
    db_path = tmp_path / "shared-state.db"
    conn = _ready_db(db_path)
    try:
        schema_module._initialize_store(conn, db_path)
        conn.commit()
        assert schema_module._store_ready(conn, db_path) is True
        # Same file, same identity, schema moved behind: the drop must be seen.
        conn.execute("DROP INDEX idx_hosted_room_events_cursor")
        conn.commit()
        assert schema_module._store_ready(conn, db_path) is False
    finally:
        conn.close()
