"""The shape of ``turns`` and ``receipts``: rowid tables keyed by a declared ``TEXT PRIMARY KEY NOT NULL``, the large
columns last, every other column, constraint and index as before.

The foreign keys into ``turns`` (``messages``, ``usage``, ``runs``, ``deliveries``) resolve to the declared key, which
SQLite backs with the key's autoindex on a rowid table.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2._holder import StoreHolder

TURNS = ["id", "session_id", "ordinal", "principal_id", "request_id", "intent", "status", "outcome", "payload_digest",
         "owner_epoch", "generation", "result_sha256", "admitted_at", "settled_at", "transcript_mark", "started_at",
         "p_platform", "p_no_automation", "p_api_media_type", "p_api_history_type", "p_att_media_type", "p_native_media_type", "payload_json",
         "result_text"]
RECEIPTS = ["key", "kind", "principal_id", "session_id", "request_id", "digest", "expiring", "created_at",
            "r_session_id", "r_lineage", "r_target", "r_route", "r_operation", "r_status", "r_revision", "r_branched",
            "result_json"]


@pytest.fixture()
def conn(tmp_path: Path):
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)) as c:
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        yield c


@pytest.mark.parametrize("table, key, columns", [("turns", "id", TURNS), ("receipts", "key", RECEIPTS)])
def test_each_table_is_a_rowid_table_keyed_by_its_text_key(conn: sqlite3.Connection, table: str, key: str,
                                                           columns: list[str]):
    info = conn.execute(f"PRAGMA table_xinfo({table})").fetchall()
    assert [row[1] for row in info] == columns                          # large columns last
    assert [(row[1], row[2], row[3], row[5]) for row in info if row[5]] == [(key, "TEXT", 1, 1)]
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
    assert "WITHOUT ROWID" not in sql.upper() and sql.rstrip().endswith("STRICT")
    pk = [row for row in conn.execute(f"PRAGMA index_list({table})") if row[3] == "pk"]
    assert [(row[1], row[2]) for row in pk] == [(f"sqlite_autoindex_{table}_1", 1)]
    conn.execute(f"SELECT rowid FROM {table}").fetchall()


def test_the_indexes_are_the_declared_ones(conn: sqlite3.Connection):
    names = {row[0]: row[1] for row in conn.execute(
        "SELECT name, tbl_name FROM sqlite_master WHERE type = 'index' AND tbl_name IN ('turns', 'receipts')")}
    assert names == {
        "sqlite_autoindex_turns_1": "turns", "sqlite_autoindex_turns_2": "turns", "sqlite_autoindex_turns_3": "turns",
        "p1_turns_live_cover": "turns", "turns_principal_request": "turns", "turns_webhook_chat": "turns",
        "sc3_settled_cover": "turns", "sc3_steers_narrow": "turns", "turns_api_media": "turns", "turns_media_settled": "turns",
        "sqlite_autoindex_receipts_1": "receipts", "receipts_session": "receipts", "receipts_expiring": "receipts",
        "p1_receipts_key": "receipts", "receipts_create_cover": "receipts", "receipts_create_target": "receipts",
        "receipts_mutation_ops": "receipts"}
    unique = {row[1]: [c[2] for c in conn.execute(f"PRAGMA index_info({row[1]})")]
              for row in conn.execute("PRAGMA index_list(turns)") if row[3] == "u"}
    assert unique == {"sqlite_autoindex_turns_2": ["principal_id", "session_id", "request_id"],
                      "sqlite_autoindex_turns_3": ["session_id", "ordinal"]}


def test_a_null_key_is_refused(conn: sqlite3.Connection):
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                 "VALUES ('s1', 'uid:1', 'cli', 1)")
    with pytest.raises(sqlite3.IntegrityError, match="NOT NULL"):
        conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, "
                     "payload_json, payload_digest, admitted_at) VALUES (NULL, 's1', 1, 'p', 'r', 'queue', 'queued', "
                     "'{}', '', 1)")
    with pytest.raises(sqlite3.IntegrityError, match="NOT NULL"):
        conn.execute("INSERT INTO receipts(key, kind, created_at) VALUES (NULL, 'create', 1)")


def test_the_foreign_keys_into_turns_resolve_to_its_key(conn: sqlite3.Connection):
    children = {row[0]: row[1] for row in conn.execute(
        "SELECT m.name, f.\"to\" FROM sqlite_master m CROSS JOIN pragma_foreign_key_list(m.name) f "
        "WHERE m.type = 'table' AND f.\"table\" = 'turns'")}
    assert children == {"messages": "id", "usage": "id", "runs": "id", "deliveries": "id"}
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                 "VALUES ('s1', 'uid:1', 'cli', 1)")
    conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
                 "payload_digest, admitted_at) VALUES ('t1', 's1', 1, 'p', 'r', 'queue', 'queued', '{}', '', 1)")
    conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at, turn_id) "
                 "VALUES ('s1', 1, 'message', 'user', 1, 't1')")
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at, turn_id) "
                     "VALUES ('s1', 2, 'message', 'user', 1, 'no-such-turn')")


def test_the_settled_index_holds_settled_turns_with_a_result(conn: sqlite3.Connection):
    sql = " ".join(conn.execute("SELECT sql FROM sqlite_master WHERE name = 'sc3_settled_cover'").fetchone()[0].split())
    assert sql == ("CREATE INDEX sc3_settled_cover ON turns(settled_at, outcome, result_text IS NOT NULL, status, id) "
                   "WHERE status = 'terminal' AND result_text IS NOT NULL")
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                 "VALUES ('s1', 'uid:1', 'cli', 1)")
    for ordinal, (status, settled, result) in enumerate(
            [("queued", None, None), ("terminal", 5.0, "r"), ("terminal", 6.0, None)], 1):
        conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
                     "payload_json, payload_digest, admitted_at, settled_at, result_text) "
                     "VALUES (?, 's1', ?, 'p', ?, 'queue', ?, ?, '{}', '', 1, ?, ?)",
                     (f"t{ordinal}", ordinal, f"r{ordinal}", status, "completed" if settled else None, settled, result))
    held = conn.execute("SELECT id FROM turns INDEXED BY sc3_settled_cover "
                        "WHERE status = 'terminal' AND result_text IS NOT NULL AND settled_at >= 0").fetchall()
    assert held == [("t2",)]


def test_the_steers_index_holds_in_flight_steers_only(conn: sqlite3.Connection):
    sql = " ".join(conn.execute("SELECT sql FROM sqlite_master WHERE name = 'sc3_steers_narrow'").fetchone()[0].split())
    assert sql == ("CREATE INDEX sc3_steers_narrow ON turns(outcome, owner_epoch) "
                   "WHERE status = 'terminal' AND outcome = 'steering'")
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                 "VALUES ('s1', 'uid:1', 'cli', 1)")
    for ordinal, outcome in enumerate(["steering", "completed", "steering"], 1):
        conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
                     "owner_epoch, generation, payload_json, payload_digest, admitted_at, settled_at) "
                     "VALUES (?, 's1', ?, 'p', ?, 'steer', 'terminal', ?, ?, 1, '{}', '', 1, 2)",
                     (f"t{ordinal}", ordinal, f"r{ordinal}", outcome, ordinal))
    held = conn.execute("SELECT id FROM turns INDEXED BY sc3_steers_narrow "
                        "WHERE status = 'terminal' AND outcome = 'steering' ORDER BY id").fetchall()
    assert held == [("t1",), ("t3",)]
