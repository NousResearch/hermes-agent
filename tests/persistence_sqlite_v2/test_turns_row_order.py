"""Row order of the unordered reads of ``turns`` and ``receipts`` whose callers keep the order they read.

On a WITHOUT ROWID table an unordered read comes back in key order; on a rowid table it follows the rowid (write
order), and ``INSERT OR REPLACE`` moves a row to the end. The three reads below hand their rows to a caller that keeps
the order (``compact_settled_results`` persists its ``edge`` list in row order, ``settled_media`` returns a list, and
``retired_identity`` takes the first row), so each states the key order it returned on the WITHOUT ROWID form. Each
test writes its rows in an order other than the key's, so it fails on a rowid table without the ORDER BY.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.authority import _admissions_reads, _admissions_writes  # declares the statements
from persistence.sqlite_v2.ddl.state import TURN_TYPED, turn_typed
from persistence.sqlite_v2.housekeeping import maintenance  # declares the statements

_IDS = ("t-b", "t-c", "t-a")             # written in this order: neither ascending nor descending


@pytest.fixture()
def state(tmp_path: Path):
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)) as conn:
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES ('s1', 'uid:1', 'cli', 1)")
        yield conn


def _turn(conn: sqlite3.Connection, tid: str, ordinal: int, payload: dict) -> None:
    # settled in an order that is neither the write order nor the id order (t-c, t-a, t-b), so a read through the
    # settled index without the ORDER BY differs from id order too
    settled = {"t-c": 1.0, "t-a": 2.0, "t-b": 3.0}[tid]
    conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
                 "payload_json, payload_digest, admitted_at, settled_at, result_text, "
                 f"{', '.join(TURN_TYPED)}) "
                 "VALUES (?, 's1', ?, 'uid:1', ?, 'queue', 'terminal', 'completed', ?, '', ?, ?, 'ok', ?, ?, ?, ?, ?, ?)",
                 (tid, ordinal, f"rq-{tid}", json.dumps(payload), float(ordinal), settled, *turn_typed(payload)))


def test_the_settled_sweep_reads_in_id_order(state: sqlite3.Connection):
    for ordinal, tid in enumerate(_IDS, 1):
        _turn(state, tid, ordinal, {})
    sql = sql_registry.get("maintenance.settled").sql
    assert [r[0] for r in state.execute(sql, (0.0, "steering"))] == sorted(_IDS)


def test_the_settled_media_read_returns_in_id_order(state: sqlite3.Connection):
    for ordinal, tid in enumerate(_IDS, 1):
        _turn(state, tid, ordinal, {"attachments_v1": {"media": [{"path": tid}]}})
    sql = sql_registry.get("admissions.media.settled").sql
    assert [json.loads(r[0])[0][0]["path"] for r in state.execute(sql)] == sorted(_IDS)


def test_a_duplicated_retired_identity_reads_its_first_tombstone_by_key(state: sqlite3.Connection):
    # Two tombstones of one identity (a store migrated from two legacy segments can hold them), the later key first.
    for tid, digest in (("t-z", "dz"), ("t-a", "da")):
        state.execute("INSERT INTO receipts(key, kind, principal_id, session_id, request_id, digest, result_json, "
                      "created_at) VALUES (?, 'turn_tombstone', 'uid:1', 's1', 'rq', ?, '{}', 1)",
                      (f"turn_tombstone:{tid}", digest))
    sql = sql_registry.get("admissions.retired.identity").sql
    assert [r[0] for r in state.execute(sql, ("s1", "uid:1", "rq"))] == ["t-a", "t-z"]


@pytest.mark.parametrize("name, tail", [("maintenance.settled", "ORDER BY id"),
                                        ("admissions.media.settled", "ORDER BY id"),
                                        ("admissions.retired.identity", "ORDER BY key")])
def test_each_read_states_its_order(name: str, tail: str):
    assert " ".join(sql_registry.get(name).sql.split()).endswith(tail)
