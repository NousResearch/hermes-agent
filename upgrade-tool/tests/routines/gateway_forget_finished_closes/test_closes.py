import json
import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.gateway_forget_finished_closes import ROUTINE, VARIANTS

(VARIANT,) = VARIANTS
CLOSE = "gateway.viewer_close.v1:"
POLICY = "gateway.local_policy.v1:"


def _state(served: bool = True) -> PassState:
    return PassState("1.0.2", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                     Machine.current(), invocation=Boot(served, "default", "/abs/home"))


def _seed(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, ended_at REAL, end_reason TEXT);
        CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE session_admissions(target_session_id TEXT, status TEXT);
        CREATE TABLE worker_executions(session_id TEXT, status TEXT);
        INSERT INTO sessions VALUES ('T', 2, 'agent_close'), ('open', NULL, NULL);
        INSERT INTO state_meta VALUES ('gateway.viewer_close.v1:O', '{"op":"1","reason":"tui_close"}');
        INSERT INTO state_meta VALUES ('gateway.viewer_close.v1:lone', '{"op":"2"}');
        INSERT INTO state_meta VALUES ('gateway.local_policy.v1:open', '{"entry":{"session_id":"open"}}');
        INSERT INTO state_meta VALUES ('gateway.viewer_close.v1:open', '{"op":"3"}');
    """)
    receipt = json.dumps({"entry": {"session_id": "T"}})
    db.execute("INSERT INTO state_meta VALUES (?,?)", (POLICY + "O", receipt))


def test_slot() -> None:
    assert (ROUTINE, VARIANT.since) == ("gateway-forget-finished-closes", "0.23.6")


@pytest.mark.parametrize("sql", [
    "SELECT 1", "UPDATE sessions SET end_reason=NULL WHERE id='T'",
    "INSERT INTO session_admissions VALUES ('O','terminal'), ('T','queued'), ('other','started')",
    "INSERT INTO worker_executions VALUES ('O','terminal'), ('other','running')",
])
def test_a_finished_close_is_dropped_and_nothing_else(db: sqlite3.Connection, sql: str) -> None:
    # v0.23.6:persistence/sqlite/authority/_runtime_ends.py:102-126.
    # An admission counts by the logical id only.
    _seed(db)
    db.execute(sql)
    kept = db.execute("SELECT * FROM state_meta WHERE key != ? ORDER BY key", (CLOSE + "O",)).fetchall()
    sessions = db.execute("SELECT * FROM sessions").fetchall()
    state = _state()
    assert VARIANT.pending(db, state)
    count = db.total_changes
    with sqlitex.transaction(db):
        VARIANT.run(db, state)
    assert db.total_changes == count + 1
    assert db.execute("SELECT * FROM state_meta ORDER BY key").fetchall() == kept
    assert db.execute("SELECT * FROM sessions").fetchall() == sessions
    assert not VARIANT.pending(db, state)


@pytest.mark.parametrize("sql", [
    "UPDATE sessions SET ended_at=NULL WHERE id='T'",
    "UPDATE sessions SET end_reason='compression' WHERE id='T'",
    "DELETE FROM sessions WHERE id='T'", "DELETE FROM state_meta WHERE key='gateway.local_policy.v1:O'",
    "UPDATE state_meta SET value='bad' WHERE key='gateway.local_policy.v1:O'",
    *(f"INSERT INTO session_admissions VALUES ('O','{s}')" for s in ("queued", "started", "unknown")),
    *(f"INSERT INTO worker_executions VALUES ('{sid}','{s}')"
      for sid in ("O", "T") for s in ("registered", "running", "unknown")),
    "DROP TABLE worker_executions", "DROP TABLE session_admissions", "DROP TABLE sessions",
    "DROP TABLE state_meta",
])
def test_an_unfinished_close_stays(db: sqlite3.Connection, sql: str) -> None:
    _seed(db)
    db.execute(sql)
    image = db.serialize()
    assert not VARIANT.pending(db, _state())
    VARIANT.run(db, _state())
    assert db.serialize() == image


def test_no_represented_start_drops_nothing(db: sqlite3.Connection) -> None:
    _seed(db)
    image = db.serialize()
    assert not VARIANT.pending(db, _state(False))
    VARIANT.run(db, _state(False))
    assert db.serialize() == image


def test_refused_delete_stops_the_member(db: sqlite3.Connection) -> None:
    _seed(db)
    db.execute("CREATE TRIGGER refused BEFORE DELETE ON state_meta BEGIN SELECT RAISE(ABORT, 'private'); END")
    image = db.serialize()
    state = _state()
    with pytest.raises(StopMember):
        VARIANT.run(db, state)
    assert db.serialize() == image
    state.ctx.owe.assert_called_once_with("damaged", "owner-boot: Could not drop the finished viewer closes.")
