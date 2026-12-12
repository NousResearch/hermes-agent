import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.acp_cwd_memory import Memory
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.sessions_acp_cwd import VARIANTS


def test_promotes_only_stored_acp_values_with_sqlite_affinity(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, cwd TEXT, model_config TEXT)")
    rows = [
        ("a", "acp", None, '{"cwd":"relative-or-gone"}'),
        ("b", "acp", "", '{"cwd":false}'),
        ("c", "acp", " ", '{"cwd":"/ignored"}'),
        ("d", "cli", None, '{"cwd":"/ignored"}'),
        ("e", "acp", None, '{"cwd":[]}'),
        ("f", "acp", None, '{"cwd":""}'),
        ("g", "acp", None, 'invalid'),
        ("h", "acp", "", '{"cwd":null}'),
        ("i", "acp", None, '{}'),
        ("j", "acp", "/explicit", '{"cwd":"/ignored"}'),
        ("k", "acp", None, '{"cwd":" "}'),
    ]
    db.executemany("INSERT INTO sessions VALUES (?,?,?,?)", rows)
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    state = PassState("0.21.4", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                      Machine.current())
    assert variant.pending(db, state)
    variant.run(db, state)
    expected = {"a": "relative-or-gone", "b": "0", "e": "[]", "k": " "}
    assert db.execute("SELECT * FROM sessions ORDER BY id").fetchall() == [
        (sid, source, expected.get(sid, cwd), config) for sid, source, cwd, config in rows
    ]
    assert not variant.pending(db, state)
    before = db.total_changes
    variant.run(db, state)
    assert db.total_changes == before


def test_missing_or_unreconciled_table_has_no_owned_work(db: sqlite3.Connection) -> None:
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    state = PassState("1.0.2", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                      Machine.current())
    assert not variant.pending(db, state)
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model_config TEXT)")
    assert not variant.pending(db, state)


def test_compatibility_caller_suppresses_statement_failure_and_rolls_back(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, cwd TEXT, model_config TEXT);
        INSERT INTO sessions VALUES ('a', 'acp', NULL, '{"cwd":"/one"}');
        INSERT INTO sessions VALUES ('b', 'acp', NULL, '{"cwd":"/two"}');
        CREATE TRIGGER refused BEFORE UPDATE OF cwd ON sessions WHEN old.id='b' BEGIN
            SELECT RAISE(FAIL, 'refuse second update');
        END;
    """)
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    state = PassState(
        "0.21.4", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext), Machine.current(),
    )
    variant.run(db, state)
    assert db.execute("SELECT cwd FROM sessions ORDER BY id").fetchall() == [(None,), (None,)]
    assert variant.pending(db, state)


def test_where_does_not_extract_malformed_json(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE sessions (source TEXT, cwd TEXT, model_config TEXT)")
    db.execute("INSERT INTO sessions VALUES ('acp', NULL, 'invalid')")
    (variant,) = VARIANTS
    assert callable(variant.pending) and variant.run is not None
    state = PassState(
        "0.21.4", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext), Machine.current(),
    )
    try:
        assert not variant.pending(db, state)
    except sqlite3.OperationalError as exc:
        pytest.fail(f"The JSON validity guard allowed extraction: {exc}")
