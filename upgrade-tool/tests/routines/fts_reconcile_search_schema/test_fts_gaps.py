"""Capabilities are independent, and missing sync triggers are population evidence."""

from sqlite3 import Connection

import pytest

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema import since_0_21_4 as reconcile
from hermes_upgrade.routines.state_declared_schema.ddl import SCHEMA_SQL


@pytest.mark.parametrize("legacy", [True, False])
def test_trigger_gap(db: Connection, state: State, legacy: bool) -> None:
    db.executescript(SCHEMA_SQL)
    db.execute("insert into sessions(id,source,started_at) values('s','cli',0)")
    db.execute("insert into messages(session_id,role,content,timestamp) values('s','tool','example',0)")
    for table in (f.WORD, f.TRI):
        f.ensure(db, table, legacy)
    db.execute("drop trigger messages_fts_trigram_insert")
    reconcile.run_ensure(db, state)
    for table in (f.WORD, f.TRI):
        assert db.execute(f"select rowid from {table} where {table} match 'example'").fetchall() == (
            [(1,)] if legacy or table == f.WORD else []
        )
        assert sqlitex.view_exists(db, table + "_src") is not legacy
    assert not reconcile.pending(db, state)


def test_no_fts(db: Connection, state: State, search) -> None:
    state.extra.fts5 = False
    assert reconcile.pending(db, state)
    reconcile.run_detach(db, state)
    reconcile.run_ensure(db, state)
    assert not reconcile.pending(db, state)
    for table in (f.WORD, f.TRI):
        assert sqlitex.table_exists(db, table)
        assert all(not sqlitex.trigger_exists(db, t) for t in f.triggers(table))


def test_orphan(db: Connection, state: State, search) -> None:
    db.executescript(
        "drop table messages_fts;create table messages_fts_data(id integer primary key,block blob);"
    )
    reconcile.run_ensure(db, state)
    assert f.known(db, f.WORD)
    assert not reconcile.pending(db, state)
