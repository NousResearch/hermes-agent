"""The SQLite live-work reads (the scale-to-zero durable-work probe's): through a read-only handle, a store without the
table answers None and gains no table, and neither read takes a write or the ledgers' 10 s lock wait."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_persistence_reader
from tests.persistence_sqlite.authority.test_coordination_delegations import dump
from tests.persistence_sqlite.authority.test_coordination_obligations import _record_patience

READS = {
    "session_turn_leases": lambda coord: coord.list_unexpired_turn_lease_holders(now=0.0),
    "async_delegations": lambda coord: coord.list_active_delegation_owners(),
}


@pytest.fixture
def path(tmp_path):
    db = tmp_path / "state.db"
    StoreHolder(db).close()
    return db


@pytest.mark.parametrize("table", sorted(READS))
def test_a_store_without_the_table_answers_none_and_gains_no_table(path, monkeypatch, table):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"DROP TABLE {table}")
        conn.commit()
    writes, reads = _record_patience(monkeypatch)
    with open_persistence_reader(path, patience_s=0.05) as store:
        assert READS[table](store.coordination) is None
    assert (writes, reads) == ([], [])
    assert table not in dump(path, (table,))


@pytest.mark.parametrize("table", sorted(READS))
def test_an_empty_table_answers_empty_on_the_handle_wait(path, monkeypatch, table):
    writes, reads = _record_patience(monkeypatch)
    with open_persistence_reader(path, patience_s=0.05) as store:
        assert READS[table](store.coordination) == ()
    assert (writes, reads) == ([], [])
