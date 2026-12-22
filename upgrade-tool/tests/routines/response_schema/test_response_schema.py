import sqlite3
from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.responses_open_memory import Memory, ResponseOpen
from hermes_upgrade.routines.response_schema import VARIANTS


def test_adds_nullable_fields_without_rebuilding_keys(db):
    db.executescript("""
       CREATE TABLE response_keys(request_key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                                  created_at INTEGER NOT NULL, extra TEXT);
       INSERT INTO response_keys VALUES ('k','f',1,'preserved');
    """)
    state = PassState(
        '1.0.2', Mock(spec=HomeView), 'response_store.db', Memory(True, False, False),
        Mock(spec=StepContext), Machine.current(),
    )
    variant = VARIANTS[-1]
    assert variant.run is not None and callable(variant.pending)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute('SELECT * FROM response_keys').fetchall() == [
        ('k', 'f', 1, 'preserved', None, None, None),
    ]
    assert not variant.pending(db, state)


def test_refused_wal_is_not_unsettled_schema_work(db):
    class RefusedWAL:
        def execute(self, sql, *args):
            if sql == "PRAGMA journal_mode=WAL":
                raise sqlite3.OperationalError("locking protocol")
            return db.execute(sql, *args)

    state = PassState(
        '1.0.2', Mock(spec=HomeView), 'response_store.db', Memory(True, True, False),
        Mock(spec=StepContext), Machine.current(), invocation=ResponseOpen(),
    )
    variant = VARIANTS[-1]
    assert variant.run is not None and callable(variant.pending)
    store = RefusedWAL()
    assert variant.pending(store, state)
    variant.run(store, state)
    assert not variant.pending(store, state)
    assert not state.held
