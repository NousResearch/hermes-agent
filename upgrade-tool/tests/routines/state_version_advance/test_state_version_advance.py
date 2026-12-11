"""Writable-open contract: state-version-advance."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_version_advance.since_0_23_1 import pending


def test_state_version_advance(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.executescript("create table schema_version(version);insert into schema_version values(32)")
    state.extra.fts5 = False
    assert not pending(db, state)
    state.extra.fts5 = True
    exercise()
    assert db.execute("select version from schema_version").fetchone() == (33,)
    db.execute("update schema_version set version=34")
    assert not pending(db, state)
