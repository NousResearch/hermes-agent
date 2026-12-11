"""One independent store per case. Exercise the registered phases, not package internals."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.state_open import VARIANTS
from hermes_upgrade.passes.state_open_memory import Memory, State
from hermes_upgrade.routines.fts_reconcile_search_schema import layout
from hermes_upgrade.routines.state_declared_schema.ddl import SCHEMA_SQL


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(tmp_path / "case.db", isolation_level=None)) as connection:
        yield connection


@pytest.fixture
def state() -> State:
    return PassState("0.23.1", Mock(spec=HomeView), "state.db", Memory(None), Mock(spec=StepContext))


@pytest.fixture
def meta(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT)")


@pytest.fixture
def search(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA_SQL)
    db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
    for table in (layout.WORD, layout.TRI):
        layout.ensure(db, table, False)


@pytest.fixture
def exercise(request: pytest.FixtureRequest, db: sqlite3.Connection, state: State):
    variant = next(v for v in VARIANTS if v.routine == request.path.parent.name.replace("_", "-"))

    def run() -> None:
        for action in (variant.run,) if variant.run else variant.phases.values():
            action(db, state)

    def check() -> None:
        assert variant.pending(db, state)
        run()
        assert not variant.pending(db, state)
        before = db.total_changes, db.execute("pragma schema_version").fetchone()
        run()
        assert before == (db.total_changes, db.execute("pragma schema_version").fetchone())

    return check
