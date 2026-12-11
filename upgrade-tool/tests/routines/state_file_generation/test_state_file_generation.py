"""Writable-open contract: state-file-generation."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_state_file_generation(db: Connection, state: State, exercise: Callable[[], None], meta) -> None:
    db.execute("insert into state_meta values('db_file_generation','80000000abcdef')")
    exercise()
    assert db.execute("pragma application_id").fetchone() == (1,)
    assert db.execute("select value from state_meta").fetchone() == ("80000000abcdef",)
