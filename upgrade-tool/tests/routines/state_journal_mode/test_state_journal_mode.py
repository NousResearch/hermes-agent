"""Writable-open contract: state-journal-mode."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_journal_mode.since_0_21_3 import safe


def test_state_journal_mode(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    assert db.execute("pragma journal_mode").fetchone() == ("delete",)
    state.extra.enable_wal = True
    exercise()
    assert db.execute("pragma journal_mode").fetchone() == ("wal",)
    assert safe((3, 50, 7)) and not safe((3, 51, 2))
