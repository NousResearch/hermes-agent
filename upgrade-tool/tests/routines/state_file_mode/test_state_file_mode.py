"""Writable-open contract: state-file-mode."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_state_file_mode(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    state.extra.needs_mode = True
    exercise()
    state.home.chmod.assert_called_once_with("state.db", 0o600)
