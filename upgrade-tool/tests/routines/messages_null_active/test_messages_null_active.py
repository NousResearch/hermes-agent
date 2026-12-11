"""Writable-open contract: messages-null-active."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_messages_null_active(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.executescript("create table messages(active); insert into messages values(null),(0),(1);")
    exercise()
    assert list(db.execute("select active from messages order by rowid")) == [(1,), (0,), (1,)]
