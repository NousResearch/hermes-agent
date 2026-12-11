"""Writable-open contract: fts-align-word-source."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_reconcile_search_schema import layout


def test_fts_align_word_source(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.executescript("drop view messages_fts_src;create view messages_fts_src as select * from messages;")
    exercise()
    assert layout.stored(db, "messages_fts_src") == layout.VIEW
