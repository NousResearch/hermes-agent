"""Writable-open contract: fts-stamp-layout."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_stamp_layout.since_0_22_3 import pending


def test_fts_stamp_layout(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.execute("insert into state_meta values('fts_rebuild_high_water','4')")
    assert not pending(db, state)
    db.execute("delete from state_meta")
    exercise()
    assert dict(db.execute("select * from state_meta")) == {"fts_storage_version": "3"}
    db.execute("update state_meta set value='4'")
    assert not pending(db, state)
