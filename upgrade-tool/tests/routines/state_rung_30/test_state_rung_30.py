"""Writable-open contract: state-rung-30."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_rung_30 import since_0_21_2 as rung
from hermes_upgrade.routines.state_version_advance import since_0_23_1 as advance


def test_state_rung_30(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.execute("insert into schema_version values(29)")
    db.executescript(
        "drop view messages_fts_trigram_src;create view messages_fts_trigram_src as select * from messages;"
    )
    assert rung.pending(db, state)
    rung.run(db, state)
    assert (
        "_delegate_from"
        in db.execute("select sql from sqlite_master where name='messages_fts_trigram_src'").fetchone()[0]
    )
    advance.run(db, state)
    assert not rung.pending(db, state)
    before = db.total_changes
    rung.run(db, state)
    advance.run(db, state)
    assert db.total_changes == before
