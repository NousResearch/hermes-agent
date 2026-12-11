"""Writable-open contract: fts-finish-rebuild."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_finish_rebuild import since_0_22_6 as finish


def test_stalled_frontier(db: Connection, state: State, search) -> None:
    db.execute("insert into state_meta values('fts_rebuild_high_water','5000')")
    finish.run(db, state)
    assert dict(db.execute("select * from state_meta")) == {"fts_rebuild_high_water": "5000"}
    state.ctx.owe.assert_called_once()
    db.execute("update state_meta set value='0'")
    finish.run(db, state)
    assert not finish.pending(db, state)


def test_fts_finish_rebuild(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.executescript("""
    insert into state_meta values('fts_rebuild_high_water','501'),('fts_rebuild_progress','0');
    with recursive ids(i) as (values(1) union all select i+1 from ids where i<502)
    insert into messages(id,session_id,role,content,timestamp) select i,'s','user','example',0 from ids;""")
    exercise()
    assert not db.execute("select * from state_meta").fetchall()
    for table in ("messages_fts", "messages_fts_trigram"):
        assert db.execute(f"select count(*) from {table} where {table} match 'example'").fetchone() == (502,)
