"""Writable-open contract: fts-retire-cjk."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_fts_retire_cjk(db: Connection, state: State, exercise: Callable[[], None], meta) -> None:
    db.executescript("""create virtual table messages_fts_cjk using fts5(content);
    insert into state_meta values('fts_cjk_stale','1');""")
    exercise()
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    assert db.execute(
        "select count(*) from sqlite_master where name glob 'fts_v22_trash_messages_fts_cjk_*'"
    ).fetchone() == (5,)
    assert not db.execute("select * from state_meta").fetchall()
