"""Writable-open contract: fts-retire-cjk."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_fts_retire_cjk(db: Connection, state: State, exercise: Callable[[], None], meta) -> None:
    db.executescript("""CREATE TABLE messages_fts_cjk_data(id INTEGER PRIMARY KEY, block BLOB);
    CREATE TABLE messages_fts_cjk_docsize(id INTEGER PRIMARY KEY, sz BLOB);
    CREATE TABLE messages_fts_cjk_idx(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID;
    CREATE TABLE messages_fts_cjk_config(k PRIMARY KEY, v) WITHOUT ROWID;
    INSERT INTO messages_fts_cjk_data VALUES(1, X'1234');
    insert into state_meta values('fts_cjk_stale','1');""")
    exercise()
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    assert db.execute(
        "select count(*) from sqlite_master where name glob 'fts_v22_trash_messages_fts_cjk_*'"
    ).fetchone() == (4,)
    assert db.execute("select * from fts_v22_trash_messages_fts_cjk_data").fetchall() == [(1, b"\x12\x34")]
    assert not db.execute("select * from state_meta").fetchall()
