"""Writable-open contract: messages-uid-backfill."""

from collections.abc import Callable
from sqlite3 import Connection

import pytest

from hermes_upgrade.passes.api import StopMember
from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.messages_uid_backfill import since_0_22_3 as uid


def test_invalid_cursor(db: Connection, state: State, meta) -> None:
    db.execute("create table messages(message_uid)")
    db.execute("insert into state_meta values('message_uid_backfill_id','bad')")
    with pytest.raises(StopMember):
        uid.run(db, state)
    assert state.held
    assert dict(db.execute("select * from state_meta")) == {uid.CURSOR: "bad"}
    db.execute("insert into state_meta values('message_uid_backfill','0')")
    assert not uid.pending(db, state)


def test_messages_uid_backfill(db: Connection, state: State, exercise: Callable[[], None], meta) -> None:
    db.executescript("""create table messages(id text,message_uid text);
    insert into messages(rowid,id,message_uid) values(1,'z','kept'),(2,'a',null),(5000,'b',null);
    insert into state_meta values('message_uid_backfill_id','1');""")
    exercise()
    kept, a, b = [row[0] for row in db.execute("select message_uid from messages order by rowid")]
    assert kept == "kept" and len(bytes.fromhex(a)) == len(bytes.fromhex(b)) == 16 and a != b
    assert dict(db.execute("select * from state_meta")) == {"message_uid_backfill": "1"}
