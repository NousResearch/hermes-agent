"""Writable-open contract: state-title-unique."""

from sqlite3 import Connection, IntegrityError

import pytest

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_title_unique import since_0_21_6 as titles


def test_state_title_unique(db: Connection, state: State) -> None:
    db.execute("create table sessions(title)")
    assert titles.pending_attempt(db, state)
    titles.run_attempt(db, state)
    titles.run_retry(db, state)
    assert not titles.pending(db, state)
    db.execute("insert into sessions values(null),(null),('a')")
    with pytest.raises(IntegrityError):
        db.execute("insert into sessions values('a')")
