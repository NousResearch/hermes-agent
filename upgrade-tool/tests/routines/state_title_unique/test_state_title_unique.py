"""Writable-open contract: state-title-unique."""

from collections.abc import Callable
from sqlite3 import Connection, IntegrityError

import pytest

from hermes_upgrade.passes.state_open_memory import State


def test_state_title_unique(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.execute("create table sessions(title)")
    exercise()
    db.execute("insert into sessions values(null),(null),('a')")
    with pytest.raises(IntegrityError):
        db.execute("insert into sessions values('a')")
