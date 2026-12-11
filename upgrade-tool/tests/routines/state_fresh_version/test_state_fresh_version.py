"""Writable-open contract: state-fresh-version."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_state_fresh_version(db: Connection, state: State, exercise: Callable[[], None], meta) -> None:
    db.execute("create table schema_version(version integer)")
    db.execute("insert into state_meta values('store_instance_id','kept')")
    exercise()
    assert db.execute("select version from schema_version").fetchall() == [(33,)]
    keys = dict(db.execute("select * from state_meta"))
    assert keys.pop("store_created_at_utc").endswith("+00:00")
    assert keys == {"store_instance_id": "kept", "message_uid_backfill": "1", "legacy_refusal_repair": "1"}
