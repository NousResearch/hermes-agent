"""Writable-open contract: routing-heal-primary-key."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.lib.sqlitex import primary_key
from hermes_upgrade.passes.state_open_memory import State


def test_routing_heal_primary_key(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.executescript("""create table gateway_routing(
    scope,session_key,entry_json,updated_at,primary key(session_key,scope));
    insert into gateway_routing values(null,'a','new',2),('','a','old',1);""")
    exercise()
    assert primary_key(db, "gateway_routing") == ("scope", "session_key")
    assert db.execute("select * from gateway_routing").fetchall() == [("", "a", "new", 2)]
