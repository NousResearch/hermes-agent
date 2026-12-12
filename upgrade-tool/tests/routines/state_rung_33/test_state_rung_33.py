"""Writable-open contract: state-rung-33."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_rung_33 import since_0_23_1 as rung


def test_non_object(db: Connection, state: State) -> None:
    db.executescript("""create table schema_version(version);insert into schema_version values(32);
    create table sessions(id,source,parent_session_id,model_config,end_reason);
    insert into sessions values('a','subagent','p','[]',null),('b','subagent','q','{}',null);""")
    rung.run(db, state)
    assert not state.held
    assert dict(db.execute("select id,model_config from sessions")) == {
        "a": "[]",
        "b": '{"_delegate_from":"q"}',
    }


def test_state_rung_33(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.executescript("""create table schema_version(version);insert into schema_version values(32);
    create table sessions(id,source,parent_session_id,model_config,end_reason);
    insert into sessions values('p','subagent',null,null,'compression'),('child','subagent','p',null,null),
    ('bad','subagent','q','bad',null),('d','subagent','q',null,null);""")
    exercise()
    assert dict(db.execute("select id,model_config from sessions")) == {
        "p": None,
        "child": None,
        "bad": "bad",
        "d": '{"_delegate_from":"q"}',
    }
