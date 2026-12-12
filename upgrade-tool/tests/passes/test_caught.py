"""A caught error ends its slot for this run; only work it leaves undone is reported."""

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from unittest.mock import Mock

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import acp_cwd, plan
from hermes_upgrade.passes.api import Group, Registry, Slot, Variant


def test_acp_caught_and_ended_with_independent_progress(tmp_path):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
            create table sessions(source, cwd, model_config);
            insert into sessions values ('acp', null, '{"cwd":"private bytes"}');
            create trigger refuse before update of cwd on sessions
                begin select raise(abort, 'private trigger message'); end;
            create table counter(value);
            insert into counter values (0);
        """)
    attempts = []

    @contextmanager
    def opener(ctx, member, write, machine):
        with acp_cwd.BINDING.open_work(ctx, member, write, machine) as (db, memory):
            if write:
                def trace(sql):
                    if sql.startswith("SAVEPOINT "):
                        attempts.append(1)

                db.set_trace_callback(trace)
            yield db, memory

    def pending(db, state):
        return db.execute("select value from counter").fetchone()[0] < 2

    def action(db, state):
        if pending(db, state):
            db.execute("update counter set value=value+1")

    target = "0.21.4"
    owner = "acp-cwd"
    slots = (*plan.PLANS[target][owner], Slot("count", None, target))
    binding = replace(acp_cwd.BINDING, open_work=opener, groups={
        target: (*acp_cwd.BINDING.groups[target], Group("count", "count", "atomic", "fixture")),
    })
    compiled = Registry({target: {owner: slots}}, plan.PASSES, {owner: binding}, (
        *acp_cwd.VARIANTS, Variant("count", target, pending, run=action),
    ))
    install = discover(tmp_path)
    result = run(install, [Migration("0.21.3", target, compiled.steps(target))],
                 reporter=Mock(spec=Reporter), evidence=detect(install))
    assert len(attempts) == 1
    assert [(o.kind, o.message) for o in result.owed] == [
        ("damaged", "acp-cwd: Left unconverted, as the release leaves it: sessions-acp-cwd (IntegrityError)"),
    ]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("select cwd from sessions").fetchone() == (None,)
        assert db.execute("select value from counter").fetchone() == (2,)


def test_caught_error_that_leaves_nothing_undone_is_not_reported(tmp_path):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
            create table sessions(source, cwd, model_config);
            create table counter(value);
            insert into counter values (0);
        """)

    def pending(db, state):
        return db.execute("select value from counter").fetchone()[0] < 1

    def action(db, state):
        with state.suppressed(sqlite3.OperationalError, source="t:fixture:1"):
            db.execute("select * from absent")
        db.execute("update counter set value=value+1")

    target = "0.21.4"
    owner = "acp-cwd"
    slots = (*plan.PLANS[target][owner], Slot("count", None, target))
    binding = replace(acp_cwd.BINDING, groups={
        target: (*acp_cwd.BINDING.groups[target], Group("count", "count", "atomic", "fixture")),
    })
    compiled = Registry({target: {owner: slots}}, plan.PASSES, {owner: binding}, (
        *acp_cwd.VARIANTS, Variant("count", target, pending, run=action),
    ))
    install = discover(tmp_path)
    result = run(install, [Migration("0.21.3", target, compiled.steps(target))],
                 reporter=Mock(spec=Reporter), evidence=detect(install))
    assert list(result.owed) == []
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("select value from counter").fetchone() == (1,)
