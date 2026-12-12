import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.metrics_latch_memory import Memory
from hermes_upgrade.routines.metrics_daily_latch_keys import VARIANTS


def test_second_base_failure_preserves_only_first_commit():
    first = 'daily_once:hermes.desktop.feature_use:{"area":"browser_pane"}'
    second = 'daily_once:hermes.desktop.feature_use:{"area":"projects"}'
    day = '9999-12-31'
    deletes = iter((sqlite3.SQLITE_OK, sqlite3.SQLITE_DENY))

    def authorizer(action, a, b, schema, trigger):
        if action == sqlite3.SQLITE_DELETE and a == 'telemetry_state':
            return next(deletes)
        return sqlite3.SQLITE_OK

    ctx = Mock(spec=StepContext)
    state = PassState('1.0.2', Mock(spec=HomeView), 'metrics.sqlite3', Memory(True), ctx)
    # Disable prepared-statement reuse so both independent DELETEs are authorized.
    with closing(sqlite3.connect(':memory:', isolation_level=None, cached_statements=0)) as db:
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        db.executemany('INSERT INTO telemetry_state VALUES (?,?)', [(first, day), (second, day)])
        db.set_authorizer(authorizer)
        with pytest.raises(StopMember):
            VARIANTS[0].run(db, state)
        db.set_authorizer(None)
        assert db.execute('SELECT * FROM telemetry_state ORDER BY key').fetchall() == [
            (first + '@' + day, day), (second, day),
        ]
        assert not db.in_transaction
    assert ctx.owe.call_args.args[0] == 'damaged'
