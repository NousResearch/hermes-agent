import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.native_adoption_memory import Memory
from hermes_upgrade.routines.local_adopt_legacy_session import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_no_transport_gate_even_for_unrouted_history(db: sqlite3.Connection, variant) -> None:
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, user_id TEXT, session_key TEXT)")
    db.execute("INSERT INTO sessions VALUES ('legacy', 'desktop', 'nous:owner', NULL)")
    db.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    assert callable(variant.pending) and variant.run is not None
    ctx = Mock(spec=StepContext)
    state = PassState(
        variant.since, Mock(spec=HomeView), "state.db", Memory(), ctx, Machine.current(),
    )
    statements = []
    db.set_trace_callback(statements.append)
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert statements == []
    ctx.owe.assert_not_called()
