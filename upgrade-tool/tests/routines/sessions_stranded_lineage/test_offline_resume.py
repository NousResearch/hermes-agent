import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.resume_import_memory import Memory
from hermes_upgrade.routines.sessions_stranded_lineage import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_no_lookup_or_donor_retirement_without_request(db: sqlite3.Connection, variant) -> None:
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, archived INTEGER)")
    db.execute("INSERT INTO sessions VALUES ('legacy', 0)")
    ctx = Mock(spec=StepContext)
    state = PassState(
        variant.since, Mock(spec=HomeView), "state.db", Memory(), ctx, Machine.current(),
    )
    assert callable(variant.pending) and variant.run is not None
    statements = []
    db.set_trace_callback(statements.append)
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert statements == []
    ctx.owe.assert_not_called()
