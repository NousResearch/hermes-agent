import sqlite3

import pytest

from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.state_open import VARIANTS
from hermes_upgrade.passes.state_open_memory import State


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.routine)
def test_absent(variant, db: sqlite3.Connection, state: State) -> None:
    if variant.routine == "state-declared-schema":
        assert variant.pending(db, state)
        for phase in ("base", "columns", "deferred"):
            variant.phases[phase](db, state)
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
        db.execute("INSERT INTO messages(session_id,role,content,timestamp) VALUES('s','user','first',0)")
        assert db.execute("SELECT active,length(message_uid) FROM messages").fetchall() == [(1, 32)]
        return
    assert not variant.pending(db, state)
    if variant.run:
        variant.run(db, state)
    else:
        for slot in PLANS[state.target]["state-open"]:
            if slot.routine == variant.routine:
                variant.phases[slot.phase](db, state)
    assert not db.execute("SELECT * FROM sqlite_master").fetchall()
