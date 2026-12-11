import sqlite3

import pytest

from hermes_upgrade.passes.state_open import VARIANTS
from hermes_upgrade.passes.state_open_memory import State


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.routine)
def test_absent(variant, db: sqlite3.Connection, state: State) -> None:
    if variant.routine == "state-declared-schema":
        assert variant.pending(db, state)
        return
    assert not variant.pending(db, state)
    for action in (variant.run,) if variant.run else variant.phases.values():
        action(db, state)
    assert not db.execute("SELECT * FROM sqlite_master").fetchall()
