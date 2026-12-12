import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_open_memory import Memory, needs_import
from hermes_upgrade.routines.rooms_import_pre_isolation import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_skip_router_claims_only_after_cutover(tmp_path, db, variant):
    with closing(sqlite3.connect(tmp_path / "state.db")) as legacy:
        legacy.executescript("""
            CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, event_bytes INTEGER);
            INSERT INTO hosted_rooms VALUES('new',0);
            CREATE TABLE hosted_room_router_claims(room_id TEXT PRIMARY KEY);
            INSERT INTO hosted_room_router_claims VALUES('new');
            CREATE TABLE hosted_room_unscoped(id TEXT PRIMARY KEY);
            INSERT INTO hosted_room_unscoped VALUES('source');
            CREATE TABLE hosted_room_another_next(room_id TEXT PRIMARY KEY);
        """)
    db.execute("CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY,event_bytes INTEGER)")
    machine = replace(Machine.current(), now=lambda: datetime(2000, 1, 1, tzinfo=UTC))
    with readonly_views(discover(tmp_path)) as views:
        home = views[0]
        state = PassState(
            variant.since, home, "shared-state.db", Memory(True), Mock(spec=StepContext), machine
        )
        assert variant.run is not None
        with transaction(db):
            variant.run(db, state)
        assert db.execute("SELECT source,imported_at,rooms FROM hosted_room_legacy_imports").fetchall() == [
            ("state.db", 946684800, 1),
        ]
        assert db.execute("SELECT * FROM hosted_room_unscoped").fetchall() == [("source",)]
        declared = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert ("hosted_room_router_claims" in declared) == (variant.since == "0.21.4")
        assert "hosted_room_another_next" not in declared
        db.execute("DELETE FROM hosted_rooms")
        state.extra = Memory(needs_import(db, "shared-state.db", variant.since))
        assert not variant.pending(db, state)
        with transaction(db):
            variant.run(db, state)
        assert db.execute("SELECT * FROM hosted_rooms").fetchall() == []
