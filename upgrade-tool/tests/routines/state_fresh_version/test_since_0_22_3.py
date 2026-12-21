from dataclasses import replace
from datetime import UTC, datetime

import pytest

from hermes_upgrade.passes.api import StopMember
from hermes_upgrade.routines.state_fresh_version import since_0_22_3 as fresh


def test_fresh_keeps_existing_metadata_and_does_not_publish_refusal(db, state, meta):
    assert not fresh.pending(db, state)
    db.execute("CREATE TABLE schema_version(version INTEGER)")
    db.execute("INSERT INTO state_meta VALUES ('store_instance_id','retained')")
    state.extra.fts5 = False
    state.machine = replace(state.machine, now=lambda: datetime(2026, 10, 1, tzinfo=UTC))
    assert fresh.pending(db, state)
    fresh.run(db, state)
    assert db.execute("SELECT * FROM schema_version").fetchall() == [(32,)]
    expected = {
        "store_instance_id": "retained",
        "store_created_at_utc": "2026-10-01T00:00:00+00:00",
        "message_uid_backfill": "1",
    }
    assert dict(db.execute("SELECT * FROM state_meta")) == expected
    assert not fresh.pending(db, state)
    fresh.run(db, state)
    assert db.execute("SELECT * FROM schema_version").fetchall() == [(32,)]


def test_seed_failure_stops_after_autocommitted_version(db, state, meta):
    db.executescript("""
        CREATE TABLE schema_version(version INTEGER);
        CREATE TRIGGER refuse_uid BEFORE INSERT ON state_meta WHEN new.key='message_uid_backfill'
            BEGIN SELECT RAISE(ABORT,'seed refused'); END;
    """)
    with pytest.raises(StopMember):
        fresh.run(db, state)
    assert db.execute("SELECT * FROM schema_version").fetchall() == [(32,)]
    assert {r[0] for r in db.execute("SELECT key FROM state_meta")} == {
        "store_created_at_utc",
        "store_instance_id",
    }
