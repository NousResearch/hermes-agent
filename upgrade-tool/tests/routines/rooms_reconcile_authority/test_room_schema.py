from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_open_memory import Memory
from hermes_upgrade.routines.rooms_reconcile_authority import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_repairs_draft_lineage_bytes_and_tombstones(db, variant):
    db.executescript("""
      CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
        next_seq INTEGER, revision INTEGER, created_at REAL, updated_at REAL, disbanded_at REAL);
      INSERT INTO hosted_rooms VALUES('a','A','[]',2,1,1,1,7),('b','B','[]',1,1,1,1,NULL);
      CREATE TABLE hosted_room_events(room_id TEXT,seq INTEGER,event_id TEXT,kind TEXT,
        payload_json TEXT,created_at REAL, PRIMARY KEY(room_id,seq));
      INSERT INTO hosted_room_events VALUES('a',1,'i','k','é',1);
      CREATE TABLE hosted_room_remote_runs(room_id TEXT, member_id TEXT,task_id TEXT,
        execution_generation INTEGER, target_install_id TEXT,target_profile TEXT,run_id TEXT,
        session_id TEXT,created_at REAL,updated_at REAL,PRIMARY KEY(room_id,task_id));
      INSERT INTO hosted_room_remote_runs VALUES('a','m','t',1,'inst','profile','run','session',1,2);
    """)
    state = PassState(variant.since, Mock(spec=HomeView), "state.db", Memory(),
                      Mock(spec=StepContext), Machine.current())
    assert variant.pending(db, state)
    with transaction(db):
        variant.run(db, state)
    actor = '{"id":"legacy","kind":"system"}'
    size = len(("ik" + actor + "é").encode())
    assert db.execute("SELECT room_id,authority_gateway_id,authority_epoch,event_bytes FROM hosted_rooms"
                      " ORDER BY room_id").fetchall() == [("a", "legacy", 1, size), ("b", "legacy", 1, 0)]
    assert db.execute("SELECT actor_json,authority_epoch FROM hosted_room_events").fetchall() == [
        (actor, None),
    ]
    assert db.execute("SELECT * FROM hosted_room_retired_ids").fetchall() == [("a", 7)]
    assert db.execute("SELECT home_install_id,authority_gateway_id,authority_epoch,run_id"
                      " FROM hosted_room_remote_runs").fetchall() == [("legacy", "legacy", 1, "run")]
    assert [(r[1], r[5]) for r in db.execute("PRAGMA table_info(hosted_room_remote_runs)") if r[5]] == [
        ("room_id", 1), ("home_install_id", 2), ("authority_gateway_id", 3), ("authority_epoch", 4),
        ("member_id", 5), ("task_id", 8), ("execution_generation", 9), ("target_install_id", 6),
        ("target_profile", 7),
    ]
    indexes = {r[1] for r in db.execute("PRAGMA index_list(hosted_room_events)")}
    assert ("idx_hosted_room_events_kind" in indexes) == (variant.since in {"0.22.7", "0.23.1"})
    if variant.since == "0.23.1":
        assert db.execute("PRAGMA foreign_key_list(hosted_room_owed_revokes)").fetchall() == []
        assert len(db.execute("PRAGMA table_info(hosted_room_owed_revokes)").fetchall()) == 10
    state.extra = Memory()
    assert not variant.pending(db, state)
    db.execute("UPDATE hosted_rooms SET event_bytes=0 WHERE room_id='a'")
    with transaction(db):
        variant.run(db, state)
    assert db.execute("SELECT event_bytes FROM hosted_rooms WHERE room_id='a'").fetchone() == (0,)


def test_failed_remote_run_select_rolls_back_base_declarations(db):
    # The source copy requires task_id, etc.; no inferred values other than the three lineage defaults.
    db.execute("CREATE TABLE hosted_room_remote_runs(room_id TEXT)")
    db.execute("INSERT INTO hosted_room_remote_runs VALUES('as-written')")
    variant = VARIANTS[-1]
    ctx = Mock(spec=StepContext)
    state = PassState("0.23.1", Mock(spec=HomeView), "state.db", Memory(), ctx, Machine.current())
    with pytest.raises(StopMember), transaction(db):
        variant.run(db, state)
    assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
        ("hosted_room_remote_runs",),
    ]
    assert db.execute("SELECT * FROM hosted_room_remote_runs").fetchall() == [("as-written",)]
    ctx.owe.assert_called_once()


@pytest.mark.parametrize(("target", "variant_index", "where"), [
    ("0.21.1", 0, False), ("0.21.2", 1, False), ("0.21.3", 1, False), ("0.21.4", 1, True),
])
def test_first_add_byte_backfill_uses_tagged_where_clause(db, target, variant_index, where):
    db.execute("""CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
        next_seq INTEGER, revision INTEGER, created_at REAL, updated_at REAL, disbanded_at REAL)""")
    trace = []
    db.set_trace_callback(trace.append)
    state = PassState(
        target, Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext), Machine.current()
    )
    action = VARIANTS[variant_index].run
    assert action is not None
    with transaction(db):
        action(db, state)
    updates = [sql for sql in trace if sql.lstrip().startswith("UPDATE hosted_rooms")]
    assert len(updates) == 1
    assert updates[0].endswith("WHERE 1" if where else "), 0)")
