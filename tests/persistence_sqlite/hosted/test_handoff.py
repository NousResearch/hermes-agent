"""The hand-off of a standalone backend's rooms on SQLite: the hand-off table, which a ``shared-state.db`` gains only when a hand-off verb runs on it, as main's gateway import creates it, and the copy of a fenced room's own rows into the gateway's ``state.db`` as main's hand-off copies them (tables the profile lacks are created from the shared file's own DDL; driver leases stay behind)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from persistence.gateway.hosted_rooms import HostedTaskIdentity
from tests.persistence_sqlite.hosted.conftest import NOW, dump, tables


pytestmark = pytest.mark.usefixtures("clock")

MEMBERS = [{"member_id": "m1", "profile": "p1"}]
USER = {"kind": "user", "id": "u1"}
LOCAL, HANDOFF = "install:local", "install:local:gateway-store"
PAYLOAD = {"target_profile": "p1", "target_member_id": "m1", "prompt": "go", "source_event_seq": 1}
# The hand-off table as main's gateway import creates it in shared-state.db.
HANDOFF_SQL = "CREATE TABLE hosted_room_gateway_handoffs (room_id TEXT PRIMARY KEY, handed_at REAL NOT NULL)"


def _table_sql(path: Path, name: str) -> str | None:
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return None if row is None else row[0]


def _read_rooms(store) -> None:
    assert [room["room_id"] for room in store.hosted_rooms.list_rooms(placement="shared")] == ["old"]
    assert all(event["room_id"] == "old"
               for event in store.hosted_rooms.read_events(placement="shared", room_id="old")["events"])
    assert store.hosted_rooms.handed_room_ids(handoff_gateway_id=HANDOFF) == frozenset()


def test_no_room_verb_creates_the_table_until_a_handoff_runs(backend, scopes, root):
    shared = root / "shared-state.db"
    store = backend.open(scopes["a"])
    store.hosted_rooms.create_room(placement="shared", room_id="old", name="Old", members=MEMBERS,
                                   authority_gateway_id=LOCAL, now=NOW)
    store.hosted_rooms.create_room(placement="profile", room_id="mine", name="Mine", members=MEMBERS,
                                   authority_gateway_id=LOCAL, now=NOW)
    assert _table_sql(shared, "hosted_room_gateway_handoffs") is None
    before = shared.read_bytes()
    _read_rooms(store)
    assert shared.read_bytes() == before
    store.hosted_rooms.record_room_handoff(room_ids=frozenset(), now=NOW)
    assert _table_sql(shared, "hosted_room_gateway_handoffs") == HANDOFF_SQL
    assert "hosted_room_gateway_handoffs" not in tables(scopes["a"].profile_dir / "state.db")


def test_import_copies_the_rooms_own_rows_except_its_driver_lease(backend, scopes, root):
    store = backend.open(scopes["root"])
    shared, profile = root / "shared-state.db", root / "state.db"
    store.hosted_rooms.create_room(placement="shared", room_id="desk", name="Desk", members=MEMBERS,
                                   authority_gateway_id=LOCAL, now=NOW)
    store.hosted_rooms.append_event(
        placement="shared", room_id="desk", event_id="e1", kind="message.user", actor=USER,
        payload={"text": "go", "thread_id": "thread-1"}, authority_gateway_id=LOCAL, authority_epoch=1, now=NOW)
    store.hosted_room_driver.acquire_lease(
        placement="shared", room_id="desk", gateway_id=LOCAL, authority_epoch=1, process_generation="p-1",
        ttl_seconds=60, now=NOW)
    store.hosted_room_driver.admit_task(
        HostedTaskIdentity("desk", "task-1", "thread-1", "turn-1"), placement="shared", payload=PAYLOAD, now=NOW)
    store.hosted_room_replicas.demote_room(
        placement="shared", room_id="desk", observed_gateway_id=HANDOFF, observed_epoch=2, local_gateway_id=LOCAL,
        now=NOW)
    assert "hosted_room_driver_tasks" not in tables(profile)

    assert store.hosted_rooms.import_fenced_rooms(
        epoch=None, room_ids=frozenset({"desk"}), owner="alice", local_gateway_id=LOCAL, handoff_gateway_id=HANDOFF,
        now=NOW) == 1

    assert _table_sql(profile, "hosted_room_driver_tasks") == _table_sql(shared, "hosted_room_driver_tasks")
    assert dump(profile, ("hosted_room_driver_tasks",)) == dump(shared, ("hosted_room_driver_tasks",))
    assert dump(shared, ("hosted_room_driver_leases",))["hosted_room_driver_leases"]
    assert "hosted_room_driver_leases" not in tables(profile)


def test_claim_probe_and_noop_sweep_skip_schema_setup_and_writes(backend, scopes, root, monkeypatch):
    from persistence_assembly import open_persistence_reader

    store = backend.open(scopes["a"])
    epoch = store.runtime.begin_epoch(instance_id="probe")
    member_db = scopes["a"].profile_dir / "state.db"
    assert member_db.is_file()
    assert "hosted_rooms" not in tables(member_db)

    assert store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset()
    assert "hosted_rooms" not in tables(member_db)

    with open_persistence_reader(scopes["a"].profile_dir, patience_s=1.0, record_init_error=False) as reader:
        assert reader.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset()
    assert "hosted_rooms" not in tables(member_db)

    holder = store.holder()
    writes = []
    real_write = holder._execute_write
    monkeypatch.setattr(holder, "_execute_write", lambda *a, **kw: (writes.append(1), real_write(*a, **kw))[1])
    assert store.hosted_rooms.move_aside_standalone_member_rows(
        epoch=epoch, room_ids=frozenset({"desk"}), local_gateway_id=LOCAL) == 0
    assert writes == []
    assert "hosted_rooms" not in tables(member_db)


def test_move_aside_missing_db_with_epoch_raises_fence_stale_without_creating_file(root):
    from persistence import FenceStale
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

    missing_home = root / "never-created"
    missing_db = missing_home / "state.db"
    assert not missing_db.exists()

    with open_persistence(profile_scope(home=missing_home)) as store:
        with pytest.raises(FenceStale):
            store.hosted_rooms.move_aside_standalone_member_rows(epoch=1, room_ids=("room-desk",))
    assert not missing_db.exists()

    with open_persistence_reader(missing_home, patience_s=1.0, record_init_error=False) as reader:
        with pytest.raises(FenceStale):
            reader.hosted_rooms.move_aside_standalone_member_rows(epoch=1, room_ids=("room-desk",))
    assert not missing_db.exists()


def test_locally_claimed_room_ids_distinguishes_uninitialized_from_unavailable_established_store(root):
    from persistence import StoreUnavailable
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

    fresh_home = root / "fresh"
    fresh_db = fresh_home / "state.db"
    with open_persistence(profile_scope(home=fresh_home)) as fresh_store:
        assert fresh_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset()
        assert fresh_store.hosted_rooms.move_aside_standalone_member_rows(epoch=None, room_ids=("desk",)) == 0
    assert not fresh_db.exists()

    with open_persistence_reader(fresh_home, patience_s=1.0, record_init_error=False) as reader:
        with pytest.raises(StoreUnavailable):
            reader.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)
    assert not fresh_db.exists()

    dir_home = root / "dir-db"
    (dir_home / "state.db").mkdir(parents=True)
    with open_persistence(profile_scope(home=dir_home)) as dir_store:
        with pytest.raises(StoreUnavailable):
            dir_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)

    wal_home = root / "wal-only"
    wal_home.mkdir(parents=True)
    (wal_home / "state.db-wal").write_bytes(b"")
    with open_persistence(profile_scope(home=wal_home)) as wal_store:
        with pytest.raises(StoreUnavailable):
            wal_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)


@pytest.mark.platforms("posix")  # renames an open state.db
def test_opened_established_store_distinguishes_missing_from_replaced_db(root):
    from persistence import StoreReplaced, StoreUnavailable
    from persistence_assembly import open_persistence, profile_scope

    est_home = root / "est"
    est_db = est_home / "state.db"
    with open_persistence(profile_scope(home=est_home)) as est_store:
        est_store.hosted_rooms.create_room(
            placement="profile", room_id="desk", name="Desk", members=MEMBERS,
            authority_gateway_id=LOCAL, now=NOW)
        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})

        moved: list[tuple[Path, Path]] = []
        try:
            for suffix in ("", "-wal", "-shm"):
                db_file = est_db.with_name(est_db.name + suffix)
                if db_file.exists():
                    backup = db_file.with_name(db_file.name + ".bak")
                    db_file.rename(backup)
                    moved.append((db_file, backup))
            assert not est_db.exists()
            with pytest.raises(StoreUnavailable):
                est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)
            with pytest.raises(StoreUnavailable):
                est_store.hosted_rooms.move_aside_standalone_member_rows(epoch=None, room_ids=("desk",))
            assert not est_db.exists()
        finally:
            for db_file, backup in moved:
                backup.rename(db_file)

        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})

    replaced_home = root / "replaced"
    replaced_db = replaced_home / "state.db"
    with open_persistence(profile_scope(home=replaced_home)) as rep_store:
        rep_store.hosted_rooms.create_room(
            placement="profile", room_id="desk", name="Desk", members=MEMBERS,
            authority_gateway_id=LOCAL, now=NOW)
        assert rep_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})

        for suffix in ("", "-wal", "-shm"):
            db_file = replaced_db.with_name(replaced_db.name + suffix)
            if db_file.exists():
                db_file.rename(db_file.with_name(db_file.name + ".old"))
        with sqlite3.connect(replaced_db) as conn:
            conn.execute("CREATE TABLE marker (id INTEGER)")
        with pytest.raises(StoreReplaced):
            rep_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)
        with pytest.raises(StoreReplaced):
            rep_store.hosted_rooms.move_aside_standalone_member_rows(epoch=None, room_ids=("desk",))


@pytest.mark.platforms("posix")  # renames an open state.db
def test_transient_disappearance_after_file_probe_does_not_latch_db_replaced(root, monkeypatch):
    from persistence import StoreUnavailable
    from persistence.sqlite.gateway import hosted_rooms as hr_mod
    from persistence_assembly import open_persistence, profile_scope

    est_home = root / "race-est"
    est_db = est_home / "state.db"
    with open_persistence(profile_scope(home=est_home)) as est_store:
        est_store.hosted_rooms.create_room(
            placement="profile", room_id="desk", name="Desk", members=MEMBERS,
            authority_gateway_id=LOCAL, now=NOW)
        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})
        holder = est_store._bound_store().holder()

        real_probe = hr_mod._probe_profile_store_file
        moved: list[tuple[Path, Path]] = []
        triggered = False

        def probe_then_move(path: Path) -> bool:
            nonlocal triggered
            result = real_probe(path)
            if not triggered and path == est_db:
                triggered = True
                for suffix in ("", "-wal", "-shm"):
                    db_file = est_db.with_name(est_db.name + suffix)
                    if db_file.exists():
                        backup = db_file.with_name(db_file.name + ".bak")
                        db_file.rename(backup)
                        moved.append((db_file, backup))
            return result

        monkeypatch.setattr(hr_mod, "_probe_profile_store_file", probe_then_move)
        try:
            with pytest.raises(StoreUnavailable):
                est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL)
            assert triggered is True
            assert holder._db_replaced is False
            assert not est_db.exists()
        finally:
            for db_file, backup in moved:
                backup.rename(db_file)

        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})
        assert holder._db_replaced is False


def test_generation_check_does_not_leak_ro_probe_fds_or_mutate_empty_sidecar_identity(root):
    import shutil
    from persistence.sqlite._state.dbfile import _HEADER_PROBE_FDS
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

    src_home = root / "ro-src"
    with open_persistence(profile_scope(home=src_home)) as src_store:
        src_store.hosted_rooms.create_room(
            placement="profile", room_id="desk", name="Desk", members=MEMBERS,
            authority_gateway_id=LOCAL, now=NOW)
    ro_home = root / "ro-copy"
    ro_home.mkdir()
    shutil.copy2(src_home / "state.db", ro_home / "state.db")

    before_probes = set(_HEADER_PROBE_FDS)
    with open_persistence_reader(ro_home, patience_s=1.0, record_init_error=False) as reader:
        assert reader.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})
    assert set(_HEADER_PROBE_FDS) == before_probes

    with open_persistence(profile_scope(home=root / "empty-sidecar")) as est_store:
        est_store.hosted_rooms.create_room(
            placement="profile", room_id="desk", name="Desk", members=MEMBERS,
            authority_gateway_id=LOCAL, now=NOW)
        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})
        holder = est_store._bound_store().holder()
        holder._db_sidecar_identity = {}
        assert est_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=LOCAL) == frozenset({"desk"})
        assert holder._db_sidecar_identity == {}
