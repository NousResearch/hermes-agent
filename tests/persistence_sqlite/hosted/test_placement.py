"""Which file each placement reaches, and the one-time import of pre-isolation rooms into the shared file.

``'profile'`` is the bound profile's ``state.db``, ``'shared'`` the install's root ``shared-state.db`` that every profile of the install shares. The first open of a ``shared-state.db`` imports the pre-isolation rooms of its sibling ``state.db`` once, so a later purge is never undone; a profile's ``state.db`` never imports.
"""

from __future__ import annotations

import pytest

import logging
import sqlite3
from pathlib import Path

from persistence import PermanentStoreError, ProfileScope, StoreUnavailable
from persistence.gateway.hosted_rooms import RoomConflictError
from persistence.sqlite import SQLiteBackend, _registry
from persistence.sqlite.gateway import _hosted_rooms_legacy_import as _legacy_import
from tests.persistence_sqlite.hosted.conftest import NOW, dump, tables


pytestmark = pytest.mark.usefixtures("clock")

MEMBERS = [{"member_id": "m1", "profile": "p1"}]
USER = {"kind": "user", "id": "u1"}
# The tables the rooms step creates in every file a room verb opens.
SCHEMA = {"hosted_rooms", "hosted_room_events", "hosted_room_retired_ids", "hosted_room_links", "hosted_room_remote_runs",
          "hosted_room_revoked_grants", "hosted_room_peer_reservations"}


def _room_ids(path: Path) -> list[str]:
    with sqlite3.connect(path) as conn:
        return [row[0] for row in conn.execute("SELECT room_id FROM hosted_rooms ORDER BY room_id")]


def _create(store, room_id: str, placement: str, now: float = NOW) -> None:
    store.hosted_rooms.create_room(placement=placement, room_id=room_id, name="Room", members=MEMBERS,
                                   authority_gateway_id="gw", now=now)


def test_each_placement_writes_its_own_file_only(backend, scopes, root):
    store = backend.open(scopes["a"])
    state_db, shared = scopes["a"].profile_dir / "state.db", root / "shared-state.db"
    _create(store, "in-profile", "profile")
    assert not shared.exists()
    _create(store, "in-shared", "shared")
    assert _room_ids(state_db) == ["in-profile"]
    assert _room_ids(shared) == ["in-shared"]
    assert SCHEMA <= tables(state_db) and SCHEMA <= tables(shared)
    # The shared file holds the hosted-room tables and the import marker, never the session store.
    assert not {"sessions", "messages", "state_meta"} & tables(shared)
    assert [room["room_id"] for room in store.hosted_rooms.list_rooms(placement="profile")] == ["in-profile"]
    assert [room["room_id"] for room in store.hosted_rooms.list_rooms(placement="shared")] == ["in-shared"]


def test_profiles_of_one_install_share_one_shared_file_and_keep_their_own_state_db(backend, scopes, root):
    store_a, store_b, store_root = (backend.open(scopes[name]) for name in ("a", "b", "root"))
    paths = {name: backend.open(scopes[name]).hosted_rooms._files.path("shared") for name in scopes}
    assert set(paths.values()) == {root / "shared-state.db"}
    _create(store_a, "together", "shared")
    _create(store_b, "alone", "profile")
    assert [room["room_id"] for room in store_b.hosted_rooms.list_rooms(placement="shared")] == ["together"]
    assert store_a.hosted_rooms.list_rooms(placement="profile") == []
    store_b.hosted_rooms.append_event(
        placement="shared", room_id="together", event_id="e1", kind="message.user", actor=USER, payload={"text": "hi"},
        authority_gateway_id="gw", authority_epoch=1, now=NOW + 1)
    assert store_root.hosted_rooms.read_events(placement="shared", room_id="together")["latest_seq"] == 1
    assert store_a.hosted_rooms.probe_hosted_room(placement="shared", room_id="together") is True
    assert store_a.hosted_rooms.probe_hosted_room(placement="profile", room_id="alone") is False
    assert _room_ids(scopes["b"].profile_dir / "state.db") == ["alone"]
    assert _room_ids(scopes["a"].profile_dir / "state.db") == []


@pytest.mark.parametrize("placement", ["profile", "shared"])
def test_a_room_repository_kept_past_the_backends_close_refuses_and_opens_no_file(backend, scopes, root, placement):
    rooms = backend.open(scopes["a"]).hosted_rooms
    backend.close()
    with pytest.raises(RuntimeError, match="used after close"):
        rooms.create_room(placement=placement, room_id="late", name="Late", members=MEMBERS, authority_gateway_id="gw",
                          now=NOW)
    with pytest.raises(RuntimeError, match="used after close"):
        rooms.list_rooms(placement=placement)
    with pytest.raises(RuntimeError, match="used after close"):
        rooms.probe_hosted_room(placement=placement, room_id="late")
    assert not (root / "shared-state.db").exists()
    assert not (scopes["a"].profile_dir / "state.db").exists()


def _pre_isolation_store(store) -> None:
    """The root profile's ``state.db`` holding rooms from before the shared file existed, written through the room verbs
    of the root profile's ``store``."""
    rooms = store.hosted_rooms
    rooms.create_room(placement="profile", room_id="old", name="Old", members=MEMBERS, authority_gateway_id="gw",
                      now=NOW - 90)
    rooms.append_event(placement="profile", room_id="old", event_id="e1", kind="message.user", actor=USER,
                       payload={"text": "kept"}, authority_gateway_id="gw", authority_epoch=1, now=NOW - 80)
    rooms.create_room(placement="profile", room_id="gone", name="Gone", members=[], authority_gateway_id="gw",
                      now=NOW - 70)
    rooms.disband_room(placement="profile", room_id="gone", expected_gateway_id="gw", expected_epoch=1, now=NOW - 60)


def test_legacy_import_with_hash_in_home(tmp_path):
    home = tmp_path / "team#1"
    home.mkdir()
    scope = ProfileScope(profile_dir=home, name="default")
    backend = SQLiteBackend({scope.hermes_home_key: home / "state.db"})
    try:
        store = backend.open(scope)
        _pre_isolation_store(store)
        room = store.hosted_rooms.room_state(placement="shared", room_id="old")
        assert room is not None and room["latest_seq"] == 1
        assert not (tmp_path / "team").exists()
    finally:
        backend.close()
        _registry.close_all()


def test_the_import_runs_once_so_a_purge_is_never_undone(scopes, root):
    stores = {scope.hermes_home_key: scope.profile_dir / "state.db" for scope in scopes.values()}
    first = SQLiteBackend(stores)
    try:
        _pre_isolation_store(first.open(scopes["root"]))
        hosted = first.open(scopes["a"]).hosted_rooms
        assert hosted.room_state(placement="shared", room_id="old")["latest_seq"] == 1
        hosted.disband_room(placement="shared", room_id="old", expected_gateway_id="gw", expected_epoch=1, now=NOW)
        assert hosted.prune_disbanded_rooms(placement="shared", now=NOW + 400 * 86400) == 2
    finally:
        first.close()
        _registry.close_all()
    second = SQLiteBackend(stores)
    try:
        hosted = second.open(scopes["b"]).hosted_rooms
        assert hosted.list_rooms(placement="shared", include_disbanded=True) == []
        assert {row[0] for row in dump(root / "shared-state.db")["hosted_room_retired_ids"]} == {"old", "gone"}
    finally:
        second.close()


def test_a_profile_state_db_never_imports(backend, scopes, root):
    _pre_isolation_store(backend.open(scopes["root"]))
    store = backend.open(scopes["a"])
    assert store.hosted_rooms.list_rooms(placement="profile", include_disbanded=True) == []
    assert "hosted_room_legacy_imports" not in tables(scopes["a"].profile_dir / "state.db")


LIVE_NAME_INDEX = "idx_hosted_rooms_live_name"


def _indexes(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}


def test_a_source_holding_live_name_twins_imports_whole(scopes, root, caplog):
    # A guard that costs the store its rooms on upgrade is worse than the drift it prevents: a
    # #140805-family source comes across whole and earns the deferred index, not an empty list.
    # The source's duplicate live names are landed out of band, as drift would be -- the verbs of
    # a guarded store will not mint them.
    stores = {scope.hermes_home_key: scope.profile_dir / "state.db" for scope in scopes.values()}
    first = SQLiteBackend(stores)
    try:
        rooms = first.open(scopes["root"]).hosted_rooms
        rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=MEMBERS,
                          authority_gateway_id="gw", now=NOW - 90)
        with sqlite3.connect(scopes["root"].profile_dir / "state.db") as conn, conn:
            conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")
            conn.execute(
                "INSERT INTO hosted_rooms (room_id, name, members_json, authority_gateway_id, authority_epoch,"
                " next_seq, event_bytes, revision, created_at, updated_at, disbanded_at)"
                " VALUES ('twin', 'Lounge', '[]', 'gw', 1, 1, 0, 1, ?, ?, NULL)", (NOW - 80, NOW - 80))
        rooms.create_room(placement="profile", room_id="kitchen", name="Kitchen", members=MEMBERS,
                          authority_gateway_id="gw", now=NOW - 70)
    finally:
        first.close()
        _registry.close_all()

    shared = root / "shared-state.db"
    second = SQLiteBackend(stores)
    try:
        hosted = second.open(scopes["a"]).hosted_rooms
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            # All three rooms came across -- the guard yielded to the twins, not the other rooms.
            assert {room["room_id"] for room in hosted.list_rooms(placement="shared")} == {"kept", "twin", "kitchen"}
        assert LIVE_NAME_INDEX not in _indexes(shared)
        # The imported store is the deferred shape: warned once (the drifted source file holds
        # twins too and earns its own warning on its own verbs), fresh twins refused at the verb...
        warnings = [record.getMessage() for record in caplog.records
                    if record.levelno >= logging.WARNING and str(shared) in record.getMessage()]
        assert len(warnings) == 1 and LIVE_NAME_INDEX in warnings[0]
        with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
            hosted.create_room(placement="shared", room_id="taker", name="Lounge", members=MEMBERS,
                               authority_gateway_id="gw", now=NOW)
        # ...and self-healing once the operator disbands a twin: the next room verb builds the index.
        hosted.disband_room(placement="shared", room_id="twin", expected_gateway_id="gw", expected_epoch=1,
                            now=NOW + 1.0)
        assert {room["room_id"] for room in hosted.list_rooms(placement="shared")} == {"kept", "kitchen"}
        assert LIVE_NAME_INDEX in _indexes(shared)
    finally:
        second.close()
        _registry.close_all()


def test_a_source_colliding_with_a_room_the_target_already_holds_imports_whole(scopes, root, caplog):
    # The collision can sit on either side and neither store holds twins: the shared store earned a
    # room of the name while the import was still retrying (its source damaged on the first starts
    # -- a file the store says it will retry on the next start), and the pre-isolation source holds
    # its own room of that name. The copy must still yield the guard, not the data: every room
    # across, the index deferred, fresh twins refused until the pair clears -- on either side.
    stores = {scope.hermes_home_key: scope.profile_dir / "state.db" for scope in scopes.values()}
    source, shared = root / "state.db", root / "shared-state.db"

    # The pre-isolation source, holding its own 'Lounge' plus two more rooms.
    first = SQLiteBackend(stores)
    try:
        rooms = first.open(scopes["root"]).hosted_rooms
        rooms.create_room(placement="profile", room_id="old-lounge", name="Lounge", members=MEMBERS,
                          authority_gateway_id="gw", now=NOW - 80)
        rooms.create_room(placement="profile", room_id="kitchen", name="Kitchen", members=MEMBERS,
                          authority_gateway_id="gw", now=NOW - 70)
        rooms.create_room(placement="profile", room_id="study", name="Study", members=MEMBERS,
                          authority_gateway_id="gw", now=NOW - 60)
    finally:
        first.close()
        _registry.close_all()
    intact = source.read_bytes()
    for sidecar in ("state.db-wal", "state.db-shm"):
        source.with_name(sidecar).unlink(missing_ok=True)
    source.write_bytes(b"this is not a database file")

    # Start 1: the source cannot be read, so the import gives up for the process and says it will
    # retry -- and the user makes a room of the name in the shared store.
    second = SQLiteBackend(stores)
    try:
        hosted = second.open(scopes["a"]).hosted_rooms
        hosted.create_room(placement="shared", room_id="new-lounge", name="Lounge", members=MEMBERS,
                           authority_gateway_id="gw", now=NOW - 90)
    finally:
        second.close()
        _registry.close_all()
    assert source in _legacy_import._failed_sources  # the give-up memo, as designed

    # Start 2: the readable source is back and the process-wide give-up memo retires, as it does on
    # a real restart; the import runs again -- now against a store that already holds the name.
    source.write_bytes(intact)
    _legacy_import._failed_sources.clear()
    third = SQLiteBackend(stores)
    try:
        hosted = third.open(scopes["a"]).hosted_rooms
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            # Every room came across -- the held name yielded, it did not take the room list down.
            assert {room["room_id"] for room in hosted.list_rooms(placement="shared")} == {
                "new-lounge", "old-lounge", "kitchen", "study"}
        assert LIVE_NAME_INDEX not in _indexes(shared)
        with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
            hosted.create_room(placement="shared", room_id="taker", name="Lounge", members=MEMBERS,
                               authority_gateway_id="gw", now=NOW)
        # The merged store is the deferred shape: warned once -- the first probe that sees the
        # deferral is the next room verb, the import's own open answers the list from a plain read
        # connection (the give-up on the damaged start named the source, not this store) -- fresh
        # twins refused at the verb...
        warnings = [record.getMessage() for record in caplog.records
                    if record.levelno >= logging.WARNING and str(shared) in record.getMessage()]
        assert len(warnings) == 1 and LIVE_NAME_INDEX in warnings[0]
        # ...and self-healing once the operator disbands one side of the collision.
        hosted.disband_room(placement="shared", room_id="old-lounge", expected_gateway_id="gw",
                            expected_epoch=1, now=NOW + 1.0)
        assert {room["room_id"] for room in hosted.list_rooms(placement="shared")} == {
            "new-lounge", "kitchen", "study"}
        assert LIVE_NAME_INDEX in _indexes(shared)
    finally:
        third.close()
        _registry.close_all()


def _read_only(*scopes: ProfileScope) -> SQLiteBackend:
    return SQLiteBackend({scope.hermes_home_key: scope.profile_dir / "state.db" for scope in scopes}, read_only=True)


def test_a_read_only_store_creates_no_missing_shared_file(root):
    elsewhere = ProfileScope(profile_dir=root / "elsewhere" / "profiles" / "p", name="p")
    reader = _read_only(elsewhere)
    try:
        store = reader.open(elsewhere)
        with pytest.raises(StoreUnavailable):
            store.hosted_rooms.list_rooms(placement="shared")
        with pytest.raises(PermanentStoreError):
            _create(store, "refused", "shared")
        with pytest.raises(PermanentStoreError):
            store.hosted_room_attachments.prepare(placement="shared")
        assert not (root / "elsewhere").exists()
    finally:
        reader.close()


def test_a_read_only_store_reads_the_shared_file_and_never_writes_or_migrates_it(backend, scopes, root):
    _create(backend.open(scopes["a"]), "kept", "shared")
    backend.close()
    shared = root / "shared-state.db"
    reader = _read_only(*scopes.values())
    try:
        store = reader.open(scopes["b"])
        assert [room["room_id"] for room in store.hosted_rooms.list_rooms(placement="shared")] == ["kept"]
        before = dump(shared)
        with pytest.raises(PermanentStoreError):
            _create(store, "refused", "shared")
        assert dump(shared) == before
        # A file whose schema is behind is read by a writer first: the read-only store refuses and leaves it as it is.
        with sqlite3.connect(shared) as conn:
            conn.execute("DROP INDEX idx_hosted_room_events_cursor")
        with pytest.raises(PermanentStoreError):
            store.hosted_rooms.list_rooms(placement="shared")
        with sqlite3.connect(shared) as conn:
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_hosted_room_events_cursor'").fetchone() is None
    finally:
        reader.close()


def test_a_current_profile_schema_is_checked_once_and_again_after_any_change_to_it(backend, scopes, monkeypatch):
    """Every group-chat read of every served profile runs through this, and nine table reads each time is what
    the app's first requests waited behind with many agents. Counted in schema checks."""
    from persistence.sqlite.gateway import _hosted_rooms_schema as schema

    checks = []
    real = schema._schema_is_current
    monkeypatch.setattr(schema, "_schema_is_current", lambda conn: checks.append(conn) or real(conn))
    store, other = backend.open(scopes["a"]), backend.open(scopes["b"])
    _create(store, "kept", "profile")
    listed = lambda s: [room["room_id"] for room in s.hosted_rooms.list_rooms(placement="profile")]
    assert listed(store) == ["kept"]
    checks.clear()
    borrowed = []
    holder = store.holder()
    borrow = holder._read_ctx
    monkeypatch.setattr(holder, "_read_ctx", lambda *args, **kw: borrowed.append(1) or borrow(*args, **kw))
    for _ in range(5):
        assert listed(store) == ["kept"]
    assert checks == [] and len(borrowed) == 5  # the check rides on the read's own connection

    assert listed(other) == []  # another profile's file is never taken as checked
    assert checks

    # Another process changes the tables behind the open handle: a dropped index comes back, rows stay.
    path = scopes["a"].profile_dir / "state.db"
    with sqlite3.connect(path) as conn:
        conn.execute("DROP INDEX idx_hosted_room_events_kind")
    conn.close()
    checks.clear()
    assert listed(store) == ["kept"]
    assert checks
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_hosted_room_events_kind'").fetchone()
    conn.close()
