"""The SQLite hosted-room schema's live-name index: one live room per name per placement.

The rooms step creates ``idx_hosted_rooms_live_name`` in each placement and restores a dropped one, exactly as
the event-kind index does. It is a PARTIAL unique index: disbanded rows keep their names as history, so a store
whose rebuild history holds several dead rows of one name migrates cleanly and a fresh live row of that name is
still allowed. The index is the backstop under ``create_room``'s ``RoomConflictError`` check: a raw write that
bypasses the verb is refused by SQLite itself. A store that already holds duplicate live names -- the shape
clients left behind before the guard existed (regression for #140805) -- keeps serving exactly as it did
before: the rooms step defers the index and warns once per process, and the first room verb after the
operator disbands the extras builds it.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing

import pytest

from persistence.core.errors import PermanentStoreError
from persistence.gateway.hosted_rooms import RoomConflictError
from tests.persistence_sqlite.hosted.conftest import NOW

LIVE_NAME_INDEX = "idx_hosted_rooms_live_name"

_ROOM_ROW = ("room_id, name, members_json, authority_gateway_id, authority_epoch, next_seq, event_bytes, "
             "revision, created_at, updated_at, disbanded_at")


def _indexes(path) -> set[str]:
    with closing(sqlite3.connect(path)) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}


def _raw_room(conn, room_id: str, name: str, *, disbanded_at=None, created_at=NOW) -> None:
    conn.execute(f"INSERT INTO hosted_rooms ({_ROOM_ROW}) VALUES (?, ?, '[]', 'gw', 1, 1, 0, 1, ?, ?, ?)",
                 (room_id, name, created_at, created_at, disbanded_at))


@pytest.mark.parametrize("placement", ["shared", "profile"])
def test_the_rooms_step_creates_the_live_name_index_and_restores_a_missing_one(backend, scopes, placement):
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement=placement, room_id="room", name="Room", members=[], authority_gateway_id="gw", now=NOW)
    path = rooms._files.path(placement)
    assert LIVE_NAME_INDEX in _indexes(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")

    rooms.list_rooms(placement=placement)

    assert LIVE_NAME_INDEX in _indexes(path)


def test_the_index_migrates_over_a_rebuild_history_of_dead_same_name_rows(backend, scopes):
    # The shape a disband-rebuild leaves behind: several dead rows and one live row of the same name. The
    # partial index must land over it cleanly -- dead rows hold no name hostage.
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="lounge-3", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")
    with closing(sqlite3.connect(path)) as conn, conn:
        _raw_room(conn, "lounge-1", "Lounge", disbanded_at=NOW + 1.0, created_at=NOW - 2.0)
        _raw_room(conn, "lounge-2", "Lounge", disbanded_at=NOW + 2.0, created_at=NOW - 1.0)
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")

    rooms.list_rooms(placement="profile")

    assert LIVE_NAME_INDEX in _indexes(path)
    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["lounge-3"]


def test_the_index_refuses_a_raw_second_live_row_of_a_held_name(backend, scopes):
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")

    with pytest.raises(sqlite3.IntegrityError):
        with closing(sqlite3.connect(path)) as conn, conn:
            _raw_room(conn, "bypass", "Lounge")
    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["kept"]

    # A dead row's name is not held: with 'kept' disbanded the same raw insert of a live row lands.
    rooms.disband_room(placement="profile", room_id="kept", expected_gateway_id="gw", expected_epoch=1, now=NOW + 1.0)
    with closing(sqlite3.connect(path)) as conn, conn:
        _raw_room(conn, "successor", "Lounge", created_at=NOW + 2.0)
    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["successor"]


def test_a_store_that_already_holds_duplicate_live_names_stays_open_and_defers_the_index(backend, scopes, caplog):
    # Two live rows of one name is the drift this index exists to prevent, and stores holding it exist:
    # clients minted same-name twins freely before the guard. Upgrading such a store must not brick it --
    # a rooms store that refuses to open reads as total data loss -- while the drift must not grow.
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")  # out of band, as drift would be: a same-name pair lands
        _raw_room(conn, "drift", "Lounge", created_at=NOW + 0.5)

    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        # Both twins still answer to the name, newest first -- exactly what a reader saw before the upgrade.
        assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["drift", "kept"]
        # And the name still refuses a fresh twin at the verb.
        with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
            rooms.create_room(placement="profile", room_id="taker", name="Lounge", members=[],
                              authority_gateway_id="gw", now=NOW + 1.0)
    assert LIVE_NAME_INDEX not in _indexes(path)
    # The deferred store warns once per process, not per verb.
    warnings = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1 and LIVE_NAME_INDEX in warnings[0]


def test_the_deferred_index_builds_itself_once_the_store_can_hold_it(backend, scopes):
    # Clearing the duplicates stays the operator's decision; the schema never rewrites their rows. Once the
    # store admits the index -- here, by a Disband -- the next rooms verb finds it not current and builds it.
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")
        _raw_room(conn, "drift", "Lounge", created_at=NOW + 0.5)

    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["drift", "kept"]
    assert LIVE_NAME_INDEX not in _indexes(path)

    rooms.disband_room(placement="profile", room_id="drift", expected_gateway_id="gw", expected_epoch=1,
                       now=NOW + 1.0)

    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["kept"]
    assert LIVE_NAME_INDEX in _indexes(path)
    # The backstop is live again: a raw write that bypasses the verb is refused by SQLite itself.
    with pytest.raises(sqlite3.IntegrityError):
        with closing(sqlite3.connect(path)) as conn, conn:
            _raw_room(conn, "bypass", "Lounge", created_at=NOW + 2.0)


def test_create_room_refuses_a_held_name_with_the_conflict_error(backend, scopes):
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)

    with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
        rooms.create_room(placement="profile", room_id="taker", name="Lounge", members=[],
                          authority_gateway_id="gw", now=NOW + 1.0)
    assert [room["room_id"] for room in rooms.list_rooms(placement="profile")] == ["kept"]


def test_rename_room_refuses_a_held_name_with_the_conflict_error(backend, scopes):
    # Rename is a third way a room gets its name, and it answers with the same typed refusal as
    # create and promote: a raw store error would reach the operator as a mystery.
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    rooms.create_room(placement="profile", room_id="other", name="Kitchen", members=[],
                      authority_gateway_id="gw", now=NOW + 1.0)

    with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
        rooms.rename_room(placement="profile", room_id="other", event_id="r1", name="Lounge", now=NOW + 2.0)
    assert sorted((room["room_id"], room["name"]) for room in rooms.list_rooms(placement="profile")) == \
        [("kept", "Lounge"), ("other", "Kitchen")]

    # A disbanded room's name is free: the rename lands once the holder is gone.
    rooms.disband_room(placement="profile", room_id="kept", expected_gateway_id="gw", expected_epoch=1,
                       now=NOW + 3.0)
    renamed = rooms.rename_room(placement="profile", room_id="other", event_id="r2", name="Lounge", now=NOW + 4.0)
    assert renamed["name"] == "Lounge"


def test_a_deferred_store_refuses_a_rename_onto_a_held_name(backend, scopes):
    # A deferred store is guarded only by the refusals at the verbs -- the index is not there to
    # backstop them -- so rename must refuse there too, not fork the held name in silence.
    rooms = backend.open(scopes["a"]).hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    rooms.create_room(placement="profile", room_id="kitchen", name="Kitchen", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")  # out of band, as drift would be: a same-name pair lands
        _raw_room(conn, "drift", "Lounge", created_at=NOW + 0.5)
    assert LIVE_NAME_INDEX not in _indexes(path)

    with pytest.raises(RoomConflictError, match="a live room with this name already exists"):
        rooms.rename_room(placement="profile", room_id="kitchen", event_id="r1", name="Lounge", now=NOW + 1.0)
    assert {room["room_id"] for room in rooms.list_rooms(placement="profile")} == {"kept", "drift", "kitchen"}
    assert LIVE_NAME_INDEX not in _indexes(path)


def test_a_deferred_store_refuses_a_hand_off_copy_onto_a_held_name(backend, scopes):
    # The hand-off copy is guarded by its own row check, not by the index: on a store whose index is
    # deferred -- where the merge lands -- the copy must refuse a fenced live room of a held name
    # too, and leave the profile as it was (the refusal the reference repo models unconditionally).
    store = backend.open(scopes["a"])
    rooms = store.hosted_rooms
    rooms.create_room(placement="profile", room_id="kept", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    path = rooms._files.path("profile")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"DROP INDEX {LIVE_NAME_INDEX}")  # out of band, as drift would be: a same-name pair lands
        _raw_room(conn, "drift", "Lounge", created_at=NOW + 0.5)
    assert LIVE_NAME_INDEX not in _indexes(path)
    # Each placement file holds one live room per name: until the copy merges the two placements,
    # the shared store may legitimately answer to a name the profile's live rooms hold.
    rooms.create_room(placement="shared", room_id="fork", name="Lounge", members=[],
                      authority_gateway_id="gw", now=NOW)
    store.hosted_room_replicas.demote_room(placement="shared", room_id="fork", observed_gateway_id="handoff",
                                           observed_epoch=2, local_gateway_id="gw", now=NOW + 1.0)

    with pytest.raises(PermanentStoreError, match="hosted_rooms.name"):
        rooms.import_fenced_rooms(epoch=None, room_ids=frozenset({"fork"}), owner="alice", local_gateway_id="gw",
                                  handoff_gateway_id="handoff", now=NOW + 2.0)
    # The refusal leaves the profile as it was: no second live row lands and the room stays unowned.
    assert {room["room_id"] for room in rooms.list_rooms(placement="profile")} == {"kept", "drift"}
    assert rooms.owner("fork") is None
    assert LIVE_NAME_INDEX not in _indexes(path)  # the refused copy changes nothing, the deferral stands
