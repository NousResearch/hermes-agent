"""sqlite-v2 hosted rooms core: the hosted-room tables the holder's open hook creates in ``state.db``, the holder
adapter's two files, the room (``replace_members`` included), replica and policy repositories, their statement counts
and their access paths on hosted-seeded stores.

The behaviour every backend shares is the contract suites' (``tests/contracts/gateway/test_hosted_*``); the cases here
hold what is sqlite-v2's own: where the rows live, how the tables come to exist, and what each verb costs.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import FenceStale, PermanentStoreError, StoreUnavailable
from persistence.core import io_guard
from persistence.conversation.sessions import TitleConflict
from persistence.gateway.hosted_rooms import (
    EventConflictError, HostedMemberGuard, HostedOwnerClaim, HostedRoomRefusal, HostedTaskIdentity, ReplicaPage,
    RoomMembershipBusyError, RoomMembershipConflictError, RoomMembershipIdentityError,
)
from persistence.sqlite_v2 import _holder, _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, SQLiteV2Store
from persistence.sqlite_v2.gateway import _hosted_schema, _hosted_store, hosted_rooms as hosted_rooms_module
from persistence.sqlite_v2.gateway._hosted_store import HostedRow, open_read_only, shared_state_path
from session_rules.hosted_tasks import normalize_task_payload
from tests.persistence_sqlite_v2.test_query_plans import (
    CLI, STATES, Planner, _analyze, _checkpoint, _copy_store, _fresh_store, cli_plans, is_write, judge, program_flags,
    programs_of, query_of,
)
from tests.persistence_sqlite_v2 import statement_counting

MEMBERS = [{"member_id": "m1", "profile": "p1"}, {"member_id": "m2", "profile": "p2"}]
USER = {"kind": "user", "id": "u1"}
HOSTED_MODULES = ("persistence.sqlite_v2.gateway._hosted_schema", "persistence.sqlite_v2.gateway._hosted_common",
                  "persistence.sqlite_v2.gateway.hosted_rooms", "persistence.sqlite_v2.gateway.hosted_room_replicas",
                  "persistence.sqlite_v2.gateway.hosted_room_policy")


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profiles" / "p"           # a named profile: its shared file is tmp_path/shared-state.db
    path.mkdir(parents=True)
    return path


@contextmanager
def _backend(home: Path, *, read_only: bool = False) -> Iterator[SQLiteV2Store]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=read_only)
    try:
        yield backend.open(scope)
    finally:
        backend.close()


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    with _backend(home) as handle:
        yield handle


@contextmanager
def counted(handle: SQLiteV2Store) -> Iterator[list[str]]:
    """The counted statements (no transaction control, no PRAGMA) ``handle``'s holder runs in the block."""
    holder = handle.holder()
    seen: list[str] = []

    def observe(source: _holder.StoreHolder, sql: str, _many: bool) -> None:
        if source is holder:
            seen.append(sql)

    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


def _raw(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    with closing(sqlite3.connect(str(path))) as conn:
        return conn.execute(sql, params).fetchall()


def _epoch(handle: SQLiteV2Store) -> int:
    def begin(conn: Any) -> int:
        return int(conn.execute("INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, "
                                "'test', 0 FROM epochs RETURNING epoch").fetchone()[0])
    return handle.holder().write(begin)


def _room(handle: SQLiteV2Store, room_id: str = "room", *, placement: str = "profile", now: float = 100.0,
          owner: HostedOwnerClaim | None = None) -> dict:
    return dict(handle.hosted_rooms.create_room(placement=placement, room_id=room_id, name=room_id, members=MEMBERS,
                                                authority_gateway_id="gw", owner=owner, now=now))


def _say(handle: SQLiteV2Store, room_id: str, n: int, *, placement: str = "profile", thread: str = "t1") -> dict:
    return dict(handle.hosted_rooms.append_event(
        placement=placement, room_id=room_id, event_id=f"user:{room_id}:{n}", kind="message.user", actor=USER,
        payload={"text": f"message {n}", "thread_id": thread}, authority_gateway_id="gw", authority_epoch=1,
        now=100.0 + n))


# ------------------------------------------------------------------ the tables and the adapter

def test_the_open_hook_creates_every_hosted_table_strict_in_state_db(store: SQLiteV2Store, home: Path):
    store.ready()
    tables = {row[1]: row for row in _raw(home / "state.db", "PRAGMA table_list")}
    for table, columns in _hosted_schema.TABLE_COLUMNS.items():
        assert tables[table][5] == 1, f"{table} is not STRICT"
        assert tuple(row[1] for row in _raw(home / "state.db", f"PRAGMA table_info({table})")) == columns
    assert not (home.parent.parent / "shared-state.db").exists()            # only a shared verb opens the shared file
    assert _raw(home / "state.db", "SELECT COUNT(*) FROM migrations") == [(0,)]   # no bookkeeping row is written


def test_a_holder_the_hook_missed_creates_the_tables_before_its_first_verb(home: Path,
                                                                            monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_holder, "_open_hooks", [])
    with _backend(home) as handle:
        handle.ready()
        assert _raw(home / "state.db", "SELECT name FROM sqlite_master WHERE name = 'hosted_rooms'") == []
        assert handle.hosted_rooms.list_rooms(placement="profile") == []
        assert _raw(home / "state.db", "SELECT name FROM sqlite_master WHERE name = 'hosted_rooms'") == [
            ("hosted_rooms",)]


def test_a_store_whose_tables_exist_runs_only_the_presence_probe_on_open(home: Path):
    with _backend(home) as handle:
        handle.ready()
    _registry.close_all()
    seen: list[str] = []

    def observe(_source: Any, sql: str, _many: bool) -> None:
        seen.append(sql)

    statement_counting.add_statement_observer(observe)
    try:
        with _backend(home) as handle:
            handle.ready()
    finally:
        statement_counting.remove_statement_observer(observe)
    assert seen == [sql_registry.get("hosted.schema.present").sql]


def test_a_read_only_store_reads_rooms_and_refuses_hosted_writes(home: Path):
    with _backend(home) as handle:
        _room(handle)
    _registry.close_all()
    with _backend(home, read_only=True) as handle:
        assert [room["room_id"] for room in handle.hosted_rooms.list_rooms(placement="profile")] == ["room"]
        with pytest.raises(PermanentStoreError):
            _room(handle, "other")
        # A read-only handle never creates the shared file: reading a missing one is unavailable.
        with pytest.raises(StoreUnavailable):
            handle.hosted_rooms.list_rooms(placement="shared")
    assert not shared_state_path(home).exists()


@pytest.mark.parametrize("placement", ["profile", "shared"])
def test_a_locked_file_does_not_stall_a_read_only_handle_past_its_read_patience(home: Path, placement: str):
    """A read-only handle reads hosted rooms with its own read patience, not the 10 s hosted wait (main 696ffe107d5;
    ported from ``tests/tui_gateway/test_change_watcher.py::test_locked_store_does_not_stall_the_watcher_or_replace_the_store_error``,
    whose ``profile`` and ``shared`` probes read through this path)."""
    import time

    from persistence import StoreContention

    with _backend(home) as handle:
        handle.holder()
        _room(handle, placement=placement)
    _registry.close_all()
    locked = shared_state_path(home) if placement == "shared" else home / "state.db"
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True, read_patience_s=0.05)
    try:
        handle = backend.open(scope)
        with closing(sqlite3.connect(locked)) as lock:
            # Both files are WAL, where BEGIN EXCLUSIVE alone never blocks a reader: an exclusive locking mode does.
            lock.execute("PRAGMA locking_mode = EXCLUSIVE")
            lock.execute("BEGIN EXCLUSIVE")
            start = time.monotonic()
            with pytest.raises(StoreContention):       # the handle's first read opens its reader under the lock
                handle.hosted_room_driver.room_change_rows(placement=placement)
            assert time.monotonic() - start < 2.0
        assert list(handle.hosted_room_driver.room_change_rows(placement=placement)) == ["room"]
    finally:
        backend.close()


def test_rows_read_by_name_and_index_and_compare_by_value():
    row = HostedRow({"a": 0, "b": 1}, (1, "x"))
    assert (row["a"], row[1], row.keys(), tuple(row), len(row)) == (1, "x", ["a", "b"], (1, "x"), 2)
    assert row == (1, "x") and row == HostedRow({"c": 0, "d": 1}, (1, "x"))
    with pytest.raises(KeyError):
        row["missing"]


def test_a_shared_file_of_an_older_layout_is_refused_and_left_alone(store: SQLiteV2Store, home: Path):
    shared = shared_state_path(home)
    with closing(sqlite3.connect(str(shared))) as conn:
        conn.execute("CREATE TABLE hosted_rooms (room_id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        conn.commit()
    with pytest.raises(PermanentStoreError, match="older hosted_rooms layout"):
        store.hosted_rooms.list_rooms(placement="shared")
    assert [row[1] for row in _raw(shared, "PRAGMA table_info(hosted_rooms)")] == ["room_id", "name"]


def test_a_shared_file_from_before_links_named_their_connection_gains_the_column(store: SQLiteV2Store, home: Path):
    """As main's provider does on its own open of such a file (main 1b2d8e679a)."""
    shared = shared_state_path(home)
    with closing(sqlite3.connect(str(shared))) as conn:
        _hosted_schema.ensure_shared(conn)
        conn.execute("ALTER TABLE hosted_room_links DROP COLUMN connection_id")
        conn.execute("INSERT INTO hosted_room_links VALUES "
                     "('room', 'm1', 'https://peer', 'p', 'grant', '{}', 'scope', 'trace', 'tls', 'ready', 1.0)")
        conn.commit()
    (link,) = store.hosted_room_peers.list_room_link_records(placement="shared")
    assert (link["member_id"], link["connection_id"]) == ("m1", "")


class _Recorder:
    """A raw connection that records the statements run on it."""

    def __init__(self, conn: sqlite3.Connection, seen: list[str]) -> None:
        self._conn, self._seen = conn, seen

    def execute(self, sql: str, params: Any = ()) -> Any:
        self._seen.append(sql)
        return self._conn.execute(sql, params)

    def close(self) -> None:
        self._conn.close()


def test_raw_read_only_connections_never_checkpoint_and_run_registered_statements(store: SQLiteV2Store,
                                                                                  monkeypatch: pytest.MonkeyPatch):
    flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
    store.ready()
    with closing(open_read_only(Path(store.store_path), 0.05)) as conn:
        assert flag is None or conn.getconfig(flag) is True
    epoch = _epoch(store)
    _room(store, "desk", placement="shared")
    store.hosted_room_replicas.demote_room(placement="shared", room_id="desk", observed_gateway_id="hand",
                                           observed_epoch=2, local_gateway_id="gw", now=110.0)
    seen: list[str] = []

    def recording(path: Path, timeout: float) -> _Recorder:
        return _Recorder(open_read_only(path, timeout), seen)

    monkeypatch.setattr(_hosted_store, "open_read_only", recording)
    monkeypatch.setattr(hosted_rooms_module, "open_read_only", recording)
    assert store.hosted_rooms.import_fenced_rooms(epoch=epoch, room_ids={"desk"}, owner="alice", local_gateway_id="gw",
                                                  handoff_gateway_id="hand", now=200.0) == 1
    assert store.hosted_rooms.probe_hosted_room(placement="profile", room_id="desk") is True
    assert store.hosted_rooms.probe_room_owner("desk") is True
    assert seen and all(sql_registry.is_registered(sql) for sql in seen), seen


def test_raw_connections_check_the_memory_lock_guard(store: SQLiteV2Store, monkeypatch: pytest.MonkeyPatch):
    _room(store, "desk", placement="shared")
    monkeypatch.setattr(io_guard, "_mode", "raise")
    with io_guard.MemoryLock("test.v2.hosted"):
        for verb in (lambda: store.hosted_rooms.list_rooms(placement="shared"),
                     lambda: store.hosted_rooms.probe_hosted_room(placement="shared", room_id="desk"),
                     lambda: _room(store, "other", placement="shared")):
            with pytest.raises(io_guard.StorageIOUnderMemoryLock):
                verb()


def test_the_shared_file_takes_rooms_of_an_older_root_layout_with_mains_defaults(tmp_path: Path):
    # An install root whose state.db predates the authority and actor columns; the profile's store is sqlite-v2.
    with closing(sqlite3.connect(str(tmp_path / "state.db"))) as legacy:
        legacy.execute("CREATE TABLE hosted_rooms (room_id TEXT PRIMARY KEY, name TEXT NOT NULL, members_json TEXT "
                       "NOT NULL, next_seq INTEGER NOT NULL, revision INTEGER NOT NULL, created_at REAL NOT NULL, "
                       "updated_at REAL NOT NULL, disbanded_at REAL)")
        legacy.execute("CREATE TABLE hosted_room_events (room_id TEXT NOT NULL, seq INTEGER NOT NULL, event_id TEXT "
                       "NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL, created_at REAL NOT NULL, "
                       "PRIMARY KEY (room_id, seq))")
        legacy.execute("INSERT INTO hosted_rooms VALUES ('room-1', 'Room', ?, 2, 1, 1, 1, NULL)",
                       (json.dumps(MEMBERS),))
        legacy.execute("INSERT INTO hosted_room_events VALUES ('room-1', 1, 'e1', 'message.user', '{}', 1)")
        legacy.commit()
    home = tmp_path / "profiles" / "p"
    home.mkdir(parents=True)
    with _backend(home) as handle:
        rooms = handle.hosted_rooms.list_rooms(placement="shared")
        assert [(room["room_id"], room["authority_gateway_id"], room["authority_epoch"]) for room in rooms] == [
            ("room-1", "legacy", 1)]
        event = handle.hosted_rooms.read_events(placement="shared", room_id="room-1")["events"][0]
        assert event["actor"] == {"kind": "system", "id": "legacy"}
    assert _raw(tmp_path / "shared-state.db", "SELECT event_bytes > 0 FROM hosted_rooms") == [(1,)]


def test_the_shared_file_takes_its_pre_isolation_rooms_once(tmp_path: Path):
    # The install's root profile: shared-state.db sits beside the state.db it imports from.
    root = tmp_path / "root #1"            # a URI-special character in the install path
    root.mkdir()
    with _backend(root) as handle:
        _room(handle, "early")
        _say(handle, "early", 1)
        assert [room["room_id"] for room in handle.hosted_rooms.list_rooms(placement="shared")] == ["early"]
        assert handle.hosted_rooms.read_events(placement="shared", room_id="early")["latest_seq"] == 1
        _room(handle, "late")
        # The import ran once: a room the root store gains later is not copied by a later open.
        assert [room["room_id"] for room in handle.hosted_rooms.list_rooms(placement="shared")] == ["early"]
    assert _raw(root / "shared-state.db", "SELECT source, rooms FROM hosted_room_legacy_imports") == [("state.db", 1)]


# ------------------------------------------------------------------ member sessions, owners, member homes

def test_a_member_session_is_an_owned_hidden_bot_room_session(store: SQLiteV2Store, home: Path):
    rooms = store.hosted_rooms
    assert rooms.ensure_room_member_session(session_id="s1", title="Room · m1") == "s1"
    assert _raw(home / "state.db", "SELECT owner_principal_id, created_via, title, title_source FROM sessions "
                "WHERE id = 's1'") == [("hermes:local", "bot_room", "Room · m1", "user")]
    assert _raw(home / "state.db", "SELECT source FROM session_origins WHERE session_id = 's1'") == [("bot_room",)]
    assert _raw(home / "state.db", "SELECT principal_id, hidden FROM session_views WHERE session_id = 's1'") == [
        ("hermes:local", 1)]
    # The same session and title replays; another title on it, or its title on another session, is refused.
    assert rooms.ensure_room_member_session(session_id="s1", title="Room · m1") == "s1"
    with pytest.raises(HostedRoomRefusal):
        rooms.ensure_room_member_session(session_id="s1", title="Other")
    with pytest.raises(HostedRoomRefusal):
        rooms.ensure_room_member_session(session_id="s2", title="Room · m1")
    assert _raw(home / "state.db", "SELECT COUNT(*) FROM sessions") == [(1,)]


def test_a_member_session_belongs_to_the_profiles_own_principal(store: SQLiteV2Store, home: Path):
    def seed(conn: Any) -> None:
        conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:alice', 'person', 0)")
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                     "VALUES ('mine', 'uid:alice', 'cli', 50)")
    store.holder().write(seed)
    store.hosted_rooms.ensure_room_member_session(session_id="s1", title="Room · m1")
    assert _raw(home / "state.db", "SELECT owner_principal_id FROM sessions WHERE id = 's1'") == [("uid:alice",)]
    assert _raw(home / "state.db", "SELECT principal_id, hidden FROM session_views WHERE session_id = 's1'") == [
        ("uid:alice", 1)]


def test_labelling_a_room_session_titles_and_hides_it_under_the_epoch(store: SQLiteV2Store, home: Path):
    rooms = store.hosted_rooms
    epoch = _epoch(store)
    rooms.ensure_room_member_session(session_id="held", title="Taken")
    rooms.ensure_room_member_session(session_id="s", title="Before")
    store.holder().write(lambda conn: conn.execute("UPDATE session_views SET hidden = 0 WHERE session_id = 's'"))
    rooms.label_room_session(epoch=epoch, session_id="s", title="After")
    assert _raw(home / "state.db", "SELECT s.title, v.hidden FROM sessions s JOIN session_views v ON v.session_id = "
                "s.id WHERE s.id = 's'") == [("After", 1)]
    with pytest.raises(TitleConflict) as conflict:
        rooms.label_room_session(epoch=epoch, session_id="s", title="Taken")
    assert conflict.value.holder == "held"
    with pytest.raises(FenceStale):
        rooms.label_room_session(epoch=epoch + 1, session_id="s", title="Later")
    assert _raw(home / "state.db", "SELECT title FROM sessions WHERE id = 's'") == [("After",)]


def test_owner_and_member_home_keys_stay_inside_their_prefix(store: SQLiteV2Store, home: Path):
    rooms = store.hosted_rooms
    epoch = _epoch(store)
    _room(store, "r", owner=HostedOwnerClaim(epoch, "alice", rule=None))
    _room(store, "r2", owner=HostedOwnerClaim(epoch, "alice", rule=None))
    # Neighbours of the owner prefix in key order belong to nobody's rooms.
    store.holder().write(lambda conn: conn.executemany("INSERT INTO state_meta(key, value) VALUES (?, ?)", [
        ("gateway.hosted.owner.v1;x", "z"), ("gateway.hosted.owner.v0:y", "z"), ("gateway.hosted.owner.v1", "z")]))
    assert rooms.owned_rooms() == frozenset({"r", "r2"})
    for room_id, member_id, home_id in (("r", "m1", "h1"), ("r", "m1", "h2"), ("r", "m10", "h3"), ("r2", "m1", "h4")):
        rooms.record_member_home(room_id=room_id, member_id=member_id, home=home_id)
    rooms.record_attempt_home(room_id="r", member_id="m1", task_id="t", generation=1, home="ha")
    rooms.record_attempt_home(room_id="r2", member_id="m1", task_id="t", generation=1, home="hb")
    assert rooms.member_homes(room_id="r", member_id="m1") == ("h1", "h2")
    assert rooms.member_homes(room_id="r", member_id="m10") == ("h3",)
    # Disbanding r forgets r's homes and attempt homes only (not r2's, whose key shares r's leading characters).
    rooms.disband_room(placement="profile", room_id="r", expected_gateway_id="gw", expected_epoch=1, now=200.0)
    assert rooms.member_homes(room_id="r", member_id="m1") == ()
    assert rooms.attempt_home(room_id="r", member_id="m1", task_id="t", generation=1) is None
    assert rooms.member_homes(room_id="r2", member_id="m1") == ("h4",)
    assert rooms.attempt_home(room_id="r2", member_id="m1", task_id="t", generation=1) == "hb"
    assert rooms.owner("r") == "alice"                                      # ownership survives the disband


def _seed_task(handle: SQLiteV2Store, *, status: str, generation: int = 1, profile: str = "p1",
               member: str = "m1") -> HostedTaskIdentity:
    _payload, encoded, digest = normalize_task_payload(
        {"target_profile": profile, "prompt": "go", "source_event_seq": 1, "target_member_id": member})
    handle.holder().write(lambda conn: conn.execute(
        "INSERT INTO hosted_room_driver_tasks (room_id, task_id, thread_id, turn_id, source_event_seq, payload_json, "
        "payload_digest, status, execution_generation, created_at, updated_at) VALUES ('room', 'task-1', 'thread-1', "
        "'turn-1', 1, ?, ?, ?, ?, 0, 0)", (encoded, digest, status, generation)))
    return HostedTaskIdentity("room", "task-1", "thread-1", "turn-1")


@pytest.mark.parametrize("status,operation,generation,expected", [
    ("running", "submit", 1, True), ("running", "control", 1, True), ("stopping", "control", 1, True),
    ("stopping", "submit", 1, False), ("queued", "control", 1, False), ("running", "submit", 2, False),
])
def test_the_member_check_reads_the_driver_task_row(store: SQLiteV2Store, status, operation, generation, expected):
    epoch = _epoch(store)
    _room(store, owner=HostedOwnerClaim(epoch, "alice", rule=None))
    _say(store, "room", 1)
    task = _seed_task(store, status=status)
    guard = HostedMemberGuard(room_id="room", owner="alice", gateway_id="gw", authority_epoch=1, member_id="m1",
                              profile="p1", home_current=True, task=task, generation=generation)
    assert store.hosted_rooms.member_authorized(guard, epoch=epoch, operation=operation) is expected
    with pytest.raises(FenceStale):
        store.hosted_rooms.member_authorized(guard, epoch=epoch + 1, operation=operation)


# ------------------------------------------------------------------ the roster swap

def test_replace_members_swaps_the_roster_under_revision_and_cursor(store: SQLiteV2Store):
    rooms = store.hosted_rooms
    seated = [{**member, "handle": member["member_id"]} for member in MEMBERS]
    room = dict(rooms.create_room(placement="profile", room_id="room", name="room", members=seated,
                                  authority_gateway_id="gw", now=100.0))
    new = [*seated, {"member_id": "m3", "profile": "p3", "handle": "m3"}]

    def swap(event_id: str = "members:1", members=new, revision: int = 1, latest: int = 0, ready: bool = True):
        return rooms.replace_members(placement="profile", room_id="room", event_id=event_id, members=members,
                                     expected_revision=revision, expected_latest_seq=latest,
                                     authority_gateway_id="gw", authority_epoch=room["authority_epoch"], ready=ready)

    with pytest.raises(RoomMembershipBusyError):
        swap(ready=False)
    with pytest.raises(RoomMembershipConflictError):
        swap(revision=2)
    swapped = swap()
    assert (swapped["members"], swapped["revision"], swapped["latest_seq"]) == (new, 2, 1)
    assert swap()["idempotent"] is True                                    # the same event replays
    with pytest.raises(EventConflictError):
        swap(members=seated)
    event = rooms.event_by_id(placement="profile", room_id="room", event_id="members:1")
    assert event["kind"] == "room.members_changed" and event["payload"]["previous_members"] == seated
    # A seat that changes profile under the same member id is an identity edit main refuses.
    with pytest.raises(RoomMembershipIdentityError):
        swap(event_id="members:2", members=[{**seated[0], "profile": "other"}, *new[1:]], revision=2, latest=1)
    assert rooms.room_state(placement="profile", room_id="room")["members"] == new


# ------------------------------------------------------------------ replicas and the policy checkpoint

def test_a_promoted_replica_becomes_a_local_room_with_its_history(store: SQLiteV2Store):
    events = tuple({"seq": n, "event_id": f"e{n}", "kind": "message.user", "actor": USER,
                    "payload": {"text": str(n), "thread_id": "t"}, "authority_epoch": 1, "created_at": float(n)}
                   for n in (1, 2))
    page = ReplicaPage(authority_gateway_id="remote", authority_epoch=1, events=events, latest_seq=2)
    replicas = store.hosted_room_replicas
    stored = replicas.ingest_page(placement="profile", room_id="room", room_name="Room",
                                  members_json=json.dumps(MEMBERS), page=page, now=10.0)
    assert (stored["stored_seq"], stored["ingested"], stored["caught_up"]) == (2, 2, True)
    promoted = replicas.promote_replica(placement="profile", room_id="room", local_gateway_id="gw", now=20.0)
    assert (promoted["authority_epoch"], promoted["claim_seq"]) == (2, 3)
    log = store.hosted_rooms.read_events(placement="profile", room_id="room")
    assert [event["kind"] for event in log["events"]] == ["message.user", "message.user", "authority.claimed"]
    assert _raw(Path(store.store_path), "SELECT COUNT(*) FROM hosted_room_replica_events") == [(0,)]


def test_the_policy_snapshot_projects_the_oldest_open_discussion(store: SQLiteV2Store):
    _room(store)
    for n in range(1, 4):
        _say(store, "room", n, thread="t1" if n < 3 else "t2")
    snapshot = store.hosted_room_policy.snapshot(placement="profile", room_id="room", latest_seq=3)
    assert snapshot.through_seq == 3
    # t1 is the oldest open thread: its newest message's discussion with t1's transcript, nothing of t2.
    assert [event["seq"] for event in snapshot.events] == [1, 2]
    again = store.hosted_room_policy.snapshot(placement="profile", room_id="room", latest_seq=3)
    assert again == snapshot                                                # the cursor applied each event once


# ------------------------------------------------------------------ statement counts

def test_an_append_costs_the_same_statements_whatever_the_log_holds(store: SQLiteV2Store):
    _room(store)
    counts = []
    for n in range(1, 41):
        with counted(store) as seen:
            _say(store, "room", n)
        counts.append(len(seen))
    assert len(set(counts)) == 1 and counts[0] <= 8, counts


def test_reads_are_one_statement_each(store: SQLiteV2Store):
    epoch = _epoch(store)
    _room(store, owner=HostedOwnerClaim(epoch, "alice", rule=None))
    _say(store, "room", 1)
    rooms = store.hosted_rooms
    for read in (lambda: rooms.list_rooms(placement="profile"), lambda: rooms.owner("room"), rooms.owned_rooms,
                 lambda: rooms.event_by_id(placement="profile", room_id="room", event_id="user:room:1"),
                 lambda: rooms.latest_event_payload(placement="profile", room_id="room", kind="message.user"),
                 lambda: rooms.transport_binding("s")):
        with counted(store) as seen:
            read()
        assert len(seen) == 1, seen


@pytest.mark.parametrize("disbanded", [2, 12])
def test_a_purge_takes_one_short_transaction_per_room_with_a_gap_between(store: SQLiteV2Store, disbanded: int,
                                                                          monkeypatch: pytest.MonkeyPatch):
    rooms = store.hosted_rooms
    for n in range(disbanded):
        _room(store, f"r{n}")
        rooms.disband_room(placement="profile", room_id=f"r{n}", expected_gateway_id="gw", expected_epoch=1,
                           now=100.0)
    writes, gaps = [], []
    original = _holder.StoreHolder.write
    monkeypatch.setattr(_holder.StoreHolder, "write", lambda self, fn, **kw: writes.append(1) or original(self, fn, **kw))
    monkeypatch.setattr(hosted_rooms_module.time, "sleep", gaps.append)
    with counted(store) as seen:
        assert rooms.prune_disbanded_rooms(placement="profile", now=100.0 + 400 * 86400) == disbanded
    # One candidate read (V2GC-N4: the retention and cap selections are one statement, was two), then per room its
    # check, its retirement and 14 table purges in a transaction of its own.
    assert len(seen) == 1 + 16 * disbanded, seen
    assert len(writes) == disbanded and gaps == [hosted_rooms_module.MAINTENANCE_GAP_S] * (disbanded - 1)
    assert rooms.list_rooms(placement="profile", include_disbanded=True) == []
    assert _raw(Path(store.store_path), "SELECT COUNT(*) FROM hosted_room_retired_ids") == [(disbanded,)]


def test_a_full_file_rolls_the_write_back_purges_and_runs_it_once_more(store: SQLiteV2Store,
                                                                       monkeypatch: pytest.MonkeyPatch):
    rooms = store.hosted_rooms
    for room_id in ("old", "live"):
        _room(store, room_id)
        _say(store, room_id, 1)
    rooms.disband_room(placement="profile", room_id="old", expected_gateway_id="gw", expected_epoch=1, now=100.0)
    used = _raw(Path(store.store_path), "SELECT SUM(event_bytes) FROM hosted_rooms")[0][0]
    # A gateway budget the next message only fits once the disbanded room's bytes are gone.
    monkeypatch.setattr(hosted_rooms_module, "MAX_GATEWAY_EVENT_BYTES", used + 10)
    _say(store, "live", 2)
    assert [room["room_id"] for room in rooms.list_rooms(placement="profile", include_disbanded=True)] == ["live"]
    monkeypatch.setattr(hosted_rooms_module, "MAX_GATEWAY_EVENT_BYTES", 1)
    with pytest.raises(hosted_rooms_module.HostedRoomError, match="storage is full"):
        _say(store, "live", 3)
    assert rooms.read_events(placement="profile", room_id="live")["latest_seq"] == 2


def test_a_page_reads_the_room_and_its_events_in_one_snapshot(store: SQLiteV2Store, monkeypatch: pytest.MonkeyPatch):
    _room(store)
    _say(store, "room", 1)
    page_sql = sql_registry.get("hosted.rooms.page").sql

    def append_behind(_source: Any, sql: str, _many: bool) -> None:
        if sql == page_sql:            # another writer commits between the room read and the page read
            with closing(sqlite3.connect(store.store_path)) as other:
                other.execute("INSERT INTO hosted_room_events VALUES ('room', 2, 'late', 'message.user', "
                              "'{\"kind\":\"user\",\"id\":\"u1\"}', 1, '{}', 0)")
                other.execute("UPDATE hosted_rooms SET next_seq = 3 WHERE room_id = 'room'")
                other.commit()

    statement_counting.add_statement_observer(append_behind)
    try:
        page = store.hosted_rooms.read_events(placement="profile", room_id="room")
    finally:
        statement_counting.remove_statement_observer(append_behind)
    assert (page["cursor"], page["latest_seq"], page["has_more"]) == (1, 1, False)


# ------------------------------------------------------------------ plans on hosted-seeded stores

def _hosted_statements() -> list[sql_registry.Statement]:
    return [s for s in sql_registry.all_statements() if s.module in HOSTED_MODULES and query_of(s.sql) is not None]


def _seed_hosted(directory: Path, *, rooms: int = 40, events: int = 25) -> None:
    """Rooms with logs, member homes, replicas and policy checkpoints through the repositories."""
    scope = persistence_assembly.profile_scope(home=directory)
    backend = SQLiteV2Backend({scope.hermes_home_key: directory / "state.db"})
    try:
        handle = backend.open(scope)
        epoch = _epoch(handle)
        for r in range(rooms):
            room_id = f"room{r}"
            _room(handle, room_id, owner=HostedOwnerClaim(epoch, "alice", rule=None))
            for n in range(1, events + 1):
                _say(handle, room_id, n, thread=f"t{n % 3}")
            handle.hosted_room_policy.snapshot(placement="profile", room_id=room_id, latest_seq=events)
            for member in ("m1", "m2"):
                handle.hosted_rooms.record_member_home(room_id=room_id, member_id=member, home=f"home-{r}")
                handle.hosted_rooms.record_attempt_home(room_id=room_id, member_id=member, task_id=f"task{r}",
                                                        generation=1, home=f"home-{r}")
    finally:
        backend.close()
        _registry.close_all()


def _disband_half(directory: Path) -> None:
    scope = persistence_assembly.profile_scope(home=directory)
    backend = SQLiteV2Backend({scope.hermes_home_key: directory / "state.db"})
    try:
        rooms = backend.open(scope).hosted_rooms
        for room in rooms.list_rooms(placement="profile"):
            if int(room["room_id"].removeprefix("room")) % 2 == 0:
                rooms.disband_room(placement="profile", room_id=room["room_id"], expected_gateway_id="gw",
                                   expected_epoch=1, now=100.0)
        rooms.prune_disbanded_rooms(placement="profile", now=100.0 + 400 * 86400)
    finally:
        backend.close()
        _registry.close_all()


@pytest.fixture(scope="module")
def hosted_stores(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("g2-hosted")
    prepared = _fresh_store(root / "prepared")
    seeded = _fresh_store(root / "seeded")
    _seed_hosted(seeded)
    _checkpoint(seeded)
    nostat1 = _copy_store(seeded, root / "nostat1")
    analyzed = _copy_store(seeded, root / "analyzed")
    _analyze(analyzed)
    after = _copy_store(analyzed, root / "after_bulk_delete")
    _disband_half(after)
    _checkpoint(after)
    _analyze(after)
    _registry.close_all()
    return {"prepared": prepared, "nostat1": nostat1, "analyzed": analyzed, "after_bulk_delete": after}


@pytest.fixture(scope="module")
def hosted_planners(hosted_stores: dict[str, Path]) -> Iterator[dict[str, Planner]]:
    built = {state: Planner(hosted_stores[state], ()) for state in STATES}
    yield built
    for planner in built.values():
        planner.close()


def test_the_hosted_states_hold_what_they_claim(hosted_stores: dict[str, Path]):
    def count(state: str, sql: str) -> int:
        return _raw(hosted_stores[state] / "state.db", sql)[0][0]

    assert count("prepared", "SELECT COUNT(*) FROM hosted_rooms") == 0
    assert count("nostat1", "SELECT COUNT(*) FROM hosted_room_events") == 40 * 25
    assert count("nostat1", "SELECT COUNT(*) FROM hosted_room_policy_cursors") == 40
    assert count("after_bulk_delete", "SELECT COUNT(*) FROM hosted_rooms") == 20
    assert count("after_bulk_delete", "SELECT COUNT(*) FROM hosted_room_retired_ids") == 20


def test_every_hosted_module_declares_statements():
    assert {s.module for s in _hosted_statements()} == set(HOSTED_MODULES)


@pytest.mark.parametrize("name", [s.name for s in _hosted_statements()])
def test_every_hosted_statement_plans_cleanly_on_hosted_seeded_states(name: str,
                                                                      hosted_planners: dict[str, Planner]):
    statement = sql_registry.get(name)
    sql = query_of(statement.sql)
    findings = {}
    for state in STATES:
        own, programs = hosted_planners[state].plan(sql)
        problems = judge(statement, own, programs)
        if problems:
            findings[state] = problems + [f"plan: {own + programs}"]
    assert not findings, f"{name}: {findings}"


@pytest.mark.parametrize("name", [s.name for s in _hosted_statements() if is_write(query_of(s.sql) or "")])
def test_every_hosted_write_fires_no_scanning_program_under_the_cli(name: str, hosted_planners: dict[str, Planner],
                                                                   hosted_stores: dict[str, Path],
                                                                   tmp_path_factory):
    if CLI is None:
        pytest.skip("the sqlite3 CLI is not on PATH: its .eqp trigger plans cannot be taken")
    sql = query_of(sql_registry.get(name).sql)
    root = tmp_path_factory.mktemp("g2-hosted-cli")
    findings = {}
    for state in ("prepared", "after_bulk_delete"):
        hosted_planners[state].plan(sql)
        copy = _copy_store(hosted_stores[state], root / state)
        own, full, errors = cli_plans(copy, hosted_planners[state].layouts[sql], (), sql)
        scans = program_flags(programs_of(own, full))
        if errors or scans:
            findings[state] = {"cli errors": errors, "program scans": scans, "plan": full}
    assert not findings, f"{name}: {findings}"
