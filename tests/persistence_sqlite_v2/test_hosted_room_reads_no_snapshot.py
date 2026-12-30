"""The hosted-room peer and policy reads that run one statement lend their ``state.db`` reader
without a snapshot, as ``routing.py`` and ``hosted_rooms.py`` already do; the reads that run two statements keep it.

The count is what the store's pooled readers trace (``set_trace_callback`` on each reader the measured holder lends), so
transaction control (``BEGIN``, ``ROLLBACK``) is counted here, unlike the holder's statement observers. Every changed
verb is also called with the snapshot forced back on (the previous form) on the same seeded store, on both placements,
and must answer the same value.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, replace
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import persistence_assembly
from persistence.gateway.hosted_rooms import RemoteRunIdentity, RemoteRunReceipt, RoomGrantClaims, RoomLinkRecord
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, SQLiteV2Store
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.gateway._hosted_store import HostedFiles, shared_state_path

MEMBERS = [{"member_id": "m1", "profile": "p1"}, {"member_id": "m2", "profile": "p2"}]
USER = {"kind": "user", "id": "u1"}
NOW = 200.0
CONTROL = ("BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE")


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profiles" / "p"           # a named profile: its shared file is tmp_path/shared-state.db
    path.mkdir(parents=True)
    return path


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        yield backend.open(scope)
    finally:
        backend.close()


@contextmanager
def traced(handle: SQLiteV2Store, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Every statement the holder's pooled readers run in the block, transaction control included."""
    holder = handle.holder()
    seen: list[str] = []
    checkout, checkin = StoreHolder._checkout, StoreHolder._checkin

    def tracing_checkout(self: StoreHolder, patience_s: float) -> sqlite3.Connection:
        conn = checkout(self, patience_s)
        if self is holder:
            conn.set_trace_callback(lambda sql: seen.append(" ".join(sql.split())))
        return conn

    def tracing_checkin(self: StoreHolder, conn: sqlite3.Connection, healthy: bool) -> None:
        if self is holder:
            conn.set_trace_callback(None)
        checkin(self, conn, healthy)

    with monkeypatch.context() as patch:
        patch.setattr(StoreHolder, "_checkout", tracing_checkout)
        patch.setattr(StoreHolder, "_checkin", tracing_checkin)
        yield seen


def control(statements: list[str]) -> list[str]:
    return [sql for sql in statements if sql.upper().startswith(CONTROL)]


def counted(statements: list[str]) -> list[str]:
    return [sql for sql in statements if not sql.upper().startswith((*CONTROL, "PRAGMA"))]


@contextmanager
def forced_snapshot(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every hosted-room read runs in one snapshot, whatever its verb passes: the form before this item."""
    read = HostedFiles.read

    def snapshot_read(self: HostedFiles, placement: Any, fn: Callable[..., Any], *, snapshot: bool = True) -> Any:
        return read(self, placement, fn, snapshot=True)

    with monkeypatch.context() as patch:
        patch.setattr(HostedFiles, "read", snapshot_read)
        yield


CLAIMS = RoomGrantClaims(room_id="room", home_install_id="home", authority_gateway_id="gw", authority_epoch=1,
                         member_id="m1", target_install_id="peer", target_profile="p1", issued_at=150.0)
RESERVED = RoomGrantClaims(room_id="room", home_install_id="home", authority_gateway_id="gw", authority_epoch=2,
                           member_id="m2", target_install_id="peer", target_profile="p2", issued_at=150.0)
RECEIPT = RemoteRunReceipt(room_id="room", home_install_id="home", authority_gateway_id="gw", authority_epoch=1,
                           member_id="m1", target_install_id="peer", target_profile="p1", task_id="task-1",
                           execution_generation=1, run_id="run-1", session_id="session-1")
IDENTITY = RemoteRunIdentity(**{name: value for name, value in asdict(RECEIPT).items()
                                 if name not in ("run_id", "session_id")})


def seed(handle: SQLiteV2Store, home: Path, placement: str) -> None:
    """One room with a link, an owed revoke, a revoked scope, a live reservation, a remote-run receipt and two policy
    publications, in the file ``placement`` names."""
    handle.hosted_rooms.create_room(placement=placement, room_id="room", name="room", members=MEMBERS,
                                    authority_gateway_id="gw", owner=None, now=100.0)
    handle.hosted_rooms.create_room(placement=placement, room_id="quiet", name="quiet", members=MEMBERS,
                                    authority_gateway_id="gw", owner=None, now=100.0)
    peers = handle.hosted_room_peers
    peers.upsert_room_link_record(placement=placement, max_links=8, record=RoomLinkRecord(
        room_id="room", member_id="m1", target_url="https://peer.example/rooms", target_profile="p1", grant="grant-1",
        catalog_json="[]", cancellation_scope_id="scope-1", trace_id="trace-1", transport_security="tls",
        status="ready", updated_at=100.0))
    peers.owe_room_grant_revoke(placement=placement, room_id="room", member_id="m2",
                                target_url="https://peer.example/rooms", grant="grant-2", expires_at=1000.0, now=NOW)
    peers.revoke_room_grant_scope(placement=placement, claims=CLAIMS, expires_at=1000.0, now=180.0)
    peers.reserve_peer_room(placement=placement, claims=RESERVED, expires_at=1000.0, now=NOW)
    peers.upsert_remote_run_receipt(placement=placement, receipt=RECEIPT, now=NOW)
    rows = (("room", "task-done", "turn.settled", 1, 1), ("room", "task-wait", "turn.deferred", 2, 2))
    sql = ("INSERT INTO hosted_room_policy_publications(room_id, task_id, kind, execution_generation, seq) "
           "VALUES (?, ?, ?, ?, ?)")
    if placement == "profile":
        handle.holder().write(lambda conn: conn.executemany(sql, rows))
    else:
        with closing(sqlite3.connect(str(shared_state_path(home)))) as conn, conn:
            conn.executemany(sql, rows)


def _peers(placement: str) -> list[tuple[str, Callable[[SQLiteV2Store], Any], Any]]:
    """(name, call, the value the seeded store answers) for each read item 8 changes, both outcomes of each."""
    def p(handle: SQLiteV2Store) -> Any:
        return handle.hosted_room_peers

    def policy(handle: SQLiteV2Store) -> Any:
        return handle.hosted_room_policy

    absent = replace(IDENTITY, task_id="nope")
    receipt = {**asdict(RECEIPT), "created_at": NOW, "updated_at": NOW}
    return [
        ("obligations.linked", lambda h: p(h).room_has_peer_obligations(placement=placement, room_id="room", now=NOW),
         True),
        ("obligations.none", lambda h: p(h).room_has_peer_obligations(placement=placement, room_id="quiet", now=NOW),
         False),
        ("revoked.covered", lambda h: p(h).room_grant_is_revoked(placement=placement, claims=CLAIMS, now=NOW), True),
        ("revoked.later_issue", lambda h: p(h).room_grant_is_revoked(
            placement=placement, claims=replace(CLAIMS, issued_at=190.0), now=NOW), False),
        ("revoked.other_scope", lambda h: p(h).room_grant_is_revoked(
            placement=placement, claims=replace(CLAIMS, member_id="m2"), now=NOW), False),
        ("current.live", lambda h: p(h).peer_room_grant_is_current(placement=placement, claims=RESERVED, now=NOW),
         True),
        ("current.expired", lambda h: p(h).peer_room_grant_is_current(placement=placement, claims=RESERVED,
                                                                       now=2000.0), False),
        ("receipt.stored", lambda h: p(h).remote_run_receipt(placement=placement, identity=IDENTITY), receipt),
        ("receipt.absent", lambda h: p(h).remote_run_receipt(placement=placement, identity=absent), None),
        ("published.terminal", lambda h: policy(h).publication_exists(
            placement=placement, room_id="room", task_id="task-done", status="settled", execution_generation=1),
         True),
        ("published.deferred", lambda h: policy(h).publication_exists(
            placement=placement, room_id="room", task_id="task-wait", status="deferred", execution_generation=2),
         True),
        ("published.none", lambda h: policy(h).publication_exists(
            placement=placement, room_id="room", task_id="task-wait", status="deferred", execution_generation=3),
         False),
    ]


@pytest.mark.parametrize("name", [name for name, _, _ in _peers("profile")])
def test_a_single_statement_read_of_state_db_issues_no_transaction_control(store, home, monkeypatch, name):
    seed(store, home, "profile")
    call = {n: c for n, c, _ in _peers("profile")}[name]
    call(store)                                                  # the capacity record and the reader pool warm up
    with traced(store, monkeypatch) as seen:
        call(store)
    assert control(seen) == [], seen
    assert len(counted(seen)) == 1, seen


@pytest.mark.parametrize("placement", ["profile", "shared"])
def test_each_changed_read_answers_what_the_snapshot_form_answers(store, home, monkeypatch, placement):
    seed(store, home, placement)
    for name, call, expected in _peers(placement):
        now = call(store)
        with forced_snapshot(monkeypatch):
            before = call(store)
        assert now == before == expected, name


def _policy_room(handle: SQLiteV2Store, placement: str = "profile") -> None:
    handle.hosted_rooms.create_room(placement=placement, room_id="room", name="room", members=MEMBERS,
                                    authority_gateway_id="gw", owner=None, now=100.0)
    for n in (1, 2, 3):
        handle.hosted_rooms.append_event(
            placement=placement, room_id="room", event_id=f"user:room:{n}", kind="message.user", actor=USER,
            payload={"text": f"message {n}", "thread_id": "t1"}, authority_gateway_id="gw", authority_epoch=1,
            now=100.0 + n)


def test_the_policy_cursor_bound_read_lends_no_snapshot_and_the_snapshot_read_keeps_one(store, monkeypatch):
    # A caller behind the stored cursor runs the bound read (one statement) before the snapshot read (several).
    _policy_room(store)
    policy = store.hosted_room_policy
    synced = policy.snapshot(placement="profile", room_id="room", latest_seq=3)
    with traced(store, monkeypatch) as seen:
        behind = policy.snapshot(placement="profile", room_id="room", latest_seq=1)
    assert control(seen) == ["BEGIN", "ROLLBACK"], seen               # the snapshot read's own, and no other
    begin, rollback = seen.index("BEGIN"), seen.index("ROLLBACK")
    before = counted(seen[:begin])
    # The cursor state read and the bound read run outside it, the projection's reads all inside it.
    assert len(before) == 2 and "SELECT next_seq FROM hosted_rooms" in before[1], seen
    inside = seen[begin + 1:rollback]
    assert inside[0].startswith("SELECT through_seq, stopped_through_seq FROM hosted_room_policy_cursors"), seen
    assert any("FROM hosted_room_policy_watermarks" in sql for sql in inside), seen
    assert seen[rollback + 1:] == [], seen
    with forced_snapshot(monkeypatch):
        assert policy.snapshot(placement="profile", room_id="room", latest_seq=1) == behind == synced


@pytest.mark.parametrize("placement", ["profile", "shared"])
def test_the_policy_snapshot_behind_its_cursor_answers_what_the_snapshot_form_answers(store, monkeypatch, placement):
    _policy_room(store, placement)
    policy = store.hosted_room_policy
    synced = policy.snapshot(placement=placement, room_id="room", latest_seq=3)
    behind = policy.snapshot(placement=placement, room_id="room", latest_seq=1)
    with forced_snapshot(monkeypatch):
        assert policy.snapshot(placement=placement, room_id="room", latest_seq=1) == behind == synced
    assert [event["seq"] for event in behind.events] == [1, 2, 3]


def test_a_read_of_two_statements_keeps_its_snapshot(store, home, monkeypatch):
    seed(store, home, "profile")
    peers = store.hosted_room_peers
    peers.due_room_grant_revokes(placement="profile", limit=8, now=NOW)
    with traced(store, monkeypatch) as seen:
        due = peers.due_room_grant_revokes(placement="profile", limit=8, now=NOW)
    assert control(seen) == ["BEGIN", "ROLLBACK"], seen
    assert len(counted(seen)) == 2, seen
    assert [(row["room_id"], row["member_id"]) for row in due] == [("room", "m2")]
