"""Gateway and coordination: each case pins one MD5 finding's mechanism as gone on the sqlite-v2 store.

The counts are the holder's own: counted statements (its statement observers: no transaction control, no PRAGMA), the
write transactions it opens (``write_txn``) and the snapshot reads it lends (``read(snapshot=True)``, a BEGIN and a
ROLLBACK each). Behaviour stays the contract suites'; these cases hold what a verb costs.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

import persistence_assembly
from persistence import DelegationId, SessionId
from persistence.authority.coordination import OwnerStamp, RecordedOwner
from persistence.authority.subagents import SubagentState, SubagentWrite
from persistence.gateway.hosted_rooms import RoomLinkRecord, RoomNotFoundError
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, SQLiteV2Store
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.authority import _shared, _subagents, coordination
from persistence.sqlite_v2.gateway import _hosted_store, hosted_room_attachments, routing
from tests.persistence_sqlite_v2 import statement_counting

S = SubagentState
OWNER = OwnerStamp(pid=4242, started_at=1_699_000_000)
DEAD = RecordedOwner(pid=4242, started_at=1_699_000_000)
MEMBERS = [{"member_id": "m1", "profile": "p1"}, {"member_id": "m2", "profile": "p2"}]


@pytest.fixture(autouse=True)
def _clean():
    hosted_room_attachments._STARTED.clear()
    yield
    hosted_room_attachments._STARTED.clear()
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profiles" / "p"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        handle = backend.open(scope)
        handle.ready()
        yield handle
    finally:
        backend.close()


@dataclass
class Cost:
    """What one measured block ran on the measured holder."""

    statements: list[str] = field(default_factory=list)
    writes: int = 0
    snapshots: int = 0

    def named(self, fragment: str) -> int:
        return sum(1 for sql in self.statements if fragment in sql)


@contextmanager
def cost(handle: SQLiteV2Store, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cost]:
    holder = handle.holder()
    seen = Cost()
    write_txn, read = StoreHolder.write_txn, StoreHolder.read

    def observe(source: StoreHolder, sql: str, _many: bool) -> None:
        if source is holder:
            seen.statements.append(" ".join(sql.split()))

    def counting_write_txn(self: StoreHolder, *args: Any, **kwargs: Any) -> Any:
        if self is holder:
            seen.writes += 1
        return write_txn(self, *args, **kwargs)

    def counting_read(self: StoreHolder, *, snapshot: bool = False, patience_s: Optional[float] = None) -> Any:
        if self is holder and snapshot:
            seen.snapshots += 1
        return read(self, snapshot=snapshot, patience_s=patience_s)

    with monkeypatch.context() as patch:
        patch.setattr(StoreHolder, "write_txn", counting_write_txn)
        patch.setattr(StoreHolder, "read", counting_read)
        statement_counting.add_statement_observer(observe)
        try:
            yield seen
        finally:
            statement_counting.remove_statement_observer(observe)


def raw(handle: SQLiteV2Store, sql: str, params: tuple = ()) -> list[tuple]:
    return handle.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def session(handle: SQLiteV2Store, sid: str, *, source: str = "cli", ended: Optional[str] = None) -> None:
    raw(handle, "INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    raw(handle, "INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', ?, 1.0)",
        (sid, source))
    if ended:
        raw(handle, "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?", (time.time(), ended, sid))


def link(handle: SQLiteV2Store, child: str, parent: str, kind: str = "continuation") -> None:
    raw(handle, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, ?, ?, 2.0)",
        (child, kind, parent))


# ------------------------------------------------------------------ routing (V2GC-F01, F02, F15, F19)

def test_an_unchanged_routing_entry_rewrites_no_row_and_writes_no_wal_frame(store, home, monkeypatch):
    key, entry = "agent:main:telegram:dm:1", json.dumps({"session_id": "s1", "n": 1})
    store.routing.upsert_routing_entry(key, entry)
    stamp = raw(store, "SELECT updated_at FROM routes WHERE session_key = ?", (key,))
    wal = (home / "state.db-wal").stat().st_size
    with cost(store, monkeypatch) as unchanged:
        store.routing.upsert_routing_entry(key, entry)
    assert len(unchanged.statements) == 1
    assert raw(store, "SELECT updated_at FROM routes WHERE session_key = ?", (key,)) == stamp
    assert (home / "state.db-wal").stat().st_size == wal
    changed = json.dumps({"session_id": "s1", "n": 2})
    store.routing.upsert_routing_entry(key, changed)
    assert store.routing.load_routing_entries() == {key: changed}


def test_the_upsert_rewrites_no_unchanged_row_inside_its_write():
    assert "WHERE routes.entry_text IS NOT excluded.entry_text" in routing._UPSERT


def test_the_upsert_reads_the_entry_session_id_once_for_its_retirement_seeks(store):
    # The compiled program, not the source: before, the retirement guard re-extracted $.session_id in each of its
    # four seeks (7 json_extract calls: session_ref, four seeks, the fence's two value reads); now once (4).
    params = {"scope": "", "key": "k", "entry": "{}", "ns": "main", "now": 1.0, "horizon": 1.0,
              "fence": routing.ROUTE_FENCE_PREFIX}
    with closing(sqlite3.connect(str(Path(store.store_path)))) as conn:
        program = conn.execute("EXPLAIN " + routing._UPSERT, params).fetchall()
    extracts = [row for row in program if row[1] in ("Function", "PureFunc") and str(row[5]).startswith("json_extract")]
    assert len(extracts) == 4, program


def test_an_unchanged_peer_stamp_is_one_plain_read(store, monkeypatch):
    session(store, "peer-1")
    kwargs = dict(source="telegram", user_id="u1", session_key="agent:main:telegram:dm:1", chat_id="c1",
                  chat_type="dm")
    store.routing.record_session_peer("peer-1", **kwargs)
    for sid in ("peer-1",):
        with cost(store, monkeypatch) as same:
            store.routing.record_session_peer(sid, **kwargs)
        assert (same.writes, same.snapshots, len(same.statements)) == (0, 0, 1), same


def test_the_profile_owner_is_derived_only_for_an_inserted_origin(store, monkeypatch):
    calls = []
    real = routing.own_profile_name
    monkeypatch.setattr(routing, "own_profile_name", lambda path: calls.append(path) or real(path))
    store.routing.record_session_peer("peer-2", source="telegram", session_key="k2", chat_id="c2", chat_type="dm")
    assert len(calls) == 1                                          # the missing row is inserted with its owner
    store.routing.record_session_peer("peer-2", source="telegram", session_key="k2", chat_id="c3", chat_type="dm")
    store.routing.record_session_peer("peer-2", source="telegram", session_key="k4", chat_id="c3", chat_type="dm")
    assert len(calls) == 1                                          # both stamped the existing origin row


def test_single_statement_routing_reads_lend_no_snapshot(store, monkeypatch):
    store.routing.upsert_routing_entry("agent:main:telegram:dm:3", json.dumps({"session_id": "s3"}))
    for read in (lambda: store.routing.load_routing_entries(),
                 lambda: store.routing.routing_entry_for_session("s3"),
                 lambda: store.routing.get_topic_binding(chat_id="c", thread_id="t"),
                 lambda: store.routing.is_topic_mode_enabled(chat_id="c", user_id="u")):
        with cost(store, monkeypatch) as seen:
            read()
        assert (seen.snapshots, len(seen.statements)) == (0, 1), seen


# ------------------------------------------------------------------ turn lease (V2GC-F03, F04)

def test_turn_lease_verbs_resolve_and_walk_inside_their_own_statement(store, monkeypatch):
    coord = store.coordination
    session(store, "root", ended="compression")
    session(store, "child")
    link(store, "child", "root")
    with cost(store, monkeypatch) as acquire:
        assert coord.try_acquire_turn_lease(session_id=SessionId("child"), holder="h", ttl_seconds=300.0)
    with cost(store, monkeypatch) as expires:
        assert coord.turn_lease_expires_at(session_id=SessionId("root"), holder="h") is not None
    with cost(store, monkeypatch) as refresh:
        assert coord.refresh_turn_lease(session_id=SessionId("root"), holder="h", ttl_seconds=300.0)
    with cost(store, monkeypatch) as release:
        coord.release_turn_lease(session_id=SessionId("child"), holder="h")
    assert (len(acquire.statements), len(expires.statements), len(refresh.statements),
            len(release.statements)) == (2, 1, 1, 1)
    assert raw(store, "SELECT session_id, holder FROM leases WHERE resource = 'turn'") == [("root", None)]


def test_the_conversation_key_is_one_statement(store, monkeypatch):
    session(store, "k-root", ended="compression")
    session(store, "k-child")
    link(store, "k-child", "k-root")
    with cost(store, monkeypatch) as seen:
        keys = store.holder().write(lambda conn: [_shared.conversation_key(conn, sid)
                                                  for sid in ("k-child", "nobody")])
    assert keys == ["k-root", "nobody"]
    assert len(seen.statements) == 2


def test_the_lease_sweep_runs_only_when_a_long_expired_row_exists(store, monkeypatch):
    coord = store.coordination
    with cost(store, monkeypatch) as quiet:
        assert coord.try_acquire_turn_lease(session_id=SessionId("q1"), holder="h", ttl_seconds=300.0)
    assert quiet.named("UPDATE leases SET holder = NULL") == 0
    raw(store, "INSERT INTO leases(session_id, resource, holder, acquired_at, expires_at) VALUES ('old', 'turn', "
               "'gone', 1.0, 2.0)")
    with cost(store, monkeypatch) as stale:
        assert coord.try_acquire_turn_lease(session_id=SessionId("q2"), holder="h", ttl_seconds=300.0)
    assert stale.named("UPDATE leases SET holder = NULL") == 1
    assert raw(store, "SELECT holder FROM leases WHERE session_id = 'old'") == [(None,)]


def test_a_swept_row_of_the_same_conversation_is_claimed_after_the_sweep(store):
    raw(store, "INSERT INTO leases(session_id, resource, holder, acquired_at, expires_at) VALUES ('mine', 'turn', "
               "'gone', 1.0, 2.0)")
    assert store.coordination.try_acquire_turn_lease(session_id=SessionId("mine"), holder="h", ttl_seconds=300.0)
    assert raw(store, "SELECT holder FROM leases WHERE session_id = 'mine'") == [("h",)]


# ------------------------------------------------------------------ compression relatives (WA-F9)

def _old_relatives(conn: Any, seeds: list[str]) -> set[str]:
    """The frontier loop the single walk replaced, as the oracle."""
    step_sql = """SELECT l.from_session_id FROM json_each(?1) j CROSS JOIN links l ON l.session_id = j.value
          CROSS JOIN sessions c ON c.id = l.session_id CROSS JOIN sessions p ON p.id = l.from_session_id
        WHERE l.kind = 'continuation' AND p.end_reason = 'compression' AND c.created_via NOT IN ('tool', 'subagent')
        UNION SELECT l.session_id FROM json_each(?1) j CROSS JOIN sessions p ON p.id = j.value
          CROSS JOIN links l ON l.from_session_id = p.id AND l.kind = 'continuation'
          CROSS JOIN sessions c ON c.id = l.session_id
        WHERE p.end_reason = 'compression' AND c.created_via NOT IN ('tool', 'subagent')"""
    found = set(seeds)
    frontier = sorted(found)
    for _ in range(64):
        if not frontier:
            break
        step = {row[0] for row in conn.execute(step_sql, (json.dumps(frontier),)).fetchall() if row[0]}
        frontier = sorted(step - found)
        found.update(frontier)
    return found


def test_compression_relatives_is_one_statement_and_matches_the_frontier_loop(store, monkeypatch):
    # a <- b <- c (compression chain), c's compressed children d and e, a tool child t and a branch x.
    for sid, ended in (("a", "compression"), ("b", "compression"), ("c", "compression"), ("d", None), ("e", None),
                       ("t", None), ("x", None), ("lone", None)):
        session(store, sid, source="tool" if sid == "t" else "cli", ended=ended)
    for child, parent in (("b", "a"), ("c", "b"), ("d", "c"), ("e", "c"), ("t", "c")):
        link(store, child, parent)
    link(store, "x", "a", kind="branch")
    for seeds in (["a"], ["d"], ["e", "lone"], ["x"], ["t"], ["nobody"]):
        with cost(store, monkeypatch) as seen:
            got = store.holder().write(lambda conn: _shared.compression_relatives(conn, seeds))
        assert len(seen.statements) == 1
        expected = store.holder().write(lambda conn: _old_relatives(conn, seeds))
        assert got == expected, seeds
    assert store.holder().write(lambda conn: _shared.compression_relatives(conn, [""])) == set()


# ------------------------------------------------------------------ subagents (V2GC-F06, F07, F13)

def test_inflight_and_expire_seek_the_state_index_under_skewed_stats(store):
    store.ready()
    path = Path(store.store_path)
    with closing(sqlite3.connect(str(path))) as conn:
        conn.execute("ANALYZE")
        conn.execute("DELETE FROM sqlite_stat1 WHERE tbl = 'subagents'")
        conn.execute("INSERT INTO sqlite_stat1(tbl, idx, stat) VALUES ('subagents', 'subagents_state', '1066 508 1'), "
                     "('subagents', NULL, '1066')")
        conn.commit()
    with closing(sqlite3.connect(str(path))) as conn:
        for sql in (_subagents._INFLIGHT, _subagents._EXPIRE):
            plan = " | ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, (1.0,) * sql.count("?1")))
            assert "USING INDEX subagents_state" in plan and "SCAN subagents" not in plan, plan


def test_a_non_text_unit_id_never_matches_a_delegation_id(store):
    coord = store.coordination
    coord.record_delegation_dispatch(delegation_id=DelegationId("7"), origin_session="chat7", origin_ui_session_id="",
                                     parent_session_id=None, dispatched_at=time.time(), owner=OWNER, task={})
    coord.put_subagent(subagent_id="int-unit", write=SubagentWrite(
        state=S.RESUMABLE, pinned=False, stop_cause=None, owner_pid=1, owner_started_at=1,
        document={"unit_id": 7, "auto_promised": True}, expires_at=None), expected=None)
    assert coord.supersede_subagents_for_session(note="reset", session_key="chat7") == 0
    assert coord.get_subagent(subagent_id="int-unit").state is S.RESUMABLE


def test_superseding_a_session_with_no_waiting_child_takes_no_writer(store, monkeypatch):
    coord = store.coordination
    with cost(store, monkeypatch) as nothing:
        assert coord.supersede_subagents_for_session(note="reset", session_key="nobody") == 0
    assert (nothing.writes, len(nothing.statements)) == (0, 1), nothing
    coord.record_delegation_dispatch(delegation_id=DelegationId("unit"), origin_session="chat", origin_ui_session_id="",
                                     parent_session_id=None, dispatched_at=time.time(), owner=OWNER, task={})
    coord.put_subagent(subagent_id="kid", write=SubagentWrite(
        state=S.RESUMABLE, pinned=False, stop_cause=None, owner_pid=1, owner_started_at=1,
        document={"unit_id": "unit", "auto_promised": True}, expires_at=None), expected=None)
    with cost(store, monkeypatch) as one:
        assert coord.supersede_subagents_for_session(note="reset", session_key="chat") == 1
    assert one.writes == 1
    assert coord.get_subagent(subagent_id="kid").state is S.SUPERSEDED


def test_a_stale_optimistic_put_decodes_no_stored_document(store, monkeypatch):
    coord = store.coordination
    write = SubagentWrite(state=S.RESUMABLE, pinned=True, stop_cause=None, owner_pid=1, owner_started_at=1,
                          document={"goal": "g" * 2000}, expires_at=None)
    assert coord.put_subagent(subagent_id="r1", write=write, expected=None, now=10.0)
    held = coord.get_subagent(subagent_id="r1")
    assert coord.put_subagent(subagent_id="r1", write=write, expected=held, now=20.0)     # current: written
    decoded = []
    real = _subagents._record
    monkeypatch.setattr(_subagents, "_record", lambda row: decoded.append(row[0]) or real(row))
    assert coord.put_subagent(subagent_id="r1", write=write, expected=held, now=30.0) is False
    assert decoded == []                                            # updated_at moved: refused on the typed columns
    fresh = coord.get_subagent(subagent_id="r1")
    decoded.clear()
    assert coord.put_subagent(subagent_id="r1", write=write, expected=fresh, now=40.0)
    assert len(decoded) == 1


# ------------------------------------------------------------------ delegation ledger (V2GC-F12, F14)

def test_claiming_a_pending_delivery_is_one_statement(store, monkeypatch):
    coord = store.coordination
    coord.record_delegation_dispatch(delegation_id=DelegationId("dl"), origin_session="r", origin_ui_session_id="",
                                     parent_session_id=None, dispatched_at=time.time(), owner=OWNER, task={})
    coord.record_delegation_completion(delegation_id=DelegationId("dl"), state="completed", completed_at=time.time(),
                                       event={"delegation_id": "dl"}, result={})
    with cost(store, monkeypatch) as claimed:
        assert coord.claim_delivery(delegation_id=DelegationId("dl"), claim_id="c1") is True
    assert len(claimed.statements) == 1
    assert coord.claim_delivery(delegation_id=DelegationId("dl"), claim_id="c2") is False
    assert coord.claim_delivery(delegation_id=DelegationId("nope"), claim_id="c3") is True


def test_a_unit_child_merges_in_one_statement_with_the_python_merge_result(store, monkeypatch):
    coord = store.coordination
    did = DelegationId("unit-merge")
    coord.record_delegation_dispatch(delegation_id=did, origin_session="r", origin_ui_session_id="",
                                     parent_session_id=None, dispatched_at=time.time(), owner=OWNER, task={})
    expected: list[dict[str, Any]] = []
    for entry in ({"task_index": 0, "v": 1}, {"task_index": 1, "v": "é"}, {"task_index": 0, "v": 2},
                  {"task_index": 2, "nested": {"a": [1, 2.5, None, True]}}, {"v": "no index"}, {"v": "again"}):
        with cost(store, monkeypatch) as seen:
            coord.record_unit_child(delegation_id=did, entry=entry)
        assert len(seen.statements) == 1
        expected = [r for r in expected if r.get("task_index") != entry.get("task_index")] + [dict(entry)]
        assert coord.get_delegation(delegation_id=did).result == {"results": expected, "partial": True}
    coord.record_unit_child(delegation_id=DelegationId("absent"), entry={"task_index": 0})
    assert coord.get_delegation(delegation_id=DelegationId("absent")) is None


# ------------------------------------------------------------------ obligations (V2GC-F08)

def test_an_obligation_sweep_with_no_dead_owner_row_takes_no_writer(store, monkeypatch):
    coord = store.coordination
    coord.record_delivery_obligation(obligation_id="o1", session_key="sk", platform="telegram", chat_id="c",
                                     thread_id=None, content="body", owner=OwnerStamp(pid=7, started_at=7))
    me = OwnerStamp(pid=1, started_at=2)
    with cost(store, monkeypatch) as none_dead:
        assert coord.sweep_recoverable_obligations(owner=me, dead_owners=frozenset()) == ()
    assert (none_dead.writes, len(none_dead.statements)) == (0, 0)
    with cost(store, monkeypatch) as live_rows:
        assert coord.sweep_recoverable_obligations(owner=me, dead_owners=frozenset({DEAD})) == ()
    assert (live_rows.writes, len(live_rows.statements)) == (0, 1)
    with cost(store, monkeypatch) as undeliverable:
        assert coord.sweep_recoverable_obligations(owner=me, dead_owners=frozenset({RecordedOwner(7, 7)}),
                                                   deliverable_platforms=frozenset({"slack"})) == ()
    assert undeliverable.writes == 0
    claimed = coord.sweep_recoverable_obligations(owner=me, dead_owners=frozenset({RecordedOwner(7, 7)}))
    assert [c.obligation_id for c in claimed] == ["o1"]


# ------------------------------------------------------------------ hosted rooms (V2GC-F09, F15, F17, F18)

def _room(handle: SQLiteV2Store, room_id: str = "room") -> None:
    handle.hosted_rooms.create_room(placement="profile", room_id=room_id, name=room_id, members=MEMBERS,
                                    authority_gateway_id="gw", owner=None, now=100.0)


def test_a_policy_snapshot_of_a_missing_or_synced_room_takes_no_writer(store, monkeypatch):
    policy = store.hosted_room_policy
    with pytest.raises(RoomNotFoundError):
        policy.snapshot(placement="profile", room_id="nobody", latest_seq=0)    # the capacity record warms the file
    with cost(store, monkeypatch) as missing:
        with pytest.raises(RoomNotFoundError):
            policy.snapshot(placement="profile", room_id="nobody", latest_seq=0)
    assert missing.writes == 0
    _room(store)
    first = policy.snapshot(placement="profile", room_id="room", latest_seq=0)
    with cost(store, monkeypatch) as synced:
        assert policy.snapshot(placement="profile", room_id="room", latest_seq=0) == first
    assert synced.writes == 0


def test_single_statement_hosted_reads_lend_no_snapshot(store, monkeypatch):
    _room(store)
    rooms = store.hosted_rooms
    for read in (lambda: rooms.list_rooms(placement="profile"), rooms.owned_rooms,
                 lambda: rooms.transport_binding("s"),
                 lambda: store.hosted_room_peers.list_room_link_records(placement="profile"),
                 lambda: store.hosted_room_peers.owes_room_grant_revokes(placement="profile"),
                 lambda: store.hosted_room_driver.list_tasks(placement="profile", room_id="room")):
        with cost(store, monkeypatch) as seen:
            read()
        assert (seen.snapshots, len(seen.statements)) == (0, 1), seen


def test_mapping_reads_build_no_row_objects_and_writes_no_column_index(store, monkeypatch):
    _room(store)
    built = []
    real = _hosted_store.HostedRow.__init__

    def counting(self: Any, index: dict[str, int], values: tuple[Any, ...]) -> None:
        built.append(values)
        real(self, index, values)
    store.hosted_room_peers.upsert_room_link_record(placement="profile", max_links=8, record=RoomLinkRecord(
        room_id="room", member_id="m1", target_url="https://peer.example/rooms", target_profile="p1", grant="grant",
        catalog_json="[]", cancellation_scope_id="scope-1", trace_id="trace-1", transport_security="tls",
        status="ready", updated_at=100.0))
    monkeypatch.setattr(_hosted_store.HostedRow, "__init__", counting)
    links = store.hosted_room_peers.list_room_link_records(placement="profile")
    assert len(links) == 1 and type(links[0]) is dict and links[0]["member_id"] == "m1" and built == []

    class Described:
        rowcount = 1

        @property
        def description(self) -> Any:
            raise AssertionError("a write's cursor builds no column index")
    assert _hosted_store.HostedCursor(Described()).rowcount == 1


def test_a_prepared_file_skips_the_directory_work(store, home, monkeypatch):
    attachments = store.hosted_room_attachments
    attachments.prepare(placement="profile", now=100.0)
    made = []
    real = hosted_room_attachments._private_dir
    monkeypatch.setattr(hosted_room_attachments, "_private_dir", lambda path: made.append(path) or real(path))
    attachments.prepare(placement="profile", now=101.0)
    if os.name != "nt":                             # Windows keeps no 0700 mode: there each call prepares them again
        assert made == []
    made.clear()
    blobs = home / _hosted_store.ATTACHMENT_DIR_NAME / "blobs"
    blobs.rmdir()
    attachments.prepare(placement="profile", now=102.0)
    assert blobs.is_dir() and len(made) == 2
    if os.name == "nt":
        return                                                      # no permission bits to loosen and repair
    blobs.chmod(0o755)                                              # a loosened private directory is repaired
    attachments.prepare(placement="profile", now=103.0)
    assert len(made) == 4 and stat.S_IMODE(blobs.stat().st_mode) == 0o700


# ------------------------------------------------------------------ health (V2GC-F10)

def test_the_probe_of_a_live_store_opens_no_second_holder(store, monkeypatch):
    store.state_meta.set("k", "v")
    opened = []
    real = _registry.StoreHolder
    monkeypatch.setattr(_registry, "StoreHolder", lambda *a, **kw: opened.append(a) or real(*a, **kw))
    with cost(store, monkeypatch) as seen:
        probe = store.health.probe()
    assert (probe.status, probe.detail) == ("ok", None)
    assert opened == [] and len(seen.statements) == 1
    assert "pj.projection_state" in seen.statements[0] and "pl.sqlite_master" in seen.statements[0]


def test_a_busy_reader_pool_falls_back_to_the_fresh_open(store, monkeypatch):
    store.state_meta.set("k", "v")
    holder = store.holder()

    def exhausted(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked (no pooled reader within the patience)")
    monkeypatch.setattr(holder, "read", exhausted)
    probe = store.health.probe()
    assert (probe.status, probe.detail) == ("ok", None)


def _damage(path: Path) -> None:
    """Overwrite ``path``'s header in place (same inode, so the live holder keeps the file it opened)."""
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with open(path, "r+b") as f:
        f.write(b"not a database" * 8)


@pytest.mark.parametrize("name, detail", [("state.db", "corrupt"), ("projections.db", "DatabaseError"),
                                          ("payloads.db", "corrupt")])
def test_the_live_probe_still_sees_each_damaged_file(store, home, name, detail):
    store.state_meta.set("k", "v")
    assert store.health.probe().status == "ok"
    _damage(home / name)
    probe = store.health.probe()
    assert (probe.status, probe.detail) == ("degraded", detail)


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace a file the live holder has open")
def test_a_sibling_replaced_under_a_live_holder_is_judged_by_a_fresh_open(store, home, monkeypatch):
    store.state_meta.set("k", "v")
    with closing(sqlite3.connect(str(home / "projections.db"), isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    copy = home / "projections.copy"
    copy.write_bytes((home / "projections.db").read_bytes())
    copy.replace(home / "projections.db")                          # same bytes, another inode
    opened = []
    real = _registry.StoreHolder
    monkeypatch.setattr(_registry, "StoreHolder", lambda *a, **kw: opened.append(a) or real(*a, **kw))
    assert store.health.probe().status == "ok"
    assert len(opened) == 1                                         # the fresh read-only open answered
