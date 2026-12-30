"""Group E of the last phase of spec 036 (gateway coordination and routing): each FIXED ledger line's test fails at
the base (3f0a7265d0c3) and passes at the group's head, and pins the work removed: a writer not taken, a statement not
run, a Python sort not made. The lines ended EXPLAINED (L17 G4, L56 V2GC-F13) carry a guard that holds legacy's
answer on the data shape that rules out the planned fix.
"""

from __future__ import annotations

import builtins
import time
from typing import Any

import pytest

from persistence import DelegationId, SessionId
from persistence.authority.coordination import DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_RETENTION_SECONDS
from persistence.authority.subagents import (
    AutoRefusal, SubagentLimits, SubagentState, SubagentWrite, parent_superseded_note,
)
from persistence.gateway.hosted_rooms import HostedTaskIdentity
from persistence.sqlite_v2.gateway import hosted_room_driver as driver_module
from persistence.sqlite_v2.gateway import hosted_rooms as hosted_rooms_module
from tests.persistence_sqlite_v2 import test_gateway_coordination_work as coordination
from tests.persistence_sqlite_v2.test_gateway_coordination_work import DEAD, MEMBERS, OWNER, _clean, cost, raw

# The fixtures of ``test_gateway_coordination_work``, bound here so this module's tests resolve them.
home = coordination.home
store = coordination.store

S = SubagentState


def entry(sid: str, **extra: Any) -> str:
    import json
    return json.dumps({"session_id": sid, **extra})


# ------------------------------------------------------------------ L19 G9 / L54 V2GC-F01: routing upsert

def test_an_unchanged_routing_upsert_takes_no_writer(store, monkeypatch):
    key = "agent:main:telegram:dm:1"
    store.routing.upsert_routing_entry(key, entry("s1", n=1))
    with cost(store, monkeypatch) as same:
        store.routing.upsert_routing_entry(key, entry("s1", n=1))
    assert same.writes == 0, same                         # base: the writer lock and BEGIN IMMEDIATE on every call
    assert same.named("INSERT INTO routes") == 0
    with cost(store, monkeypatch) as changed:
        store.routing.upsert_routing_entry(key, entry("s1", n=2))
    assert changed.writes == 1
    assert store.routing.load_routing_entries() == {key: entry("s1", n=2)}
    # Another scope's key is its own route: the probe reads (scope, key), so it writes there.
    with cost(store, monkeypatch) as other:
        store.routing.upsert_routing_entry(key, entry("s1", n=2), routing_scope="/srv/b")
    assert other.writes == 1
    assert store.routing.load_routing_entries(routing_scope="/srv/b") == {key: entry("s1", n=2)}


def test_a_retired_key_stays_unwritten_with_or_without_the_probe(store, monkeypatch):
    key = "agent:main:telegram:dm:9"
    store.routing.upsert_routing_entry(key, entry("gone"))
    store.routing.fence_retired_routes(["gone"], namespace="main")
    assert store.routing.load_routing_entries() == {}
    with cost(store, monkeypatch) as fenced:
        store.routing.upsert_routing_entry(key, entry("gone"))
    assert fenced.writes == 1                             # no stored entry to equal: the write judges the fence
    assert store.routing.load_routing_entries() == {}


# ------------------------------------------------------------------ L69b WA-N1 twin: superseded_reason

def test_twin_the_superseded_walk_runs_no_resolve(store, monkeypatch):
    raw(store, "INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    raw(store, "INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES ('p1', 'uid:1', 'cli', 1)")
    raw(store, "INSERT INTO sessions(id, owner_principal_id, created_via, created_at, ended_at, end_reason) "
               "VALUES ('p2', 'uid:1', 'cli', 1, 2, 'user_exit')")
    coord = store.coordination
    with cost(store, monkeypatch) as walk:
        live = coord.subagent_parent_superseded(parent_session_id=SessionId("p1"))
        ended = coord.subagent_parent_superseded(parent_session_id=SessionId("p2"))
        missing = coord.subagent_parent_superseded(parent_session_id=SessionId("nobody"))
    assert walk.named("SELECT id FROM sessions WHERE id = ?1 LIMIT 1") == 0, walk   # base: one per call
    assert len(walk.statements) == 3
    assert live == parent_superseded_note(None, tip_exists=True)
    assert ended == parent_superseded_note("user_exit", tip_exists=True)
    assert missing == parent_superseded_note(None, tip_exists=False)


# ------------------------------------------------------------------ L59 V2GC-N1: orphan sweep

def _dispatch(coord: Any, did: str) -> DelegationId:
    coord.record_delegation_dispatch(delegation_id=DelegationId(did), origin_session="sk", origin_ui_session_id="ui",
                                     parent_session_id=SessionId("p"), dispatched_at=time.time(), owner=OWNER,
                                     task={"goal": "g"}, origin_session_id="os")
    coord.record_delegation_completion(delegation_id=DelegationId(did), state="completed", completed_at=time.time(),
                                       event={"delegation_id": did}, result={"ok": True})
    return DelegationId(did)


def test_a_sweep_with_nothing_to_drop_takes_no_writer(store, monkeypatch):
    coord = store.coordination
    _dispatch(coord, "a"), _dispatch(coord, "b")
    raw(store, "UPDATE delegations SET updated_at = updated_at - 3600")
    now = time.time()
    offers = coord.list_orphan_completion_offers(now=now, dead_owners=frozenset({DEAD}))
    assert [o.delegation_id for o in offers] == ["a", "b"]
    with cost(store, monkeypatch) as nothing:
        assert coord.sweep_orphaned_completions(now=now, dead_owners=frozenset({DEAD})) == offers
        assert coord.sweep_orphaned_completions(now=now, dead_owners=frozenset()) == ()
    assert nothing.writes == 0, nothing                   # base: one ledger write per call
    # An exhausted candidate is written: the write re-reads, drops it and offers the rest.
    raw(store, "UPDATE delegations SET delivery_attempts = ? WHERE id = 'a'", (DELEGATION_MAX_DELIVERY_ATTEMPTS,))
    with cost(store, monkeypatch) as dropping:
        assert [o.delegation_id for o in coord.sweep_orphaned_completions(
            now=now, dead_owners=frozenset({DEAD}))] == ["b"]
    assert dropping.writes == 1
    assert coord.get_delegation(delegation_id=DelegationId("a")).delivery_state.value == "dropped"
    # Past the replay age: dropped by the write too.
    with cost(store, monkeypatch) as aged:
        assert coord.sweep_orphaned_completions(now=now + 30 * 86400, dead_owners=frozenset({DEAD})) == ()
    assert aged.writes == 1
    assert coord.get_delegation(delegation_id=DelegationId("b")).delivery_state.value == "dropped"


# ------------------------------------------------------------------ L60 V2GC-N2: delegation prune

def test_a_prune_with_nothing_to_delete_takes_no_writer(store, monkeypatch):
    coord = store.coordination
    _dispatch(coord, "kept")
    coord.mark_delegation_delivered(delegation_id=DelegationId("kept"))
    with cost(store, monkeypatch) as nothing:
        coord.prune_delegation_ledger()
    assert nothing.writes == 0, nothing                   # base: one ledger write whatever the ledger holds
    assert coord.get_delegation(delegation_id=DelegationId("kept")) is not None
    raw(store, "UPDATE delegations SET updated_at = ? WHERE id = 'kept'",
        (time.time() - DELEGATION_RETENTION_SECONDS - 60,))
    with cost(store, monkeypatch) as due:
        coord.prune_delegation_ledger()
    assert due.writes == 1
    assert coord.get_delegation(delegation_id=DelegationId("kept")) is None


def test_a_count_over_its_cap_is_pruned(store, monkeypatch):
    # main b5f671e7db5: the prune caps settled rows only (a pending row is a report promise, bounded at dispatch)
    from persistence.sqlite_v2.authority import coordination as coordination_module
    coord = store.coordination
    for n in range(4):
        coord.mark_delegation_delivered(delegation_id=_dispatch(coord, f"t{n}"))
    monkeypatch.setattr(coordination_module, "DELEGATION_MAX_RETAINED_TERMINAL", 2)
    with cost(store, monkeypatch) as over:
        coord.prune_delegation_ledger()
    assert over.writes == 1
    assert [n for n in range(4) if coord.get_delegation(delegation_id=DelegationId(f"t{n}"))] == [2, 3]


# ------------------------------------------------------------------ L61 V2GC-N3: room change rows

def _room(store: Any, room_id: str) -> None:
    store.hosted_rooms.create_room(placement="profile", room_id=room_id, name=room_id, members=MEMBERS,
                                   authority_gateway_id="gw", now=100.0)


def _admit(store: Any, room_id: str, n: int, task_id: str) -> None:
    store.hosted_rooms.append_event(
        placement="profile", room_id=room_id, event_id=f"user:{room_id}:{n}", kind="message.user",
        actor={"kind": "user", "id": "u1"}, payload={"text": f"message {n}", "thread_id": f"thread-{n}"},
        authority_gateway_id="gw", authority_epoch=1, now=100.0 + n)
    store.hosted_room_driver.admit_task(
        HostedTaskIdentity(room_id, task_id, f"thread-{n}", f"turn-{n}"), placement="profile",
        payload={"target_profile": "p1", "target_member_id": "m1", "prompt": "hi", "source_event_seq": n},
        now=100.0 + n)


# Admitted in this order (source_event_seq ascending), so the status index returns them in it; Python's tuple sort
# (code-point order of the task_id, which is unique per room) is what the result must hold. The writer's identifier
# pattern admits only ASCII ids; the column holds any text, so the non-ASCII ones are stored by a raw rename.
_TASK_IDS = ["zeta", "Alpha", "alpha", "Z10", "Z9", "10", "9", "a.b", "a-b", "a:b"]
_RAW_IDS = {"zeta": "\u00e9t\u00e9", "Z9": "a\U0001f600", "9": "a\uffff", "a.b": "a\u0000b"}


def test_room_change_rows_are_ordered_by_the_statement(store, monkeypatch):
    _room(store, "r-b"), _room(store, "r-a"), _room(store, "r-empty")
    for n, task_id in enumerate(_TASK_IDS, start=1):
        _admit(store, "r-b", n, task_id)
    _admit(store, "r-a", 1, "only")
    for old, new in _RAW_IDS.items():
        raw(store, "UPDATE hosted_room_driver_tasks SET task_id = ? WHERE room_id = 'r-b' AND task_id = ?", (new, old))
    stored = [_RAW_IDS.get(task_id, task_id) for task_id in _TASK_IDS]

    def no_task_sort(items: Any, *args: Any, **kwargs: Any) -> Any:
        items = list(items)
        if any(isinstance(item, tuple) for item in items):
            raise AssertionError("room_change_rows sorted its task tuples in Python")
        return builtins.sorted(items, *args, **kwargs)           # the statuses' JSON list keeps its sort
    monkeypatch.setattr(driver_module, "sorted", no_task_sort, raising=False)   # base: the Python sort runs
    rows = store.hosted_room_driver.room_change_rows(placement="profile")
    assert list(rows) == ["r-b", "r-a", "r-empty"]                             # the table order, as before
    assert [task[0] for task in rows["r-b"].tasks] == builtins.sorted(stored)
    assert rows["r-b"].tasks == tuple(builtins.sorted(rows["r-b"].tasks))
    assert rows["r-a"].tasks == (("only", "queued", 0, 0),)
    assert rows["r-empty"].tasks == ()
    plan = " | ".join(str(tuple(row)[3]) for row in store.holder().write(lambda conn: conn.execute(
        "EXPLAIN QUERY PLAN " + driver_module._CHANGE_ROWS, ('["queued"]',)).fetchall()))
    assert "idx_hosted_room_driver_tasks_status (room_id=? AND status=?)" in plan, plan   # no primary-key walk


# ------------------------------------------------------------------ L62 V2GC-N4: disbanded-room prune

def test_the_purge_candidates_are_one_ordered_statement(store, monkeypatch):
    rooms = store.hosted_rooms
    ids = ["r-B", "r-a", "r.x", "r-A", "r-10", "r-9"]
    for n, room_id in enumerate(ids):
        _room(store, room_id)
        rooms.disband_room(placement="profile", room_id=room_id, expected_gateway_id="gw", expected_epoch=1,
                           now=100.0 + n)
    purged: list[str] = []
    real = hosted_rooms_module._purge_room
    monkeypatch.setattr(hosted_rooms_module, "_purge_room", lambda conn, room_id: purged.append(room_id) or real(
        conn, room_id))
    monkeypatch.setattr(hosted_rooms_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(hosted_rooms_module, "MAX_DISBANDED_ROOM_TOMBSTONES", 3)
    # Retention takes the two oldest; the cap takes the three oldest: one of them both ways, listed once.
    cutoff = 100.0 + 1 + hosted_rooms_module.DISBANDED_ROOM_RETENTION_SECONDS
    with cost(store, monkeypatch) as seen:
        assert rooms.prune_disbanded_rooms(placement="profile", now=cutoff) == 3
    assert seen.named("SELECT room_id FROM hosted_rooms") == 1, seen.statements   # base: two selections
    assert purged == builtins.sorted(["r-B", "r-a", "r.x"])


def test_the_prune_path_merges_and_sorts_nothing_in_python(store, monkeypatch):
    """The retention and cap selections come back ordered and unique from the one statement, so the
    prune path builds no set and sorts nothing (the byte-cap path, another caller, still merges in Python)."""
    rooms = store.hosted_rooms
    for n, room_id in enumerate(["c", "a", "b"]):
        _room(store, room_id)
        rooms.disband_room(placement="profile", room_id=room_id, expected_gateway_id="gw", expected_epoch=1,
                           now=100.0 + n)
    monkeypatch.setattr(hosted_rooms_module, "MAX_DISBANDED_ROOM_TOMBSTONES", 1)
    monkeypatch.setattr(hosted_rooms_module.time, "sleep", lambda _s: None)

    def refuse(name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"the purge candidates went through Python's {name}")
        return call
    monkeypatch.setattr(hosted_rooms_module, "sorted", refuse("sorted"), raising=False)
    monkeypatch.setattr(hosted_rooms_module, "set", refuse("set"), raising=False)
    assert rooms.prune_disbanded_rooms(placement="profile", now=100.0) == 2


def test_the_union_orders_any_stored_text_as_python_sorts_it():
    """The id pattern admits ASCII only; the column holds any text. On a bare table of the two columns the statement
    reads, the one statement answers Python's ``sorted(set(expired) | set(over_cap))`` for ids with case, digits,
    non-ASCII and astral code points, ties on ``disbanded_at`` included."""
    import sqlite3
    ids = ["b", "B", "\u00e9", "a\U0001f600", "a\uffff", "10", "9", "a\u0000b", "Z"]
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE hosted_rooms (room_id TEXT PRIMARY KEY, disbanded_at REAL) STRICT")
        conn.executemany("INSERT INTO hosted_rooms VALUES (?, ?)",
                         [(room_id, float(n % 4)) for n, room_id in enumerate(ids)] + [("live", None)])
        for cutoff, cap in ((None, 3), (1.0, 5), (3.0, 0), (None, 0), (0.0, 100)):
            expired = {r for r, at in conn.execute("SELECT room_id, disbanded_at FROM hosted_rooms")
                       if at is not None and cutoff is not None and at <= cutoff}
            kept = builtins.sorted([(-at, r) for r, at in conn.execute(
                "SELECT room_id, disbanded_at FROM hosted_rooms WHERE disbanded_at IS NOT NULL")])
            over = {r for _, r in kept[cap:]}
            got = [row[0] for row in conn.execute(hosted_rooms_module._PURGE_DUE, {"cutoff": cutoff, "cap": cap})]
            assert got == builtins.sorted(expired | over), (cutoff, cap)


def test_with_nothing_past_retention_the_cap_alone_selects(store, monkeypatch):
    rooms = store.hosted_rooms
    for n, room_id in enumerate(["c", "b", "a"]):
        _room(store, room_id)
        rooms.disband_room(placement="profile", room_id=room_id, expected_gateway_id="gw", expected_epoch=1,
                           now=100.0 + n)
    monkeypatch.setattr(hosted_rooms_module, "MAX_DISBANDED_ROOM_TOMBSTONES", 1)
    monkeypatch.setattr(hosted_rooms_module.time, "sleep", lambda _s: None)
    assert rooms.prune_disbanded_rooms(placement="profile", now=100.0) == 2
    assert [r["room_id"] for r in rooms.list_rooms(placement="profile", include_disbanded=True)] == ["a"]


# ------------------------------------------------------------------ L56 V2GC-F13 (EXPLAINED): the guard

def _write(state: SubagentState = S.RESUMABLE, *, pinned: bool = True, **doc: Any) -> SubagentWrite:
    return SubagentWrite(state=state, pinned=pinned, stop_cause=None, owner_pid=1, owner_started_at=1,
                         document={"goal": "g", **doc}, expires_at=None)


def test_a_document_change_that_moves_no_typed_column_still_refuses_a_stale_put(store):
    """settle_auto_refusal's refund on a stopped row rewrites the stored document and moves no typed column (state,
    pin, owner, stamps): a compare of the typed columns alone would accept this stale put; legacy compares the whole
    record and refuses it. Main 9e86784a5e6 and 3011087773d: the refusal of the automatic claim at ``claimed_at``
    refunds only the attempt once the row was stopped."""
    coord = store.coordination
    assert coord.put_subagent(subagent_id="r1", write=_write(S.STOPPED, auto_attempts=3, auto_last_at=5.0),
                              expected=None, now=10.0)
    stale = coord.get_subagent(subagent_id="r1")
    coord.settle_auto_refusal(subagent_id="r1", claimed_at=5.0, kind=AutoRefusal.TRANSIENT, attempts=2, note="busy",
                              owner_pid=1)
    moved = coord.get_subagent(subagent_id="r1")
    assert (moved.state, moved.pinned, moved.updated_at, moved.owner_pid) == (
        stale.state, stale.pinned, stale.updated_at, stale.owner_pid)
    assert moved.document != stale.document
    assert coord.put_subagent(subagent_id="r1", write=_write(goal="new"), expected=stale, now=20.0) is False
    assert coord.put_subagent(subagent_id="r1", write=_write(goal="new"), expected=moved, now=20.0) is True


# ------------------------------------------------------------------ L17 G4 (EXPLAINED): the guard

def test_an_unpinned_put_with_limits_trims_pins_a_limitless_write_raised(store):
    """The run-start write pins a record without limits (agent/subagents/resumable.py); an unpinned finish that
    passes limits then trims the pins over the cap, as legacy's every-put trim does. A put-local skip ("only when
    this put can exceed a limit") would leave both pins."""
    coord = store.coordination
    for n, sid in enumerate(("old", "new")):
        assert coord.put_subagent(subagent_id=sid, write=_write(S.RUNNING), expected=None, now=10.0 + n)
    assert coord.put_subagent(subagent_id="done", write=_write(S.COMPLETED, pinned=False), expected=None,
                              limits=SubagentLimits(ttl_hours=48.0, max_resumable=1), now=20.0)
    assert (coord.get_subagent(subagent_id="old").pinned, coord.get_subagent(subagent_id="new").pinned) == (
        False, True)


# ------------------------------------------------------------------ review R1 F2, F3: the probes keep the base's refusals

def test_a_read_only_handle_still_refuses_the_three_writes(store, home):
    """An unchanged upsert, an empty sweep and an empty prune on a read-only handle raise as at the
    base; the reader's probe never answers for a handle that cannot write."""
    import persistence_assembly
    from persistence import PermanentStoreError
    from persistence.sqlite_v2._backend import SQLiteV2Backend
    key = "agent:main:telegram:dm:1"
    store.routing.upsert_routing_entry(key, entry("s"))
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True)
    try:
        reader = backend.open(scope)
        for call in (lambda: reader.routing.upsert_routing_entry(key, entry("s")),
                     lambda: reader.coordination.sweep_orphaned_completions(now=time.time(), dead_owners=frozenset()),
                     lambda: reader.coordination.prune_delegation_ledger()):
            with pytest.raises(PermanentStoreError):
                call()
    finally:
        backend.close()


def test_the_prune_probe_reads_one_snapshot(store, monkeypatch):
    """The prune's three checks share one read transaction, so "nothing due" is true at one point in
    time; a commit landing between two of them cannot hide work that was due throughout."""
    from persistence.sqlite_v2._holder import StoreHolder
    seen: list[bool] = []
    real = StoreHolder.read

    def recording(self: StoreHolder, *, snapshot: bool = False, patience_s: Any = None) -> Any:
        seen.append(snapshot)
        return real(self, snapshot=snapshot, patience_s=patience_s)
    monkeypatch.setattr(StoreHolder, "read", recording)
    store.coordination.prune_delegation_ledger()
    assert seen == [True], seen
