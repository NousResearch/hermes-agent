"""The sqlite-v2 coordination repository: the compression lock and the turn lease on ``leases``,
the hygiene streak, handoffs, the delegation ledger, the subagent records and the delivery obligations, with their
statement budgets (G1). Sessions and their edges are seeded as raw rows: the sessions repository is another task's.
The plan gate (G2) covers every statement these modules declare."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from persistence import AuthorityRefusal, DelegationId, ProfileScope, SessionId
from persistence.authority.coordination import (
    DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_MAX_RETAINED_TERMINAL, OBLIGATION_MAX_ATTEMPTS, OBLIGATION_MAX_ROWS,
    DelegationRecovery, DeliveryState, HandoffStatus, OwnerStamp, RecordedOwner, RetryDue,
)
from persistence.authority.subagents import (
    AUTO_RESUME_CANCELLED, GaveUpCompletion, GiveUpOutcome, SubagentLimits, SubagentState, SubagentWrite,
)
from persistence.core.errors import HandoffUnsettled
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from tests.persistence_sqlite_v2 import statement_counting

S = SubagentState
OWNER = OwnerStamp(pid=4242, started_at=1_699_000_000)
DEAD = RecordedOwner(pid=4242, started_at=1_699_000_000)


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profile"
    path.mkdir()
    return path


@pytest.fixture
def backend(home: Path) -> Iterator[SQLiteV2Backend]:
    built = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield built
    finally:
        built.close()


@pytest.fixture
def store(backend: SQLiteV2Backend, home: Path) -> Any:
    return backend.open(ProfileScope(profile_dir=home, name="default"))


@pytest.fixture
def coord(store: Any) -> Any:
    return store.coordination


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding and probes; not repository SQL)."""
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def session(store: Any, sid: str, *, source: str = "cli", created_at: float = 1.0, ended: Optional[str] = None,
            title: Optional[str] = None) -> None:
    raw(store, "INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    raw(store, "INSERT INTO sessions(id, owner_principal_id, created_via, created_at, title) VALUES (?, 'uid:1', ?, ?, ?)",
        (sid, source, created_at, title))
    if ended:
        end(store, sid, ended)


def end(store: Any, sid: str, reason: str) -> None:
    raw(store, "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?", (time.time(), reason, sid))


def link(store: Any, child: str, parent: str, kind: str = "continuation", created_at: float = 2.0) -> None:
    raw(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, ?, ?, ?)",
        (child, kind, parent, created_at))


def epoch(store: Any) -> int:
    return raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, 'i', 0 "
                      "FROM epochs RETURNING epoch")[0][0]


def dead_pid() -> str:
    """The pid of an exited process, stamped as real holders stamp it: Linux probes only its own PID namespace."""
    from process_identity import holder_namespace_token

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    assert proc.wait(timeout=60.0) == 0
    return f"{proc.pid}{holder_namespace_token()}"


@contextmanager
def counted() -> Iterator[list[str]]:
    """The counted statements (G1-00) every holder runs inside the block."""
    seen: list[str] = []

    def observe(_holder_obj: Any, sql: str, _many: bool) -> None:
        seen.append(sql)
    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


# ── compression lock ─────────────────────────────────────────────────────────


def test_compression_lock_single_winner_reacquire_keeps_expiry_and_release_keeps_the_row(store, coord):
    sid = SessionId("s1")
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=300.0) is True
    (expiry,) = raw(store, "SELECT expires_at FROM leases WHERE session_id = 's1' AND resource = 'compaction'")[0]
    assert coord.try_acquire_compression_lock(session_id=sid, holder="b", ttl_seconds=300.0) is False
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=900.0) is True
    assert raw(store, "SELECT expires_at FROM leases WHERE session_id = 's1' AND resource = 'compaction'")[0][0] == expiry
    assert coord.get_compression_lock_holder(session_id=sid) == "a"
    coord.release_compression_lock(session_id=sid, holder="b")              # another holder's release does nothing
    assert coord.get_compression_lock_holder(session_id=sid) == "a"
    coord.release_compression_lock(session_id=sid, holder="a")
    coord.release_compression_lock(session_id=sid, holder="a")              # idempotent
    assert coord.get_compression_lock_holder(session_id=sid) is None
    assert raw(store, "SELECT holder, expires_at FROM leases WHERE session_id = 's1'") == [(None, None)]
    assert coord.try_acquire_compression_lock(session_id=sid, holder="b") is True


def test_compression_lock_expiry_reclaim_owner_revive_and_dead_holder(coord):
    sid = SessionId("s2")
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=-1.0) is True
    assert coord.get_compression_lock_holder(session_id=sid) is None       # expired: no live holder
    assert coord.refresh_compression_lock(session_id=sid, holder="a", ttl_seconds=300.0) is True   # revived
    assert coord.try_acquire_compression_lock(session_id=sid, holder="b") is False
    coord.release_compression_lock(session_id=sid, holder="a")
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=-1.0) is True
    assert coord.try_acquire_compression_lock(session_id=sid, holder="b") is True                 # reclaimed
    assert coord.refresh_compression_lock(session_id=sid, holder="a") is False
    other = SessionId("s3")
    assert coord.try_acquire_compression_lock(session_id=other, holder=f"pid={dead_pid()}:x", ttl_seconds=300.0)
    assert coord.try_acquire_compression_lock(session_id=other, holder="c") is True               # dead holder
    assert coord.try_acquire_compression_lock(session_id=SessionId(""), holder="a") is False
    assert coord.refresh_compression_lock(session_id=sid, holder="") is False


def test_compression_lock_writes_log_and_answer_false_after_teardown(backend, coord):
    backend.close()
    assert coord.try_acquire_compression_lock(session_id=SessionId("s"), holder="a") is False
    assert coord.refresh_compression_lock(session_id=SessionId("s"), holder="a") is False
    coord.release_compression_lock(session_id=SessionId("s"), holder="a")
    assert coord.get_handoff(session_id=SessionId("s")) is None
    assert coord.list_pending_handoffs() == ()
    assert coord.list_active_turn_lease_ids() == ()
    assert coord.reclaim_stale_running_handoffs(error="x") == ()


# ── turn lease ───────────────────────────────────────────────────────────────


def test_turn_lease_key_is_the_compression_conversation(store, coord):
    session(store, "root", ended="compression")
    session(store, "child")
    link(store, "child", "root")
    session(store, "branch")
    link(store, "branch", "root", kind="branch")
    session(store, "tool", source="tool")
    link(store, "tool", "root")
    assert coord.try_acquire_turn_lease(session_id=SessionId("child"), holder="seg", ttl_seconds=300.0) is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("root"), holder="other", ttl_seconds=300.0) is False
    assert coord.refresh_turn_lease(session_id=SessionId("root"), holder="seg", ttl_seconds=300.0) is True
    assert coord.turn_lease_expires_at(session_id=SessionId("root"), holder="seg") is not None
    assert coord.try_acquire_turn_lease(session_id=SessionId("branch"), holder="b", ttl_seconds=300.0) is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("tool"), holder="t", ttl_seconds=300.0) is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("never-created"), holder="g") is True
    coord.release_turn_lease(session_id=SessionId("root"), holder="seg")
    assert coord.try_acquire_turn_lease(session_id=SessionId("child"), holder="other") is True
    assert set(coord.list_active_turn_lease_ids()) == {"root", "branch", "tool", "never-created"}


def test_turn_lease_key_reads_the_parent_end_reason_as_it_stands_now(store, coord):
    session(store, "root")
    session(store, "child")
    link(store, "child", "root")
    assert coord.try_acquire_turn_lease(session_id=SessionId("root"), holder="r") is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("child"), holder="early") is True
    coord.release_turn_lease(session_id=SessionId("child"), holder="early")
    end(store, "root", "compression")
    assert coord.try_acquire_turn_lease(session_id=SessionId("child"), holder="late") is False
    assert coord.refresh_turn_lease(session_id=SessionId("child"), holder="r") is True


def test_turn_lease_reacquire_confirms_without_extending_and_expired_rows_are_reclaimed(store, coord):
    sid = SessionId("s")
    assert coord.try_acquire_turn_lease(session_id=sid, holder="a", ttl_seconds=300.0) is True
    first = coord.turn_lease_expires_at(session_id=sid, holder="a")
    assert coord.try_acquire_turn_lease(session_id=sid, holder="a", ttl_seconds=900.0) is True
    assert coord.turn_lease_expires_at(session_id=sid, holder="a") == first
    assert coord.turn_lease_expires_at(session_id=sid, holder="b") is None
    assert coord.try_acquire_turn_lease(session_id=sid, holder="b") is False
    raw(store, "UPDATE leases SET expires_at = ? WHERE session_id = 's'", (time.time(),))
    assert coord.try_acquire_turn_lease(session_id=sid, holder="b") is True      # expiry at now reclaims
    assert coord.try_acquire_turn_lease(session_id=sid, holder="", ttl_seconds=1) is False
    coord.release_turn_lease(session_id=SessionId(""), holder="a")


def test_an_expired_lock_or_lease_reacquired_by_its_own_holder_is_renewed(coord, monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    sid = SessionId("s")
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=1.0) is True
    assert coord.try_acquire_turn_lease(session_id=sid, holder="a", ttl_seconds=1.0) is True
    now[0] += 5.0
    assert coord.try_acquire_compression_lock(session_id=sid, holder="a", ttl_seconds=60.0) is True
    assert coord.try_acquire_turn_lease(session_id=sid, holder="a", ttl_seconds=60.0) is True
    assert coord.get_compression_lock_holder(session_id=sid) == "a"
    assert coord.turn_lease_expires_at(session_id=sid, holder="a") == now[0] + 60.0
    assert coord.try_acquire_compression_lock(session_id=sid, holder="b") is False
    assert coord.try_acquire_turn_lease(session_id=sid, holder="b") is False


def test_turn_lease_release_and_sweep_keep_the_fence_counters(store, coord, monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    assert coord.try_acquire_turn_lease(session_id=SessionId("old"), holder="ancient", ttl_seconds=1.0) is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("new"), holder="recent", ttl_seconds=86400.0) is True
    raw(store, "UPDATE leases SET generation = 7, revision = 3 WHERE session_id = 'old'")
    now[0] += 86400.0 + 2.0
    assert coord.try_acquire_turn_lease(session_id=SessionId("other"), holder="sweeper") is True
    assert coord.refresh_turn_lease(session_id=SessionId("old"), holder="ancient") is False       # swept
    assert coord.refresh_turn_lease(session_id=SessionId("new"), holder="recent") is True
    assert raw(store, "SELECT holder, generation, revision FROM leases WHERE session_id = 'old'") == [(None, 7, 3)]
    coord.release_turn_lease(session_id=SessionId("new"), holder="recent")
    assert raw(store, "SELECT holder, expires_at FROM leases WHERE session_id = 'new'") == [(None, None)]


def test_turn_lease_contenders_on_threads_get_one_winner(coord):
    barrier = threading.Barrier(2)
    results: list[bool] = []

    def attempt(holder: str) -> None:
        barrier.wait(timeout=30.0)
        results.append(coord.try_acquire_turn_lease(session_id=SessionId("race"), holder=holder))
    threads = [threading.Thread(target=attempt, args=(h,)) for h in ("x", "y")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert sorted(results) == [False, True]


def test_live_turn_lease_listing_drops_expired_dead_and_released(store, coord):
    assert coord.try_acquire_turn_lease(session_id=SessionId("live"), holder="h") is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("dead"), holder=f"pid={dead_pid()}:t") is True
    assert coord.try_acquire_turn_lease(session_id=SessionId("gone"), holder="h", ttl_seconds=0.1) is True
    raw(store, "UPDATE leases SET expires_at = 1 WHERE session_id = 'gone'")
    assert set(coord.list_active_turn_lease_ids()) == {"live"}


# ── hygiene ──────────────────────────────────────────────────────────────────


def test_hygiene_streak_increments_resets_and_ignores_empty_keys(coord):
    assert [coord.increment_hygiene_failure_streak(session_key="k") for _ in range(3)] == [1, 2, 3]
    assert coord.increment_hygiene_failure_streak(session_key="") == 1
    coord.reset_hygiene_failure_streak(session_key="k")
    coord.reset_hygiene_failure_streak(session_key="")
    assert coord.increment_hygiene_failure_streak(session_key="k") == 1


# ── handoffs ─────────────────────────────────────────────────────────────────


def test_handoff_transitions_cas_fail_and_reclaim(store, coord):
    session(store, "a", created_at=2.0, title="A")
    session(store, "b", created_at=1.0)
    sid = SessionId("a")
    assert coord.request_handoff(session_id=SessionId("missing"), platform="telegram") is False
    assert coord.get_handoff(session_id=sid) is None
    assert coord.request_handoff(session_id=sid, platform="telegram") is True
    assert coord.request_handoff(session_id=sid, platform="slack") is False            # in flight
    assert coord.request_handoff(session_id=SessionId("b"), platform="slack") is True
    assert [(h.session_id, h.platform, h.title) for h in coord.list_pending_handoffs()] == [
        ("b", "slack", None), ("a", "telegram", "A")]
    assert coord.has_pending_handoffs() is True
    assert coord.claim_handoff(session_id=sid) is True
    assert coord.claim_handoff(session_id=sid) is False
    assert coord.fail_handoff(session_id=sid, error="x", only_states=(HandoffStatus.PENDING,)) is False
    assert coord.reclaim_stale_running_handoffs(error="e" * 600) == ("a",)
    state = coord.get_handoff(session_id=sid)
    assert state.state is HandoffStatus.FAILED and state.error == "e" * 500
    assert coord.request_handoff(session_id=sid, platform="discord") is True          # failed re-arms
    assert coord.get_handoff(session_id=sid).error is None
    coord.complete_handoff(session_id=sid)
    assert coord.get_handoff(session_id=sid).state is HandoffStatus.COMPLETED
    assert coord.reclaim_stale_running_handoffs(error="x") == ()


def _turn(store: Any, sid: str, status: str, ordinal: int = 1) -> None:
    started = status == "started"
    raw(store, "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
               "payload_digest, owner_epoch, generation, admitted_at, settled_at) "
               "VALUES (?, ?, ?, 'p', ?, 'queue', ?, '{}', '', ?, ?, 0, ?)",
        (f"t-{sid}-{ordinal}", sid, ordinal, f"r{ordinal}", status, 1 if started else None, 1 if started else None,
         1.0 if status == "terminal" else None))


def _run(store: Any, sid: str, status: str) -> None:
    raw(store, "INSERT INTO runs(id, kind, session_id, status, owner_epoch, generation, adoption_digest, created_at, "
               "updated_at, ended_at) VALUES (?, 'child', ?, ?, ?, 0, 'd', 0, 0, ?)",
        (f"run-{sid}", sid, status, epoch(store), 1.0 if status == "terminal" else None))


@pytest.mark.parametrize("seed,reason", [
    (lambda store, coord: _turn(store, "s", "queued"), "session_busy"),
    (lambda store, coord: _turn(store, "s", "started"), "session_busy"),
    (lambda store, coord: _turn(store, "s", "unknown"), "unknown_execution"),
    (lambda store, coord: _run(store, "s", "running"), "session_busy"),
    (lambda store, coord: _run(store, "s", "unknown"), "unknown_execution"),
    (lambda store, coord: coord.try_acquire_turn_lease(session_id=SessionId("s"), holder="t"), "session_busy"),
    (lambda store, coord: coord.try_acquire_compression_lock(session_id=SessionId("s"), holder="c"), "session_busy"),
])
def test_settled_handoff_refuses_while_durable_work_owns_the_session(store, coord, seed, reason):
    session(store, "s")
    coord.request_handoff(session_id=SessionId("s"), platform="x")
    coord.fail_handoff(session_id=SessionId("s"), error="earlier")
    seed(store, coord)
    with pytest.raises(HandoffUnsettled) as raised:
        coord.request_handoff(session_id=SessionId("s"), platform="telegram", require_settled=True)
    assert raised.value.reason == reason and isinstance(raised.value, AuthorityRefusal)
    with pytest.raises(HandoffUnsettled):
        coord.check_handoff_settled(session_id=SessionId("s"))
    assert coord.get_handoff(session_id=SessionId("s")).error == "earlier"            # nothing written


def test_settled_handoff_reads_compression_relatives_and_ignores_terminal_turns(store, coord):
    session(store, "root", ended="compression")
    session(store, "tip")
    link(store, "tip", "root")
    _turn(store, "tip", "terminal")
    assert coord.request_handoff(session_id=SessionId("root"), platform="t", require_settled=True) is True
    _turn(store, "tip", "queued", ordinal=2)
    coord.complete_handoff(session_id=SessionId("root"))
    with pytest.raises(HandoffUnsettled):
        coord.request_handoff(session_id=SessionId("root"), platform="t", require_settled=True)
    assert coord.request_handoff(session_id=SessionId("nobody"), platform="t", require_settled=True) is False


def test_settled_handoff_ignores_dead_holders_and_locks_on_compression_closed_segments(store, coord):
    session(store, "root", ended="compression")
    session(store, "tip")
    link(store, "tip", "root")
    dead = f"pid={dead_pid()}:turn=t"
    assert coord.try_acquire_turn_lease(session_id=SessionId("tip"), holder=dead) is True     # keyed at the root
    assert coord.try_acquire_compression_lock(session_id=SessionId("root"), holder="c") is True
    coord.check_handoff_settled(session_id=SessionId("tip"))
    coord.release_turn_lease(session_id=SessionId("tip"), holder=dead)
    assert coord.try_acquire_turn_lease(session_id=SessionId("tip"), holder="live") is True
    with pytest.raises(HandoffUnsettled) as raised:
        coord.check_handoff_settled(session_id=SessionId("tip"))
    assert raised.value.reason == "session_busy"


# ── delegation ledger ────────────────────────────────────────────────────────


def _dispatch(coord: Any, did: str = "d1", *, parent: str = "p", ui: str = "ui", route: str = "sk") -> DelegationId:
    coord.record_delegation_dispatch(delegation_id=DelegationId(did), origin_session=route, origin_ui_session_id=ui,
                                     parent_session_id=SessionId(parent), dispatched_at=time.time(), owner=OWNER,
                                     task={"goal": "g"}, origin_session_id="os")
    return DelegationId(did)


def _complete(coord: Any, did: DelegationId, *, at: Optional[float] = None, delivery: str = "pending") -> None:
    coord.record_delegation_completion(delegation_id=did, state="completed", completed_at=at or time.time(),
                                       event={"delegation_id": did}, result={"ok": True}, delivery=delivery)


def test_delegation_claims_spend_attempts_and_converge(coord):
    did = _dispatch(coord)
    record = coord.get_delegation(delegation_id=did)
    assert (record.state, record.delivery_state, record.delivery_attempts, record.origin_session_id) == (
        "running", DeliveryState.PENDING, 0, "os")
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0, "v": 1})
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0, "v": 2})
    assert coord.get_delegation(delegation_id=did).result == {"results": [{"task_index": 0, "v": 2}], "partial": True}
    with pytest.raises(AuthorityRefusal):
        coord.record_delegation_completion(delegation_id=did, state="completed", completed_at=1.0, event={},
                                           result={}, delivery="bogus")
    _complete(coord, did)
    assert coord.claim_delivery(delegation_id=did, claim_id="c1") is True
    assert coord.claim_delivery(delegation_id=did, claim_id="c2") is False                     # claimed
    assert coord.defer_delivery(delegation_id=did, claim_id="c1") is True                      # refunded
    assert coord.get_delegation(delegation_id=did).delivery_attempts == 0
    assert coord.claim_delivery(delegation_id=did, claim_id="c2") is True
    assert coord.release_delivery(delegation_id=did, claim_id="c1") is False
    assert coord.release_delivery(delegation_id=did, claim_id="c2") is True
    assert coord.claim_delivery(delegation_id=DelegationId("legacy"), claim_id="c") is True   # no row: no write
    assert coord.claim_delivery(delegation_id=did, claim_id="c3") is True
    assert coord.complete_delivery(delegation_id=did, claim_id="c3") is True
    assert coord.mark_delegation_delivered(delegation_id=did) is False
    reopened = coord.get_admitted_completion(delegation_id=did)
    assert reopened is not None and coord.reopen_admitted_completion(delegation_id=did) == reopened
    spent = coord.get_delegation(delegation_id=did).delivery_attempts
    for attempt in range(spent, DELEGATION_MAX_DELIVERY_ATTEMPTS):
        assert coord.claim_delivery(delegation_id=did, claim_id=f"x{attempt}") is True
        assert coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.PENDING
        assert coord.release_delivery(delegation_id=did, claim_id=f"x{attempt}") is True
    assert coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.DROPPED     # budget spent
    assert coord.claim_delivery(delegation_id=did, claim_id="late") is False
    # main c086220eed6: only a running, unscheduled registration is retracted; a settled row stays
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="r")
    assert coord.get_delegation(delegation_id=did) is not None


def test_replay_orphans_and_recovery(store, coord):
    fresh, stale, alive = _dispatch(coord, "fresh"), _dispatch(coord, "stale"), _dispatch(coord, "alive")
    _complete(coord, fresh)
    _complete(coord, stale, at=time.time() - 3 * 86400)
    assert coord.has_replayable_completions() is True
    assert [c.delegation_id for c in coord.take_replayable_completions()] == ["fresh"]
    assert coord.get_delegation(delegation_id=stale).delivery_state is DeliveryState.DROPPED
    raw(store, "UPDATE delegations SET updated_at = updated_at - 3600")
    now = time.time()
    assert coord.list_orphan_completion_owners(now=now) == frozenset({DEAD})
    assert [o.delegation_id for o in coord.list_orphan_completions(now=now)] == ["fresh"]
    offers = coord.list_orphan_completion_offers(now=now, dead_owners=frozenset({DEAD}))
    assert coord.sweep_orphaned_completions(now=now, dead_owners=frozenset({DEAD})) == offers
    assert coord.sweep_orphaned_completions(now=now, dead_owners=frozenset()) == ()
    inflight = {d.delegation_id: d for d in coord.list_inflight_delegations()}
    assert set(inflight) == {"alive"}
    recovery = DelegationRecovery(delegation_id=alive, expected_state="running",
                                  expected_updated_at=inflight["alive"].updated_at, completed_at=now,
                                  event={"e": 1}, result={"r": 1}, delivery="delivered")
    moved = DelegationRecovery(delegation_id=alive, expected_state="running", expected_updated_at=0.0,
                               completed_at=now, event={}, result={})
    assert coord.recover_abandoned_delegations(recoveries=[moved]) == 0
    assert coord.recover_abandoned_delegations(recoveries=[recovery]) == 1
    recovered = coord.get_delegation(delegation_id=alive)
    assert (recovered.state, recovered.delivery_state) == ("unknown", DeliveryState.DELIVERED)


def test_finished_delegations_by_selector_newest_first(coord):
    for index, did in enumerate(("a", "b", "c")):
        _complete(coord, _dispatch(coord, did, ui="ui-1" if did != "c" else "ui-2"), at=time.time() - 10 + index)
    assert [r.delegation_id for r in coord.list_finished_delegations(origin_ui_session_id="ui-1")] == ["b", "a"]
    assert [r.delegation_id for r in coord.list_finished_delegations(parent_session_id="p", limit=2)] == ["c", "b"]
    assert coord.list_finished_delegations() == ()


def test_prune_keeps_units_a_waiting_child_reports_on(store, coord):
    for index in range(DELEGATION_MAX_RETAINED_TERMINAL + 5):
        did = _dispatch(coord, f"u{index}")
        _complete(coord, did, delivery="delivered")
    coord.put_subagent(subagent_id="child", write=SubagentWrite(
        state=S.RESUMABLE, pinned=False, stop_cause=None, owner_pid=1, owner_started_at=1,
        document={"unit_id": "u0", "auto_promised": True}, expires_at=None), expected=None)
    coord.prune_delegation_ledger()
    (left,) = raw(store, "SELECT COUNT(*) FROM delegations WHERE state != 'running'")[0]
    assert left == DELEGATION_MAX_RETAINED_TERMINAL + 1
    assert coord.get_delegation(delegation_id=DelegationId("u0")) is not None


# ── subagent records ─────────────────────────────────────────────────────────


def _write(state: S = S.RESUMABLE, **document: Any) -> SubagentWrite:
    return SubagentWrite(state=state, pinned=True, stop_cause=None, owner_pid=OWNER.pid,
                         owner_started_at=OWNER.started_at, document={"goal": "g", **document}, expires_at=None)


def test_subagent_reads_on_a_missing_store_create_nothing(home, coord):
    assert coord.has_owed_subagents() is False
    assert coord.list_pinned_subagents(max_resumable=5) == ()
    assert coord.get_subagent(subagent_id="x") is None
    assert not (home / "state.db").exists()


def test_subagent_put_is_a_compare_and_swap_and_limits_apply(coord):
    assert coord.put_subagent(subagent_id="a", write=_write(auto_claim="x", state_extra=1), expected=None) is True
    record = coord.get_subagent(subagent_id="a")
    assert "auto_claim" not in record.document and record.pinned
    assert coord.put_subagent(subagent_id="a", write=_write(), expected=None) is False
    past = SubagentWrite(state=S.STOPPED, pinned=True, stop_cause=None, owner_pid=1, owner_started_at=1,
                         document={}, expires_at=1.0)
    assert coord.put_subagent(subagent_id="a", write=past, expected=record,
                              limits=SubagentLimits(ttl_hours=1.0, max_resumable=4)) is True
    expired = coord.get_subagent(subagent_id="a")
    assert expired.state is S.EXPIRED and not expired.pinned and expired.created_at == record.created_at


def test_subagent_claim_hand_back_and_cancel(coord):
    coord.put_subagent(subagent_id="a", write=_write(auto_promised=True), expected=None)
    assert coord.claim_subagent(subagent_id="a", expected_state=S.RESUMABLE, owner_pid=9, owner_started_at=1) is True
    assert coord.claim_subagent(subagent_id="a", expected_state=S.RESUMABLE, owner_pid=9, owner_started_at=1) is False
    assert coord.get_subagent(subagent_id="a").document["auto_promised"] is False
    assert coord.cancel_manual_subagent_claim(subagent_id="a", state=S.STOPPED, note="halt") is True
    coord.hand_back_subagent(subagent_id="a", state=S.RESUMABLE, promised=True, owner_pid=9)
    record = coord.get_subagent(subagent_id="a")
    assert (record.state, record.pinned, record.document["auto_note"], record.document["auto_promised"]) == (
        S.STOPPED, False, "halt", False)
    assert "auto_cancel" not in record.document


def test_auto_resume_supersedes_for_a_parent_that_moved_on(store, coord):
    session(store, "parent", ended="new_session")
    coord.put_subagent(subagent_id="a", write=_write(auto_promised=True), expected=None)
    claim = coord.claim_auto_resume(subagent_id="a", expected_attempts=0, parent_session_id=SessionId("parent"),
                                    owner_pid=9, owner_started_at=1)
    assert claim.record is None and claim.superseded == "its parent session ended (new_session)"
    record = coord.get_subagent(subagent_id="a")
    assert record.state is S.SUPERSEDED and record.document["auto_promised"] is False
    assert coord.subagent_parent_superseded(parent_session_id=SessionId("nobody")) == \
        "its parent session no longer exists"


def test_auto_resume_follows_the_compression_tip_and_confirms(store, coord):
    session(store, "root", ended="compression")
    session(store, "tip")
    link(store, "tip", "root")
    assert coord.subagent_parent_superseded(parent_session_id=SessionId("root")) is None
    coord.put_subagent(subagent_id="a", write=_write(auto_promised=True), expected=None)
    claim = coord.claim_auto_resume(subagent_id="a", expected_attempts=0, parent_session_id=SessionId("root"),
                                    owner_pid=9, owner_started_at=1)
    assert claim.record is not None and claim.record.document["auto_attempts"] == 1
    assert coord.confirm_auto_start(subagent_id="a") is None
    end(store, "tip", "new_session")
    assert coord.confirm_auto_start(subagent_id="a") == f"{AUTO_RESUME_CANCELLED}: its parent session ended (new_session)"
    assert coord.get_subagent(subagent_id="a").state is S.SUPERSEDED


def test_give_up_records_one_failed_completion_unless_the_route_moved(coord):
    unit = _dispatch(coord, "unit")
    route = coord.get_delegation_route(delegation_id=unit)
    coord.put_subagent(subagent_id="a", write=_write(auto_promised=True, unit_id="unit"), expected=None)
    moved = GaveUpCompletion(unit_updated_at=route.updated_at - 1, event={"delegation_id": "gu"},
                             result={}, owner_pid=1, owner_started_at=1)
    assert coord.give_up_auto_resume(subagent_id="a", reason="r", unit_id=unit,
                                     completion=moved) is GiveUpOutcome.ROUTE_MOVED
    assert coord.get_subagent(subagent_id="a").owed
    good = GaveUpCompletion(unit_updated_at=route.updated_at, event={"delegation_id": "gu"},
                            result={"x": 1}, owner_pid=1, owner_started_at=1)
    assert coord.give_up_auto_resume(subagent_id="a", reason="r", unit_id=unit,
                                     completion=good) is GiveUpOutcome.RECORDED
    assert coord.get_delegation(delegation_id=DelegationId("gu")).state == "failed"
    assert coord.give_up_auto_resume(subagent_id="a", reason="r", unit_id=unit,
                                     completion=good) is GiveUpOutcome.NOT_OWED


def test_supersede_for_session_reaches_every_waiting_child_of_its_units(coord):
    _dispatch(coord, "unit", route="chat-key")
    coord.put_subagent(subagent_id="a", write=_write(auto_promised=True, unit_id="unit"), expected=None)
    coord.put_subagent(subagent_id="b", write=_write(unit_id="other"), expected=None)
    assert coord.supersede_subagents_for_session(note="reset", session_key="chat-key") == 1
    assert coord.get_subagent(subagent_id="a").state is S.SUPERSEDED
    assert coord.get_subagent(subagent_id="b").state is S.RESUMABLE
    assert coord.supersede_subagents_for_session(note="x") == 0


# ── delivery obligations ─────────────────────────────────────────────────────


def _oblige(coord: Any, oid: str, **kw: Any) -> None:
    coord.record_delivery_obligation(obligation_id=oid, session_key="sk", platform=kw.get("platform", "telegram"),
                                     chat_id="c", thread_id=None, content="body", adapter_profile=kw.get("profile"),
                                     owner=kw.get("owner", OWNER))


def test_obligation_sweep_claims_abandons_and_adopts(store, coord):
    _oblige(coord, "fresh")
    _oblige(coord, "flood")
    coord.mark_obligation_failed(obligation_id="flood", error="flood_control:600")
    _oblige(coord, "spent")
    raw(store, "UPDATE deliveries SET attempts = ? WHERE id = 'spent'", (OBLIGATION_MAX_ATTEMPTS,))
    me = OwnerStamp(pid=1, started_at=2)
    claimed = {c.obligation_id: c for c in coord.sweep_recoverable_obligations(owner=me, dead_owners=frozenset({DEAD}))}
    assert claimed["fresh"].needs_marker is False and claimed["fresh"].attempts == 1
    assert claimed["flood"].adopted is True and claimed["flood"].not_before is not None
    assert "spent" not in claimed
    assert raw(store, "SELECT state FROM deliveries WHERE id = 'spent'") == [("abandoned",)]
    assert raw(store, "SELECT state FROM deliveries WHERE id = 'fresh'") == [("sending",)]
    assert coord.list_obligation_owners() == frozenset({RecordedOwner(pid=1, started_at=2)})
    assert coord.release_runtime_obligation_claim(obligation_id="fresh", error="e", owner=me) is True
    assert raw(store, "SELECT state, attempts FROM deliveries WHERE id = 'fresh'") == [("failed", 0)]
    candidates = coord.list_runtime_retry_candidates("telegram", owner=me)
    assert {c.obligation_id for c in candidates} == {"fresh", "flood"}
    fresh = next(c for c in candidates if c.obligation_id == "fresh")
    due = [RetryDue(obligation_id="fresh", updated_at=fresh.updated_at, last_error=fresh.last_error,
                    attempts=fresh.attempts, not_before=0.0)]
    runtime = coord.sweep_failed_obligations_for_runtime("telegram", owner=me, due=due)
    assert [c.obligation_id for c in runtime] == ["fresh"] and runtime[0].runtime_recovery
    assert coord.sweep_failed_obligations_for_runtime("telegram", owner=OwnerStamp(pid=1, started_at=None), due=due) == ()
    coord.mark_obligation_delivered(obligation_id="fresh")
    assert coord.list_owned_failed_obligations(owner=me)[0].platform == "telegram"


def test_obligation_record_prunes_to_the_cap_and_crash_left_replies_dedupe(store, coord):
    for index in range(OBLIGATION_MAX_ROWS + 3):
        _oblige(coord, f"o{index}")
    assert raw(store, "SELECT COUNT(*) FROM deliveries")[0][0] == OBLIGATION_MAX_ROWS
    coord.record_crash_left_reply(obligation_id="crash", session_key="sk", platform="telegram", chat_id="c",
                                  thread_id=None, content="body", since=0.0)
    assert raw(store, "SELECT COUNT(*) FROM deliveries WHERE id = 'crash'")[0][0] == 0
    coord.record_crash_left_reply(obligation_id="crash", session_key="sk2", platform="telegram", chat_id="c",
                                  thread_id=None, content="other", since=0.0)
    assert raw(store, "SELECT state, owner_pid FROM deliveries WHERE id = 'crash'") == [("sending", None)]


# ── statement budgets (G1) ───────────────────────────────────────────────────


def test_turn_lease_acquire_is_constant_in_the_chain_length(store, coord):
    def chain(prefix: str, depth: int) -> str:
        for index in range(depth):
            session(store, f"{prefix}{index}", ended="compression" if index < depth - 1 else None)
            if index:
                link(store, f"{prefix}{index}", f"{prefix}{index - 1}")
        return f"{prefix}{depth - 1}"
    short, deep = chain("s", 2), chain("d", 12)
    budgets = []
    for tip in (short, deep):
        with counted() as seen:
            assert coord.try_acquire_turn_lease(session_id=SessionId(tip), holder=f"h-{tip}") is True
        budgets.append(len(seen))
    assert budgets[0] == budgets[1] <= 5


def test_ledger_prune_and_sweeps_are_constant_in_the_row_count(store, coord):
    def budget(count: int) -> tuple[int, int]:
        raw(store, "DELETE FROM delegations")
        for index in range(count):
            _complete(coord, _dispatch(coord, f"n{count}-{index}"), delivery="delivered")
        with counted() as prune:
            coord.prune_delegation_ledger()
        with counted() as replay:
            coord.take_replayable_completions()
        return len(prune), len(replay)
    assert budget(DELEGATION_MAX_RETAINED_TERMINAL + 2) == budget(DELEGATION_MAX_RETAINED_TERMINAL + 40)
