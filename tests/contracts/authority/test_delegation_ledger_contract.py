"""Contract cases for the delegation-ledger verbs of ``CoordinationRepository``.

The clock is pinned through ``time.time`` so ages and windows are exact; the owner probe arrives as data (``dead_owners``), so no case needs a dead process. Record validation is pinned without a backend.
"""

from __future__ import annotations

import pytest

from persistence import AuthorityRefusal, DelegationId, SessionId
from persistence.authority.coordination import (
    DELEGATION_CLAIM_STALE_SECONDS,
    DELEGATION_MAX_DELIVERY_ATTEMPTS,
    DELEGATION_REPLAY_MAX_AGE_SECONDS,
    DelegationRecord,
    DelegationRecovery,
    DeliveryState,
    OwnerStamp,
    PendingCompletion,
    RecordedOwner,
)

NOW = 1_800_000_000.0
OWNER = OwnerStamp(pid=4242, started_at=777)
DEAD = frozenset({RecordedOwner(4242, 777)})


@pytest.fixture
def clock(monkeypatch):
    now = [NOW]
    monkeypatch.setattr("time.time", lambda: now[0])
    return now


def dispatch(coord, did: str, *, at: float = NOW, ui: str = "ui-1", parent: str | None = "parent-1", task=None) -> DelegationId:
    delegation_id = DelegationId(did)
    coord.record_delegation_dispatch(delegation_id=delegation_id, origin_session="route-1", origin_ui_session_id=ui,
                                     parent_session_id=None if parent is None else SessionId(parent), dispatched_at=at, owner=OWNER,
                                     task={"goal": "g"} if task is None else task, origin_session_id="origin-1")
    return delegation_id


def complete(coord, did: DelegationId, *, at: float = NOW, state: str = "completed") -> None:
    coord.record_delegation_completion(delegation_id=did, state=state, completed_at=at, event={"delegation_id": did, "status": state}, result={"status": state})


def test_delegation_record_validates_identity_and_counters():
    with pytest.raises(ValueError):
        DelegationRecord(delegation_id=DelegationId(""), origin_session="k", state="running", dispatched_at=NOW, completed_at=None, result=None,
                         delivery_state=DeliveryState.PENDING, delivery_attempts=0, origin_session_id="")
    with pytest.raises(ValueError):
        DelegationRecord(delegation_id=DelegationId("d"), origin_session="k", state="running", dispatched_at=NOW, completed_at=None, result=None,
                         delivery_state=DeliveryState.PENDING, delivery_attempts=-1, origin_session_id="")


def test_split_dispatch_is_one_decision(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    first, second = DelegationId("first"), DelegationId("second")
    existing = dispatch(coord, "existing")
    complete(coord, existing)
    original = coord.get_delegation(delegation_id=existing)

    def split(last):
        coord.record_delegation_dispatch(delegation_id=first, task={"task_indexes": [0]},
                                         origin_session="route", origin_ui_session_id="ui", parent_session_id=SessionId("p"),
                                         owner=OWNER, dispatched_at=NOW, siblings=((last, {"task_indexes": [1]}),))

    for collision in (existing, first):
        with pytest.raises(AuthorityRefusal, match="^admission_conflict$"):
            split(collision)
        assert not coord.list_inflight_delegations()
        assert coord.get_delegation(delegation_id=existing) == original
    split(second)
    units = {u.delegation_id: u for u in coord.list_inflight_delegations()}
    assert {did: u.task for did, u in units.items()} == {first: {"task_indexes": [0]}, second: {"task_indexes": [1]}}
    assert all((u.origin_session, u.parent_session_id, u.owner_pid) == ("route", "p", OWNER.pid) for u in units.values())


def test_dispatch_cannot_replace_a_retained_id(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-1")
    assert coord.get_delegation(delegation_id=did) == DelegationRecord(
        delegation_id=did, origin_session="route-1", state="running", dispatched_at=NOW, completed_at=None, result=None,
        delivery_state=DeliveryState.PENDING, delivery_attempts=0, origin_session_id="origin-1")
    (inflight,) = coord.list_inflight_delegations()
    assert (inflight.origin_ui_session_id, inflight.parent_session_id, inflight.owner_pid, inflight.owner_started_at, inflight.task, inflight.updated_at) == (
        "ui-1", "parent-1", 4242, 777, {"goal": "g"}, NOW)
    # CONTRACT: an existing id refuses admission_conflict; the row and a live claim are unchanged.
    with pytest.raises(AuthorityRefusal, match="^admission_conflict$"):
        dispatch(coord, "d-1")
    assert coord.list_inflight_delegations() == (inflight,)
    complete(coord, did)
    assert coord.claim_delivery(delegation_id=did, claim_id="first")
    saved = coord.get_delegation(delegation_id=did)
    with pytest.raises(AuthorityRefusal, match="^admission_conflict$"):
        dispatch(coord, "d-1", task={"goal": "again"})
    assert coord.get_delegation(delegation_id=did) == saved
    assert coord.complete_delivery(delegation_id=did, claim_id="first")
    assert coord.get_delegation(delegation_id=DelegationId("missing")) is None


def test_completion_attaches_the_payloads_and_a_missing_row_writes_nothing(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-2")
    clock[0] += 5
    complete(coord, did, at=NOW + 4, state="error")
    record = coord.get_delegation(delegation_id=did)
    assert (record.state, record.completed_at, record.result, record.delivery_state) == ("error", NOW + 4, {"status": "error"}, DeliveryState.PENDING)
    assert coord.list_inflight_delegations() == ()
    complete(coord, DelegationId("ghost"))
    assert coord.get_delegation(delegation_id=DelegationId("ghost")) is None


def test_unit_child_merges_by_task_index_only_while_running(backend, scope_a, clock):
    # CONTRACT: the stored partial gains the entry, replacing one with the same task_index; a missing or non-running row writes nothing.
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-unit")
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0, "status": "error"})
    coord.record_unit_child(delegation_id=did, entry={"task_index": 1, "status": "completed"})
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0, "status": "completed"})
    (inflight,) = coord.list_inflight_delegations()
    assert inflight.result == {"results": [{"task_index": 1, "status": "completed"}, {"task_index": 0, "status": "completed"}], "partial": True}
    complete(coord, did)
    coord.record_unit_child(delegation_id=did, entry={"task_index": 2})
    assert coord.get_delegation(delegation_id=did).result == {"status": "completed"}
    coord.record_unit_child(delegation_id=DelegationId("ghost"), entry={"task_index": 0})
    assert coord.get_delegation(delegation_id=DelegationId("ghost")) is None


def test_recover_abandoned_writes_only_unchanged_rows(backend, scope_a, clock):
    # CONTRACT: each recovery lands only while state and updated_at still match the read; the row becomes unknown with a pending delivery.
    coord = backend.open(scope_a).coordination
    kept, moved = dispatch(coord, "d-kept"), dispatch(coord, "d-moved")
    rows = {row.delegation_id: row for row in coord.list_inflight_delegations()}
    clock[0] += 10
    coord.record_unit_child(delegation_id=moved, entry={"task_index": 0})
    recoveries = [DelegationRecovery(delegation_id=did, expected_state=rows[did].state, expected_updated_at=rows[did].updated_at, completed_at=NOW + 10,
                                     event={"status": "unknown", "delegation_id": did}, result={"status": "unknown"}) for did in (kept, moved)]
    assert coord.recover_abandoned_delegations(recoveries=recoveries) == 1
    record = coord.get_delegation(delegation_id=kept)
    assert (record.state, record.completed_at, record.result, record.delivery_state) == ("unknown", NOW + 10, {"status": "unknown"}, DeliveryState.PENDING)
    assert coord.get_delegation(delegation_id=moved).state == "running"


def test_replayable_completions_order_and_age_drop(backend, scope_a, clock):
    # CONTRACT: the startup read takes finished pending rows with an event by completion time then id; past 48 h a row is dropped unless a live delivery claim holds it, the rest returned and left pending.
    coord = backend.open(scope_a).coordination
    old, b, a = dispatch(coord, "d-old"), dispatch(coord, "d-b"), dispatch(coord, "d-a")
    complete(coord, old, at=NOW - 49 * 3600)
    complete(coord, b, at=NOW - 10)
    complete(coord, a, at=NOW - 10)
    dispatch(coord, "d-running")
    offered = coord.take_replayable_completions()
    assert [item.delegation_id for item in offered] == ["d-a", "d-b"]
    assert offered[0] == PendingCompletion(delegation_id=a, event={"delegation_id": "d-a", "status": "completed"}, completed_at=NOW - 10, dispatched_at=NOW)
    assert coord.get_delegation(delegation_id=old).delivery_state is DeliveryState.DROPPED
    assert coord.get_delegation(delegation_id=a).delivery_state is DeliveryState.PENDING


def test_has_replayable_completions_answers_the_startup_select(backend, scope_a, clock):
    # CONTRACT: true exactly when take_replayable_completions has a row to return or drop.
    coord = backend.open(scope_a).coordination
    assert coord.has_replayable_completions() is False
    did = dispatch(coord, "d-1")
    assert coord.has_replayable_completions() is False
    complete(coord, did, at=NOW - 49 * 3600)
    assert coord.has_replayable_completions() is True
    coord.take_replayable_completions()
    assert coord.has_replayable_completions() is False


def test_startup_expiry_respects_a_live_delivery_claim(backend, scope_a, clock):
    # CONTRACT: past the replay age a live claim is neither offered nor dropped; at 300 s it is live, at 301 s it is dropped with attempts and result kept.
    coord = backend.open(scope_a).coordination
    finished = NOW - DELEGATION_REPLAY_MAX_AGE_SECONDS
    held, lost = (dispatch(coord, name, at=finished - 1) for name in ("held", "lost"))
    for did in (held, lost):
        complete(coord, did, at=finished)
        assert coord.claim_delivery(delegation_id=did, claim_id="owner")
    assert coord.has_replayable_completions()
    assert [event.delegation_id for event in coord.take_replayable_completions()] == [held, lost]

    clock[0] += DELEGATION_CLAIM_STALE_SECONDS
    assert not coord.has_replayable_completions()
    assert coord.take_replayable_completions() == ()
    assert coord.complete_delivery(delegation_id=held, claim_id="owner")
    assert coord.get_delegation(delegation_id=lost).delivery_state is DeliveryState.PENDING

    clock[0] += 1
    assert coord.has_replayable_completions()
    assert coord.take_replayable_completions() == ()
    assert coord.get_delegation(delegation_id=held).delivery_state is DeliveryState.DELIVERED
    expired = coord.get_delegation(delegation_id=lost)
    assert (expired.delivery_state, expired.delivery_attempts) == (DeliveryState.DROPPED, 1)
    assert expired.result == {"status": "completed"}


def test_orphan_sweep_takes_dead_owners_idle_rows(backend, scope_a, clock):
    # CONTRACT: candidates are terminal, pending, with an event, idle past 60 s and without a claim younger than 300 s; a row in exclude_ids or with a live owner (not in dead_owners) is skipped.
    coord = backend.open(scope_a).coordination
    ready, fresh, excluded, claimed = (dispatch(coord, f"d-{name}") for name in ("ready", "fresh", "excluded", "claimed"))
    for did in (ready, excluded, claimed):
        complete(coord, did)
    clock[0] += 61
    assert coord.claim_delivery(delegation_id=claimed, claim_id="live-claim") is True
    complete(coord, fresh)
    clock[0] += 1
    assert coord.list_orphan_completion_owners(now=clock[0]) == DEAD
    assert coord.sweep_orphaned_completions(now=clock[0], dead_owners=frozenset()) == ()
    swept = coord.sweep_orphaned_completions(now=clock[0], exclude_ids=frozenset({excluded}), dead_owners=DEAD)
    assert [item.delegation_id for item in swept] == [ready]
    assert coord.get_delegation(delegation_id=ready).delivery_state is DeliveryState.PENDING
    assert coord.list_orphan_completion_owners(now=NOW) == frozenset()


def test_orphan_candidates_name_their_rows_and_a_lost_copy_is_swept_whatever_its_owner(backend, scope_a, clock):
    # CONTRACT: list_orphan_completions reads each candidate's id, owner stamp and updated_at, by completion time then id; a candidate in lost_ids is taken even when exclude_ids holds it or its owner is not in dead_owners; a row in lost_ids that is no candidate is not.
    coord = backend.open(scope_a).coordination
    kept, lost, fresh = (dispatch(coord, f"d-{name}") for name in ("kept", "lost", "fresh"))
    for did in (kept, lost):
        complete(coord, did)
    clock[0] += 61
    complete(coord, fresh)
    clock[0] += 1
    candidates = coord.list_orphan_completions(now=clock[0])
    assert [(item.delegation_id, item.owner, item.updated_at) for item in candidates] == [(kept, RecordedOwner(4242, 777), NOW), (lost, RecordedOwner(4242, 777), NOW)]
    swept = coord.sweep_orphaned_completions(now=clock[0], exclude_ids=frozenset({lost}), dead_owners=frozenset(), lost_ids=frozenset({lost, fresh}))
    assert [item.delegation_id for item in swept] == [lost]
    assert coord.get_delegation(delegation_id=kept).delivery_state is DeliveryState.PENDING


@pytest.mark.parametrize("recovery", ["orphan_sweep", "startup_claim"])
def test_recovery_drops_a_row_whose_owner_died_holding_the_last_attempt(backend, scope_a, clock, recovery):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-last")
    complete(coord, did)
    for attempt in range(DELEGATION_MAX_DELIVERY_ATTEMPTS):
        assert coord.claim_delivery(delegation_id=did, claim_id=f"c{attempt}") is True
        clock[0] += DELEGATION_CLAIM_STALE_SECONDS + 1
    if recovery == "orphan_sweep":
        assert coord.sweep_orphaned_completions(now=clock[0], dead_owners=DEAD) == ()
    else:
        (offer,) = coord.take_replayable_completions()
        assert coord.claim_delivery(delegation_id=offer.delegation_id, claim_id="restart") is False
    row = coord.get_delegation(delegation_id=did)
    assert (row.delivery_state, row.delivery_attempts) == (DeliveryState.DROPPED, DELEGATION_MAX_DELIVERY_ATTEMPTS)
    assert row.result == {"status": "completed"}
    assert coord.take_replayable_completions() == ()


def test_orphan_offers_read_what_the_sweep_returns_without_its_drops(backend, scope_a, clock):
    # CONTRACT: list_orphan_completion_offers returns what sweep_orphaned_completions returns for the same arguments, in its order, and writes nothing: a spent row and a row past the replay age stay pending until the sweep drops them.
    coord = backend.open(scope_a).coordination
    ready, excluded, spent, old = (dispatch(coord, f"d-{name}") for name in ("ready", "excluded", "spent", "old"))
    for did in (ready, excluded, spent):
        complete(coord, did)
    complete(coord, old, at=NOW - 49 * 3600)
    for attempt in range(DELEGATION_MAX_DELIVERY_ATTEMPTS):
        assert coord.claim_delivery(delegation_id=spent, claim_id=f"c{attempt}") is True
        clock[0] += 301
    sweep = dict(now=clock[0], exclude_ids=frozenset({excluded}), dead_owners=DEAD)
    offers = coord.list_orphan_completion_offers(**sweep)
    assert [item.delegation_id for item in offers] == [ready]
    assert {coord.get_delegation(delegation_id=did).delivery_state for did in (spent, old)} == {DeliveryState.PENDING}
    assert [item.delegation_id for item in coord.list_orphan_completion_offers(
        now=clock[0], exclude_ids=frozenset({excluded}), dead_owners=frozenset(), lost_ids=frozenset({excluded}))] == [excluded]
    assert coord.sweep_orphaned_completions(**sweep) == offers
    assert {coord.get_delegation(delegation_id=did).delivery_state for did in (spent, old)} == {DeliveryState.DROPPED}


def test_delivery_claim_settle_lifecycle(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-claim")
    complete(coord, did)
    # CONTRACT: one claimant at a time, one attempt spent per claim; a missing row is admitted without a write.
    assert coord.claim_delivery(delegation_id=did, claim_id="c1") is True
    assert coord.claim_delivery(delegation_id=did, claim_id="c2") is False
    assert coord.claim_delivery(delegation_id=DelegationId("legacy"), claim_id="c") is True
    assert coord.get_delegation(delegation_id=DelegationId("legacy")) is None
    # CONTRACT: every settle needs the claim; defer refunds the attempt.
    for settle in (coord.release_delivery, coord.defer_delivery, coord.drop_delivery, coord.complete_delivery):
        assert settle(delegation_id=did, claim_id="wrong") is False
    assert coord.defer_delivery(delegation_id=did, claim_id="c1") is True
    assert coord.get_delegation(delegation_id=did).delivery_attempts == 0
    assert coord.claim_delivery(delegation_id=did, claim_id="c2") is True
    assert coord.release_delivery(delegation_id=did, claim_id="c2") is True
    assert coord.claim_delivery(delegation_id=did, claim_id="c3") is True
    assert coord.complete_delivery(delegation_id=did, claim_id="c3") is True
    record = coord.get_delegation(delegation_id=did)
    assert (record.delivery_state, record.delivery_attempts) == (DeliveryState.DELIVERED, 2)
    assert coord.claim_delivery(delegation_id=did, claim_id="c4") is False
    dropped = dispatch(coord, "d-drop")
    complete(coord, dropped)
    assert coord.claim_delivery(delegation_id=dropped, claim_id="c") is True
    assert coord.drop_delivery(delegation_id=dropped, claim_id="c") is True
    assert coord.get_delegation(delegation_id=dropped).delivery_state is DeliveryState.DROPPED


def _delivered_after(coord, did: DelegationId, claims: int) -> None:
    """Spend ``claims`` attempts (all but the last released), then complete under the last claim."""
    for attempt in range(claims - 1):
        assert coord.claim_delivery(delegation_id=did, claim_id=f"r{attempt}") is True
        assert coord.release_delivery(delegation_id=did, claim_id=f"r{attempt}") is True
    assert coord.claim_delivery(delegation_id=did, claim_id="last") is True
    assert coord.complete_delivery(delegation_id=did, claim_id="last") is True


def test_admitted_completion_reads_what_the_reopen_returns_without_its_write(backend, scope_a, clock):
    # CONTRACT: get_admitted_completion returns what reopen_admitted_completion returns and writes nothing: None for a row not delivered, a spent budget, a row past the replay age or a missing row.
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-admitted")
    complete(coord, did)
    assert coord.get_admitted_completion(delegation_id=did) is None
    _delivered_after(coord, did, 1)
    admitted = coord.get_admitted_completion(delegation_id=did)
    assert admitted is not None and admitted.delegation_id == did
    assert coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.DELIVERED
    assert coord.reopen_admitted_completion(delegation_id=did) == admitted
    spent = dispatch(coord, "d-admitted-spent")
    complete(coord, spent)
    _delivered_after(coord, spent, DELEGATION_MAX_DELIVERY_ATTEMPTS)
    old = dispatch(coord, "d-admitted-old")
    complete(coord, old, at=NOW - 49 * 3600)
    _delivered_after(coord, old, 1)
    for unoffered in (spent, old):
        assert coord.get_admitted_completion(delegation_id=unoffered) is None
        assert coord.get_delegation(delegation_id=unoffered).delivery_state is DeliveryState.DELIVERED
    assert coord.get_admitted_completion(delegation_id=DelegationId("ghost")) is None


def test_reopen_admitted_completion(backend, scope_a, clock):
    # CONTRACT: a delivered row with an event returns to pending and is returned; a spent budget drops it; a row not delivered, or missing, returns None.
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-reopen")
    complete(coord, did)
    assert coord.reopen_admitted_completion(delegation_id=did) is None
    _delivered_after(coord, did, 1)
    reopened = coord.reopen_admitted_completion(delegation_id=did)
    assert reopened is not None and reopened.delegation_id == did
    assert coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.PENDING
    spent = dispatch(coord, "d-spent")
    complete(coord, spent)
    _delivered_after(coord, spent, DELEGATION_MAX_DELIVERY_ATTEMPTS)
    assert coord.reopen_admitted_completion(delegation_id=spent) is None
    assert coord.get_delegation(delegation_id=spent).delivery_state is DeliveryState.DROPPED
    old = dispatch(coord, "d-old")
    complete(coord, old, at=NOW - 49 * 3600)
    _delivered_after(coord, old, 1)
    assert coord.reopen_admitted_completion(delegation_id=old) is None
    assert coord.get_delegation(delegation_id=old).delivery_state is DeliveryState.DROPPED
    assert coord.reopen_admitted_completion(delegation_id=DelegationId("ghost")) is None


def test_delete_unscheduled_delegation_removes_the_row(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-unscheduled", task={"registration_id": "r"})
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="r")
    assert coord.get_delegation(delegation_id=did) is None
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="r")


def test_retract_only_the_unstarted_registration(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "same-id", task={"registration_id": "first"})
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="first")
    dispatch(coord, "same-id", task={"registration_id": "second"})
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="first")
    assert coord.get_delegation(delegation_id=did).state == "running"
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="second")
    assert coord.get_delegation(delegation_id=did) is None

    dispatch(coord, "same-id", task={"registration_id": "third"})
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0, "status": "completed"})
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="third")
    assert coord.get_delegation(delegation_id=did).result["partial"] is True
    complete(coord, did)
    coord.delete_unscheduled_delegation(delegation_id=did, registration_id="third")
    assert coord.get_delegation(delegation_id=did).state == "completed"


def test_prune_keeps_bounded_terminal_history(backend, scope_a, clock):
    # CONTRACT: delivered rows untouched for 7 days go; then settled rows past 50 go, delivered first, then oldest
    # first; running rows and pending completions (outstanding report promises) stay, however many.
    coord = backend.open(scope_a).coordination
    stale = dispatch(coord, "d-stale")
    complete(coord, stale)
    _delivered_after(coord, stale, 1)
    clock[0] += 7 * 86400 + 1
    running = dispatch(coord, "d-live")
    for index in range(52):
        did = dispatch(coord, f"d-t{index:02d}")
        complete(coord, did)
        clock[0] += 1
        if index == 0:  # the oldest settled row, dropped
            assert coord.claim_delivery(delegation_id=did, claim_id="c") is True
            assert coord.drop_delivery(delegation_id=did, claim_id="c") is True
        else:
            _delivered_after(coord, did, 1)
    pending = [dispatch(coord, f"d-p{index:02d}") for index in range(3)]
    for did in pending:
        complete(coord, did)
    coord.prune_delegation_ledger()
    assert coord.get_delegation(delegation_id=stale) is None
    assert coord.get_delegation(delegation_id=running) is not None
    assert coord.get_delegation(delegation_id=DelegationId("d-t00")).delivery_state is DeliveryState.DROPPED
    assert coord.get_delegation(delegation_id=DelegationId("d-t01")) is None
    assert coord.get_delegation(delegation_id=DelegationId("d-t02")) is None
    assert coord.get_delegation(delegation_id=DelegationId("d-t03")) is not None
    assert all(coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.PENDING for did in pending)


def test_list_finished_delegations_reads_recent_terminal_rows_by_selector(backend, scope_a, clock):
    # CONTRACT: either selector matches; terminal rows completed within 24 h, newest first, at most ``limit``; no selector reads nothing; task and result are objects.
    coord = backend.open(scope_a).coordination
    first = dispatch(coord, "d-f1", ui="ui-x", parent=None)
    second = dispatch(coord, "d-f2", ui="other", parent="parent-x")
    old = dispatch(coord, "d-f3", ui="ui-x")
    dispatch(coord, "d-f4", ui="ui-x")
    complete(coord, first, at=NOW - 10, state="error")
    complete(coord, second, at=NOW - 5)
    complete(coord, old, at=NOW - 25 * 3600)
    rows = coord.list_finished_delegations(origin_ui_session_id="ui-x", parent_session_id="parent-x")
    assert [(row.delegation_id, row.state, row.task, row.result) for row in rows] == [
        (second, "completed", {"goal": "g"}, {"status": "completed"}), (first, "error", {"goal": "g"}, {"status": "error"})]
    assert [row.delegation_id for row in coord.list_finished_delegations(origin_ui_session_id="ui-x", limit=1)] == [first]
    assert coord.list_finished_delegations() == ()
    assert [row.delegation_id for row in coord.list_finished_delegations(origin_ui_session_id="ui-x", now=NOW - 24 * 3600)] == [first, old]
    # Each ``parent_session_ids`` entry is one more parent selector, ordered and bounded with the rest in one read.
    third = dispatch(coord, "d-f5", ui="", parent="parent-y")
    dispatch(coord, "d-f6", ui="", parent="parent-z")
    complete(coord, third, at=NOW - 7)
    complete(coord, DelegationId("d-f6"), at=NOW - 1)
    assert [row.delegation_id for row in coord.list_finished_delegations(
        parent_session_id="parent-x", parent_session_ids=("parent-y",))] == [second, third]
    assert [row.delegation_id for row in coord.list_finished_delegations(
        parent_session_ids=("parent-x", "parent-y"), limit=1)] == [second]


def test_only_a_running_row_is_in_flight(backend, scope_a, clock):
    # CONTRACT: ``running`` is the one in-flight state; a row stored with any other state, ``finalizing`` included, is finished for the in-flight read, the finished read and the orphan sweep.
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-fin")
    complete(coord, did, state="finalizing")
    assert coord.list_inflight_delegations() == ()
    assert [(row.delegation_id, row.state) for row in coord.list_finished_delegations(origin_ui_session_id="ui-1")] == [(did, "finalizing")]
    clock[0] += 61
    assert [item.delegation_id for item in coord.list_orphan_completions(now=clock[0])] == [did]



def test_delegation_ledger_two_profile_isolation(backend, scope_a, scope_b, clock):
    # CONTRACT: the ledger is per profile: a colliding delegation id is two rows, and a claim in one profile leaves the other's row claimable.
    coord_a, coord_b = backend.open(scope_a).coordination, backend.open(scope_b).coordination
    did = dispatch(coord_a, "d-shared")
    dispatch(coord_b, "d-shared", task={"goal": "b"})
    complete(coord_a, did)
    complete(coord_b, did, state="error")
    assert coord_b.claim_delivery(delegation_id=did, claim_id="b") is True
    assert coord_a.get_delegation(delegation_id=did).delivery_attempts == 0
    assert coord_a.claim_delivery(delegation_id=did, claim_id="a") is True
    assert (coord_a.get_delegation(delegation_id=did).state, coord_b.get_delegation(delegation_id=did).state) == ("completed", "error")
    assert coord_a.complete_delivery(delegation_id=did, claim_id="b") is False


def test_live_delegation_owners_are_the_active_rows_stamps(backend, scope_a, scope_b, clock):
    coord = backend.open(scope_a).coordination
    assert coord.list_active_delegation_owners() == ()
    dispatch(coord, "d-running")
    coord.record_delegation_dispatch(delegation_id=DelegationId("d-legacy"), origin_session="route-1", origin_ui_session_id="ui-1",
                                     parent_session_id=None, dispatched_at=NOW, owner=OwnerStamp(pid=0, started_at=None), task={"goal": "g"})
    # Each state's row carries its own owner stamp, so the answer shows which states were read.
    states = ("stalling", "finalizing", "completed", "error", "unknown")
    for started_at, state in enumerate(states, start=1):
        row = DelegationId(f"d-{state}")
        coord.record_delegation_dispatch(delegation_id=row, origin_session="route-1", origin_ui_session_id="ui-1", parent_session_id=None,
                                         dispatched_at=NOW, owner=OwnerStamp(pid=4242, started_at=started_at), task={"goal": "g"})
        coord.record_delegation_completion(delegation_id=row, state=state, completed_at=NOW, event={"type": state}, result={})
    # CONTRACT: the stored owner stamp of every running, stalling or finalizing row, unset values kept, finished rows left out; the caller probes liveness.
    assert sorted(coord.list_active_delegation_owners(), key=repr) == sorted(
        [RecordedOwner(4242, 777), RecordedOwner(4242, 1), RecordedOwner(4242, 2), RecordedOwner(0, None)], key=repr)
    assert backend.open(scope_b).coordination.list_active_delegation_owners() == ()


def test_corrupt_json_columns_do_not_abort_ledger_reads(backend, backend_name, scope_a, clock):
    # CONTRACT: one undecodable JSON column must not abort the replay, orphan sweep, admitted reopen, inflight sweep or a record read; those readers decode it as an empty object, as list_finished_delegations already does.
    if backend_name != "sqlite":
        return  # only the SQLite ledger stores raw JSON text that can be corrupted in place
    coord = backend.open(scope_a).coordination
    done = dispatch(coord, "d-done")
    complete(coord, done)
    delivered = dispatch(coord, "d-delivered")
    complete(coord, delivered)
    assert coord.claim_delivery(delegation_id=delivered, claim_id="owner")
    assert coord.complete_delivery(delegation_id=delivered, claim_id="owner")
    running = dispatch(coord, "d-running")

    def corrupt(column: str, did: DelegationId) -> None:
        backend.session_db(scope_a)._execute_write(
            lambda conn: conn.execute(
                f"UPDATE async_delegations SET {column}=? WHERE delegation_id=?", ("{bad", did)))

    corrupt("event_json", done)
    corrupt("result_json", done)
    corrupt("event_json", delivered)
    corrupt("task_json", running)
    corrupt("result_json", running)

    replayed = coord.take_replayable_completions()
    assert [item.delegation_id for item in replayed] == [done]
    assert replayed[0].event == {}

    clock[0] += 61
    assert [item.delegation_id for item in coord.list_orphan_completion_offers(
        now=clock[0], dead_owners=DEAD)] == [done]
    assert coord.get_admitted_completion(delegation_id=delivered).event == {}

    assert coord.get_delegation(delegation_id=done).result == {}
    (inflight,) = coord.list_inflight_delegations()
    assert (inflight.delegation_id, inflight.task, inflight.result) == (running, {}, {})

    finished = {row.delegation_id: row for row in coord.list_finished_delegations(origin_ui_session_id="ui-1")}
    assert finished[done].result == {}
    assert finished[delivered].result == {"status": "completed"}
