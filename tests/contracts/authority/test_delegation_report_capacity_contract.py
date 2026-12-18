"""Contract cases for the report slot ``record_delegation_dispatch`` reserves.

Every ``pending`` row is an outstanding report promise: a running reservation or a finished, undelivered completion,
claimed or not. A dispatch is refused ``delegation_capacity`` while the others number
``DELEGATION_MAX_DURABLE_PENDING``; delivery, a drop, or the retraction of an unsubmitted dispatch frees a slot (a
claim does not), and existing promises (a reopened completion) are never refused. The cap is shrunk through the spec
module, which both backends read at call time; the clock is pinned through ``time.time``.
"""

from __future__ import annotations

import pytest

from persistence import AuthorityRefusal, DelegationId
from persistence.authority import coordination as coordination_spec
from persistence.authority.coordination import DeliveryState
from tests.contracts.authority.test_delegation_ledger_contract import DEAD, NOW, OWNER, complete, dispatch

CAP = 3


@pytest.fixture
def clock(monkeypatch):
    now = [NOW]
    monkeypatch.setattr("time.time", lambda: now[0])
    return now


@pytest.fixture
def cap(monkeypatch):
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", CAP)
    return monkeypatch


def _refused(coord, did: str) -> None:
    with pytest.raises(AuthorityRefusal) as caught:
        dispatch(coord, did)
    assert caught.value.reason == "delegation_capacity"
    assert coord.get_delegation(delegation_id=DelegationId(did)) is None


def _finished(coord, count: int, prefix: str = "f") -> list[DelegationId]:
    dids = [dispatch(coord, f"{prefix}-{i}") for i in range(count)]
    for did in dids:
        complete(coord, did)
    return dids


def test_the_last_slot_goes_to_exactly_one_dispatch(backend, scope_a, clock, cap):
    coord = backend.open(scope_a).coordination
    for i in range(CAP - 1):
        dispatch(coord, f"r-{i}")
    dispatch(coord, "winner")
    # CONTRACT: the loser is refused before any row exists, so no child work can start for it.
    _refused(coord, "loser")
    # CONTRACT: the winner's own row is not counted against it: a same-id retry at the cap is an id conflict, not a
    # capacity refusal, and leaves the reserved slots unchanged.
    inflight = coord.list_inflight_delegations()
    with pytest.raises(AuthorityRefusal) as caught:
        dispatch(coord, "winner", task={"goal": "again"})
    assert caught.value.reason == "admission_conflict"
    assert coord.list_inflight_delegations() == inflight
    assert len(inflight) == CAP


def test_a_split_dispatch_reserves_a_slot_per_unit_or_none(backend, scope_a, clock, cap):
    coord = backend.open(scope_a).coordination
    for i in range(CAP - 2):
        dispatch(coord, f"r-{i}")

    def split(*dids):
        coord.record_delegation_dispatch(delegation_id=DelegationId(dids[0]), task={"task_indexes": [0]},
                                         origin_session="route", origin_ui_session_id="ui", parent_session_id=None,
                                         owner=OWNER, dispatched_at=NOW,
                                         siblings=tuple((DelegationId(d), {"task_indexes": [i + 1]}) for i, d in enumerate(dids[1:])))

    # CONTRACT: two slots are free, so a three-unit call is refused whole and writes none of its units.
    with pytest.raises(AuthorityRefusal) as caught:
        split("a", "b", "c")
    assert caught.value.reason == "delegation_capacity"
    assert all(coord.get_delegation(delegation_id=DelegationId(d)) is None for d in "abc")
    split("a", "b")
    assert {u.delegation_id for u in coord.list_inflight_delegations()} >= {"a", "b"}
    _refused(coord, "late")

def test_a_claim_holds_the_slot_and_only_settlement_frees_it(backend, scope_a, clock, cap):
    coord = backend.open(scope_a).coordination
    first, second, third = _finished(coord, CAP)
    assert coord.claim_delivery(delegation_id=first, claim_id="c1") is True
    # CONTRACT: claimed, released or deferred, a finished completion is still owed its report.
    _refused(coord, "n-0")
    assert coord.release_delivery(delegation_id=first, claim_id="c1") is True
    assert coord.claim_delivery(delegation_id=first, claim_id="c2") is True
    assert coord.defer_delivery(delegation_id=first, claim_id="c2") is True
    _refused(coord, "n-0")
    assert coord.claim_delivery(delegation_id=first, claim_id="c3") is True
    assert coord.complete_delivery(delegation_id=first, claim_id="c3") is True
    dispatch(coord, "n-0")
    _refused(coord, "n-1")
    assert coord.claim_delivery(delegation_id=second, claim_id="c4") is True
    assert coord.drop_delivery(delegation_id=second, claim_id="c4") is True
    dispatch(coord, "n-1")
    assert coord.mark_delegation_delivered(delegation_id=third) is True
    dispatch(coord, "n-2")
    _refused(coord, "n-3")


def test_an_over_capacity_store_drains_every_promise(backend, scope_a, clock, cap):
    coord = backend.open(scope_a).coordination
    cap.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", CAP + 2)
    owed = _finished(coord, CAP + 2)
    cap.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", CAP)
    # CONTRACT: rows already past the cap (legacy rows, a lowered cap) are kept and offered; new work waits.
    _refused(coord, "n-0")
    coord.prune_delegation_ledger()
    assert [c.delegation_id for c in coord.take_replayable_completions()] == owed
    for index, did in enumerate(owed[:3]):
        assert coord.claim_delivery(delegation_id=did, claim_id=f"c{index}") is True
        assert coord.complete_delivery(delegation_id=did, claim_id=f"c{index}") is True
    dispatch(coord, "n-0")
    _refused(coord, "n-1")
    # CONTRACT: reopening a delivered completion revives an existing promise and is never refused by the cap.
    reopened = coord.reopen_admitted_completion(delegation_id=owed[0])
    assert reopened is not None and reopened.delegation_id == owed[0]
    assert coord.get_delegation(delegation_id=owed[0]).delivery_state is DeliveryState.PENDING
    _refused(coord, "n-1")


def test_a_reservation_starts_no_delivery_clock(backend, scope_a, clock, cap):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "long", at=NOW)
    clock[0] += 49 * 3600
    # CONTRACT: a running reservation is never offered, swept or aged out, however long its child runs.
    assert coord.take_replayable_completions() == ()
    assert coord.has_replayable_completions() is False
    assert coord.sweep_orphaned_completions(now=clock[0], dead_owners=DEAD) == ()
    coord.prune_delegation_ledger()
    assert coord.get_delegation(delegation_id=did).delivery_state is DeliveryState.PENDING
    # CONTRACT: its completion's replay age counts from completion, not dispatch.
    complete(coord, did, at=clock[0])
    assert [c.delegation_id for c in coord.take_replayable_completions()] == [did]
