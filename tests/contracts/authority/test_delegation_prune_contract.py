"""Contract cases for ``prune_delegation_ledger`` keeping the report routes still protected.

A unit's route is protected while one of its children's subagent records names it as its ``unit_id`` and is claimed, or is ``resumable`` or ``expired`` and owed its one report (``auto_promised`` set, no ``auto_gave_up``): the give-up failure is routed through that unit row, and a refused continue can restore the promise, so neither the retention delete nor the settled cap may remove it. No pending row is ever pruned: outstanding report promises are bounded at dispatch. The clock is pinned through ``time.time``.
"""

from __future__ import annotations

import pytest

from persistence import DelegationId, SessionId
from persistence.authority.coordination import (
    DELEGATION_MAX_RETAINED_TERMINAL,
    DELEGATION_RETENTION_SECONDS,
)
from persistence.authority.subagents import AutoRefusal, GaveUpCompletion, GiveUpOutcome, SubagentState, SubagentWrite
from persistence.conversation.sessions import NewSession
from tests.contracts.authority.test_delegation_ledger_contract import NOW, complete, dispatch


@pytest.fixture
def clock(monkeypatch):
    now = [NOW]
    monkeypatch.setattr("time.time", lambda: now[0])
    return now


def _child(coord, sid: str, unit: str, *, state=SubagentState.RESUMABLE, **document) -> None:
    write = SubagentWrite(state=state, pinned=True, stop_cause=None, owner_pid=1, owner_started_at=1, document={"unit_id": unit, **document}, expires_at=None)
    assert coord.put_subagent(subagent_id=sid, write=write, expected=None)


def _delivered(coord, did: str) -> DelegationId:
    delegation_id = dispatch(coord, did)
    complete(coord, delegation_id)
    assert coord.mark_delegation_delivered(delegation_id=delegation_id)
    return delegation_id


def test_retention_keeps_a_unit_owed_a_resume(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    owed, gave_up, free, expired = (_delivered(coord, did) for did in ("u-owed", "u-gave-up", "u-free", "u-expired"))
    _child(coord, "c-owed", "u-owed", auto_promised=True)
    _child(coord, "c-gave-up", "u-gave-up", auto_promised=True, auto_gave_up="r")
    _child(coord, "c-free", "u-free")
    _child(coord, "c-expired", "u-expired", state=SubagentState.EXPIRED, auto_promised=True)
    clock[0] += DELEGATION_RETENTION_SECONDS + 1
    coord.prune_delegation_ledger()
    # CONTRACT: an old delivered row is deleted unless a child still owed its report reports through it.
    kept = {did for did in (owed, gave_up, free, expired) if coord.get_delegation(delegation_id=did) is not None}
    assert kept == {owed, expired}


@pytest.mark.parametrize("automatic", [False, True])
def test_prune_preserves_the_report_route_during_a_refused_continue(backend, scope_a, clock, automatic):
    store = backend.open(scope_a)
    parent = SessionId("parent-1")
    store.sessions.create(NewSession(session_id=parent, source="cli"))
    coord = store.coordination
    unit = _delivered(coord, "u-1")
    _child(coord, "sa-1", unit, auto_promised=True)
    clock[0] += DELEGATION_RETENTION_SECONDS + 1
    if automatic:
        claim = coord.claim_auto_resume(subagent_id="sa-1", expected_attempts=0, parent_session_id=parent,
                                        owner_pid=2, owner_started_at=3)
        assert claim.record is not None
    else:
        assert coord.claim_subagent(subagent_id="sa-1", expected_state=SubagentState.RESUMABLE,
                                    owner_pid=2, owner_started_at=3)
    coord.prune_delegation_ledger()
    # CONTRACT: a claimed child's unit survives age pruning; a refused continue leaves it owed and routable; once its
    # give-up is recorded the route is prunable.
    if automatic:
        coord.settle_auto_refusal(subagent_id="sa-1", claimed_at=claim.record.document["auto_last_at"],
                                  kind=AutoRefusal.TRANSIENT, attempts=0, note="full", owner_pid=2)
    else:
        coord.hand_back_subagent(subagent_id="sa-1", state=SubagentState.RESUMABLE, promised=True, owner_pid=2)
    route = coord.get_delegation_route(delegation_id=unit)
    assert route is not None
    report = DelegationId("u-1:auto:sa-1")
    completion = GaveUpCompletion(unit_updated_at=route.updated_at, owner_pid=2, owner_started_at=3,
                                  event={"delegation_id": report, "session_key": route.origin_session,
                                         "completed_at": clock[0]}, result={"status": "failed"})
    outcome = coord.give_up_auto_resume(subagent_id="sa-1", reason="deadline", unit_id=unit, completion=completion)
    assert outcome == GiveUpOutcome.RECORDED
    coord.prune_delegation_ledger()
    assert coord.get_delegation_route(delegation_id=unit) is None
    assert coord.claim_delivery(delegation_id=report, claim_id="parent")
    assert coord.complete_delivery(delegation_id=report, claim_id="parent")


def test_terminal_cap_neither_counts_nor_deletes_kept_units(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    kept = [_delivered(coord, f"u-kept-{i}") for i in range(4)]
    for i, did in enumerate(kept[:3]):
        _child(coord, f"c-{i}", str(did), auto_promised=True)
    _child(coord, "c-claimed", str(kept[3]))
    assert coord.claim_subagent(subagent_id="c-claimed", expected_state=SubagentState.RESUMABLE,
                                owner_pid=2, owner_started_at=3)
    others = []
    for i in range(DELEGATION_MAX_RETAINED_TERMINAL):
        clock[0] += 0.001
        others.append(_delivered(coord, f"u-{i:03d}"))
    coord.prune_delegation_ledger()
    # CONTRACT: the cap counts only unkept terminal rows, so exactly the cap of them stays, and every kept unit stays.
    assert all(coord.get_delegation(delegation_id=did) is not None for did in kept)
    assert all(coord.get_delegation(delegation_id=did) is not None for did in others)
    clock[0] += 1
    extra = _delivered(coord, "u-extra")
    coord.prune_delegation_ledger()
    assert coord.get_delegation(delegation_id=others[0]) is None
    assert coord.get_delegation(delegation_id=extra) is not None
    assert all(coord.get_delegation(delegation_id=did) is not None for did in kept)


def test_prune_never_deletes_a_pending_promise(backend, scope_a, clock):
    """54 finished, undelivered completions beside the 50-row settled cap: every one survives the prune and is replayed
    after it, kept unit or not."""
    coord = backend.open(scope_a).coordination
    settled = _delivered(coord, "s-0000")
    units = []
    for i in range(DELEGATION_MAX_RETAINED_TERMINAL + 4):
        clock[0] += 0.001
        did = dispatch(coord, f"p-{i:04d}")
        complete(coord, did)
        if i < 2:
            _child(coord, f"c-{i:04d}", str(did), auto_promised=True)
        units.append(did)
    coord.prune_delegation_ledger()
    # CONTRACT: the settled cap counts and deletes settled rows only; a pending row is an outstanding promise.
    assert coord.get_delegation(delegation_id=settled) is not None
    assert [c.delegation_id for c in coord.take_replayable_completions()] == units
