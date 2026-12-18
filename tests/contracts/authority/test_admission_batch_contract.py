"""Contract cases for a grouped claim: ``claim(batch=...)`` starts the FIFO head and its exact next siblings as one execution, and return, settle, unknown marking, recovery and resolution move every member together."""

from __future__ import annotations

import pytest

from persistence import AuthorityRefusal, FenceStale
from persistence.authority.admissions import ANY_HEAD, CapturedResult
from persistence.conversation.sessions import NewSession

SESSION = "sess-batch"
PRINCIPAL = "principal-batch"


def _seed(store) -> int:
    store.sessions.create(NewSession(session_id=SESSION, source="contract"))
    return store.runtime.begin_epoch(instance_id="instance-batch")


def _admit(store, epoch: int, request_id: str, principal_id: str = PRINCIPAL):
    record, created = store.admissions.admit(epoch=epoch, principal_id=principal_id, session_id=SESSION, request_id=request_id,
                                             payload={"text": request_id})
    assert created
    return record


def _queue(store, epoch: int, *request_ids: str):
    return [_admit(store, epoch, request_id) for request_id in request_ids]


def _states(store) -> dict[str, tuple]:
    return {row.request_id: (row.status, row.outcome, row.owner_epoch, row.generation)
            for row in store.admissions.list(session_id=SESSION, pending_only=False)}


def test_a_grouped_claim_starts_head_and_exact_siblings_as_one_execution(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head, first, second, _behind = _queue(store, epoch, "r1", "r2", "r3", "r4")
    # CONTRACT: one generation bump starts the head and every sibling under this epoch; the row behind the batch stays queued.
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=head.admission_id, batch=(first.admission_id, second.admission_id))
    assert claimed.admission_id == head.admission_id and claimed.generation == 1
    assert store.sessions.get(SESSION).runtime_generation == 1
    assert [s.admission_id for s in claimed.batch] == [first.admission_id, second.admission_id]
    assert all(s.status == "started" and s.generation == 1 and s.owner_epoch == epoch and s.batch == () for s in claimed.batch)
    assert all(s.transcript_mark == claimed.transcript_mark and s.queued_owner_epoch == epoch for s in claimed.batch)
    # CONTRACT: payloads are untouched by a grouped claim.
    assert [s.payload for s in claimed.batch] == [first.payload, second.payload]
    assert _states(store)["r4"] == ("queued", None, epoch, None)
    # CONTRACT: the started execution blocks the next claim until it settles.
    assert store.admissions.claim(epoch=epoch, session_id=SESSION) is None
    # CONTRACT: a started sibling is not cancellable.
    with pytest.raises(FenceStale):
        store.admissions.cancel(epoch=epoch, admission_id=first.admission_id)


@pytest.mark.parametrize("shape", ["cancelled", "reordered", "skips", "past_tail"])
def test_a_stale_batch_prefix_claims_nothing(backend, scope_a, shape):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head, first, second = _queue(store, epoch, "r1", "r2", "r3")
    batch = {"cancelled": (first.admission_id,), "reordered": (second.admission_id, first.admission_id),
             "skips": (second.admission_id,), "past_tail": (first.admission_id, second.admission_id, "absent")}[shape]
    if shape == "cancelled":
        store.admissions.cancel(epoch=epoch, admission_id=first.admission_id)
    before = _states(store)
    # CONTRACT: the queued rows after the head must begin with exactly ``batch``, else False and nothing moves.
    assert store.admissions.claim(epoch=epoch, session_id=SESSION, head=head.admission_id, batch=batch) is False
    assert _states(store) == before and store.sessions.get(SESSION).runtime_generation == 0


@pytest.mark.parametrize("head_kind,batch", [("any", ("x",)), ("none", ("x",)), ("head", ("HEAD",)), ("head", ("x", "x")), ("head", ("",))])
def test_a_malformed_batch_is_invalid_params(backend, scope_a, head_kind, batch):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head = _admit(store, epoch, "r1")
    head_arg = {"any": ANY_HEAD, "none": None, "head": head.admission_id}[head_kind]
    batch = tuple(head.admission_id if item == "HEAD" else item for item in batch)
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.claim(epoch=epoch, session_id=SESSION, head=head_arg, batch=batch)
    assert refused.value.reason == "invalid_params"
    assert _states(store)["r1"] == ("queued", None, epoch, None)


def test_return_claim_restores_every_member(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    rows = _queue(store, epoch, "r1", "r2", "r3")
    before = _states(store)
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=rows[0].admission_id, batch=(rows[1].admission_id, rows[2].admission_id))
    siblings = {s.admission_id: s.queued_owner_epoch for s in claimed.batch}
    # CONTRACT: ``batch`` must name exactly the execution's other members; a partial map is refused and nothing moves.
    for wrong in (None, {rows[1].admission_id: epoch}):
        with pytest.raises(AuthorityRefusal) as refused:
            store.admissions.return_claim(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                          queued_owner_epoch=claimed.queued_owner_epoch, batch=wrong)
        assert refused.value.reason == "invalid_params"
    assert {state[0] for state in _states(store).values()} == {"started"}
    returned = store.admissions.return_claim(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                             queued_owner_epoch=claimed.queued_owner_epoch, batch=siblings)
    # CONTRACT: every member is queued again with its own queued owner epoch, the generation is back, and a replay is unchanged.
    assert returned.status == "queued" and _states(store) == before
    assert store.sessions.get(SESSION).runtime_generation == 0
    assert store.admissions.return_claim(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                         queued_owner_epoch=claimed.queued_owner_epoch, batch=siblings) == returned
    assert [r.admission_id for r in store.admissions.list(session_id=SESSION)] == [r.admission_id for r in rows]


def test_settle_resolves_every_member_identically_and_replays_by_request(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head, sibling, behind = _queue(store, epoch, "r1", "r2", "r3")
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=head.admission_id, batch=(sibling.admission_id,))
    result = {"result": {"final_response": "both"}}
    store.admissions.settle(epoch=epoch, admission_id=head.admission_id, generation=claimed.generation, outcome="completed", result=result)
    # CONTRACT: every member goes terminal with the same outcome and its own stored result.
    states = _states(store)
    assert states["r1"][:2] == states["r2"][:2] == ("terminal", "completed")
    for admission_id in (head.admission_id, sibling.admission_id):
        assert store.admissions.settled_result(admission_id=admission_id).result == result
    # CONTRACT: an exact retry of a sibling's request replays its terminal row without a new admission.
    replay, created = store.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=SESSION, request_id="r2", payload={"text": "r2"})
    assert not created and replay.admission_id == sibling.admission_id and replay.status == "terminal"
    # CONTRACT: a second settle of a member is stale; the FIFO advances to the row behind the batch.
    with pytest.raises(FenceStale):
        store.admissions.settle(epoch=epoch, admission_id=sibling.admission_id, generation=claimed.generation, outcome="completed")
    assert store.admissions.claim(epoch=epoch, session_id=SESSION).admission_id == behind.admission_id


def test_mark_unknown_and_resolution_through_a_sibling_move_the_whole_execution(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head, sibling = _queue(store, epoch, "r1", "r2")
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=head.admission_id, batch=(sibling.admission_id,))
    # CONTRACT: a failed settlement marks every started member unknown; the FIFO pauses for the operator.
    assert store.admissions.mark_unknown(epoch=epoch, admission_id=head.admission_id, generation=claimed.generation) == "unknown"
    assert {s[0] for s in _states(store).values()} == {"unknown"}
    assert {r.admission_id for r in store.admissions.list_unknown()} >= {head.admission_id, sibling.admission_id}
    # CONTRACT: resolving any member resolves the execution; a captured result of this owner is stored for each.
    captured = CapturedResult("completed", {"result": {"final_response": "kept"}})
    store.admissions.resolve_unknown(epoch=epoch, admission_id=sibling.admission_id, generation=claimed.generation, captured=captured)
    assert {s[:2] for s in _states(store).values()} == {("terminal", "completed")}
    assert store.admissions.settled_result(admission_id=head.admission_id).result == {"result": {"final_response": "kept"}}
    assert store.admissions.settled_result(admission_id=sibling.admission_id).result == {"result": {"final_response": "kept"}}


def test_recovery_marks_every_member_unknown_until_the_operator_resolves(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    head = _admit(store, epoch, "auto-1", principal_id="automation")
    human = _admit(store, epoch, "human-1")
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=head.admission_id, batch=(human.admission_id,))
    rotated = store.runtime.begin_epoch(instance_id="next")
    # CONTRACT: the lost execution's members all go unknown (one count each), keep their shared epoch and generation, and keep their payloads.
    assert store.admissions.recover(epoch=rotated) == 2
    unknown = {r.admission_id: r for r in store.admissions.list(session_id=SESSION)}
    assert {r.status for r in unknown.values()} == {"unknown"}
    assert {(r.owner_epoch, r.generation) for r in unknown.values()} == {(epoch, claimed.generation)}
    assert unknown[human.admission_id].payload == human.payload
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.claim(epoch=rotated, session_id=SESSION)
    assert refused.value.reason == "unknown_execution"
    store.admissions.resolve_unknown(epoch=rotated, admission_id=head.admission_id, generation=claimed.generation, notice="lost")
    assert {s[:2] for s in _states(store).values()} == {("terminal", "interrupted")}
    assert store.admissions.claim(epoch=rotated, session_id=SESSION) is None
