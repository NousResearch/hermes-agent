"""Contract cases for a claim's recorded network wait: evidence under the claim's exact fence, never a resume right."""

from __future__ import annotations

import pytest

from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
from persistence.authority.admissions import WAIT_ROUTE_UNREACHABLE
from persistence.conversation.sessions import NewSession

SESSION = "sess-wait"
PRINCIPAL = "principal-wait"


def _claimed(store):
    store.sessions.create(NewSession(session_id=SESSION, source="contract"))
    epoch = store.runtime.begin_epoch(instance_id="instance-wait")
    store.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=SESSION, request_id="r1", payload={"text": "r1"})
    return epoch, store.admissions.claim(epoch=epoch, session_id=SESSION)


def _record(store, epoch, row, first=100.0, deadline=3700.0, generation=None):
    return store.admissions.record_wait(epoch=epoch, admission_id=row.admission_id,
                                        generation=row.generation if generation is None else generation,
                                        first_observed_at=first, deadline_at=deadline)


def _stored_waits(backend, scope, store):
    """The admission ids whose wait record is still stored, read beneath ``wait``, which hides a terminal or
    requeued row's record: a drop a verb forgot shows here and nowhere else."""
    if hasattr(backend, "session_db"):
        from persistence.sqlite.authority._runtime import WAIT_PREFIX
        keys = [row[0] for row in backend.session_db(scope)._read_all("SELECT key FROM state_meta")]
        return {key[len(WAIT_PREFIX):] for key in keys if key.startswith(WAIT_PREFIX)}
    from tests.contracts._reference.authority.admissions_rows import _wait_key
    meta = store.admissions._committed()["meta"]
    return {key[1] for key in meta if isinstance(key, tuple) and len(key) == 2 and key == _wait_key(key[1])}


def test_a_recorded_wait_reads_back_at_its_fence_and_never_widens(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    before = store.admissions.get(admission_id=row.admission_id)
    wait = _record(store, epoch, row)
    assert (wait.claim_status, wait.owner_epoch, wait.generation, wait.reason) == ("started", epoch, row.generation, WAIT_ROUTE_UNREACHABLE)
    # CONTRACT: a repeat keeps the first observation and the original deadline; an earlier deadline narrows it.
    assert (_record(store, epoch, row, first=500.0, deadline=9000.0).first_observed_at,
            store.admissions.wait(admission_id=row.admission_id).deadline_at) == (100.0, 3700.0)
    assert _record(store, epoch, row, first=600.0, deadline=2000.0).deadline_at == 2000.0
    assert _stored_waits(backend, scope_a, store) == {row.admission_id}
    # CONTRACT: the row itself (payload, status, fence) is untouched.
    assert store.admissions.get(admission_id=row.admission_id) == before


def test_only_the_current_claim_records_a_wait(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    with pytest.raises(FenceStale) as stale:
        _record(store, epoch + 1, row)
    assert stale.value.kind is StaleFenceKind.STALE_EPOCH
    with pytest.raises(FenceStale) as stale:
        _record(store, epoch, row, generation=row.generation + 1)
    assert stale.value.kind is StaleFenceKind.STALE_GENERATION
    for first, deadline in ((10.0, 5.0), (float("nan"), 5.0), ("1", 5.0)):
        with pytest.raises(AuthorityRefusal) as refused:
            _record(store, epoch, row, first=first, deadline=deadline)
        assert refused.value.reason == "invalid_params"
    assert store.admissions.wait(admission_id=row.admission_id) is None


def test_clear_drops_only_its_own_fence_and_settle_drops_the_rest(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    _record(store, epoch, row)
    assert store.admissions.clear_wait(epoch=epoch, admission_id=row.admission_id, generation=row.generation + 1) is False
    assert store.admissions.wait(admission_id=row.admission_id) is not None
    assert store.admissions.clear_wait(epoch=epoch, admission_id=row.admission_id, generation=row.generation) is True
    assert store.admissions.wait(admission_id=row.admission_id) is None
    assert _stored_waits(backend, scope_a, store) == set()
    assert store.admissions.clear_wait(epoch=epoch, admission_id=row.admission_id, generation=row.generation) is False
    _record(store, epoch, row)
    store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation, outcome="interrupted")
    # CONTRACT: settle drops the record in its own write (``wait`` hides a terminal row's record either way).
    assert _stored_waits(backend, scope_a, store) == set()


def test_a_requeued_or_reclaimed_row_never_reads_an_older_claims_wait(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    _record(store, epoch, row)
    store.admissions.return_claim(epoch=epoch, admission_id=row.admission_id, generation=row.generation,
                                  queued_owner_epoch=row.queued_owner_epoch)
    assert store.admissions.wait(admission_id=row.admission_id) is None
    assert _stored_waits(backend, scope_a, store) == set()
    again = store.admissions.claim(epoch=epoch, session_id=SESSION)
    assert again.admission_id == row.admission_id and store.admissions.wait(admission_id=row.admission_id) is None


def test_an_unknown_claim_retains_evidence_and_grants_nothing(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    _record(store, epoch, row)
    fresh = store.runtime.begin_epoch(instance_id="instance-wait-2")
    store.admissions.recover(epoch=fresh)
    wait = store.admissions.wait(admission_id=row.admission_id)
    assert (wait.claim_status, wait.owner_epoch, wait.first_observed_at, wait.deadline_at) == ("unknown", epoch, 100.0, 3700.0)
    # CONTRACT: the evidence is no claim: the row stays unknown and the next owner cannot record over it.
    assert store.admissions.get(admission_id=row.admission_id).status == "unknown"
    with pytest.raises(FenceStale):
        _record(store, fresh, row)
    with pytest.raises(AuthorityRefusal):
        store.admissions.claim(epoch=fresh, session_id=SESSION)
    assert store.admissions.get(admission_id=row.admission_id).status == "unknown"


def test_resolving_an_interrupted_wait_leaves_no_record(backend, scope_a):
    store = backend.open(scope_a)
    epoch, row = _claimed(store)
    _record(store, epoch, row)
    fresh = store.runtime.begin_epoch(instance_id="instance-wait-3")
    store.admissions.recover(epoch=fresh)
    assert _stored_waits(backend, scope_a, store) == {row.admission_id}
    store.admissions.resolve_unknown(epoch=fresh, admission_id=row.admission_id, generation=row.generation)
    # CONTRACT: the operator's resolution drops the record in its own write.
    assert store.admissions.get(admission_id=row.admission_id).status == "terminal"
    assert _stored_waits(backend, scope_a, store) == set()
