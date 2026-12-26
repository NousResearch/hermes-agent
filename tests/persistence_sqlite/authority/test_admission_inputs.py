"""Input validation of the SQLite admission verbs, with the legacy store's behaviour: every refusal writes nothing,
and a list result settles as the empty dict."""

from __future__ import annotations

import pytest

from persistence import FenceStale
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import admission_result_key
from tests.persistence_sqlite.authority._support import dump
from tests.persistence_sqlite.authority._admission_support import EPOCH, admit, claim


@pytest.mark.parametrize(
    "session_id,stale,reason",
    [
        pytest.param(42, False, "invalid_params", id="integer-id"),
        pytest.param(None, False, "invalid_params", id="none-id"),
        pytest.param(42, True, "invalid_params", id="integer-before-stale-epoch"),
        pytest.param("42", True, "stale_epoch", id="string-stale-epoch"),
    ],
)
def test_admit_preserves_input_validation(seeded, session_id, stale, reason):
    path, store, _ = seeded(lambda db, epoch: db.create_session(str(session_id), source="test"))
    before = dump(path)
    error_type = FenceStale if reason == "stale_epoch" else AuthorityRefusal
    with pytest.raises(error_type) as refused:
        store.admissions.admit(epoch=0 if stale else EPOCH, principal_id="owner", session_id=session_id,
                               request_id="request", payload={"text": "hello"})
    assert refused.value.reason == reason
    assert dump(path) == before
    assert store.admissions.list(session_id=str(session_id), pending_only=False) == []


def _queued(db, epoch):
    db.create_session("1", source="cli")
    admit(db, "1", "1", payload={"sid": "1"})


@pytest.mark.parametrize("stale", [False, True])
def test_admission_payload_refusal_comes_before_the_epoch(seeded, stale):
    # The legacy store refuses invalid_params before any read.
    path, store, _ = seeded(_queued)
    before = dump(path)
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.admit(epoch=0 if stale else EPOCH, principal_id="p", session_id="1", request_id="new",
                               payload=[])
    assert refused.value.reason == "invalid_params"
    assert dump(path) == before
    assert len(store.admissions.list(session_id="1")) == 1


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("outcome,result", [("completed", []), ("cancelled", {})])
def test_settlement_validation_matches_the_legacy_store(seeded, stale, outcome, result):
    # The legacy store refuses a cancelled outcome invalid_params
    # before the epoch, and settles a list result as the empty dict compact_result makes of it.
    def seed(db, epoch):
        _queued(db, epoch)
        return claim(db, "1")

    path, store, current = seeded(seed)
    before = dump(path)
    call = lambda: store.admissions.settle(epoch=0 if stale else EPOCH, admission_id=current["admission_id"],
                                           generation=current["generation"], outcome=outcome, result=result)
    if outcome == "completed" and not stale:
        assert call().status == "terminal"
        assert store.admissions.settled_result(admission_id=current["admission_id"]).result == {}
        return
    with pytest.raises(AuthorityRefusal) as refused:
        call()
    assert refused.value.reason == ("invalid_params" if outcome == "cancelled" else "stale_epoch")
    assert dump(path) == before
    assert store.admissions.get(admission_id=current["admission_id"]).status == "started"


@pytest.mark.parametrize("stored", ["{bad", "[]", "null"])
@pytest.mark.parametrize("fenced", [False, True])
def test_unreadable_settled_result_refuses_replay(seeded, stored, fenced):
    def seed(db, epoch):
        _queued(db, epoch)
        return claim(db, "1")

    path, store, current = seeded(seed)
    admission_id = current["admission_id"]
    fence = {"epoch": EPOCH, "generation": current["generation"]}
    store.admissions.settle(admission_id=admission_id, outcome="completed", result={}, **fence)
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE state_meta SET value=? WHERE key=?", (stored, admission_result_key(admission_id))))
    before = dump(path)
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.settled_result(admission_id=admission_id, **(fence if fenced else {}))
    assert refused.value.reason == "storage_unavailable"
    assert dump(path) == before


def test_invalid_string_intent_is_refused_before_any_read(seeded):
    # The legacy store takes the intent string and refuses an unknown one.
    path, store, _ = seeded(_queued)
    before = dump(path)
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.admit(epoch=EPOCH, principal_id="p", session_id="1", request_id="new", payload={},
                               intent="bad")
    assert refused.value.reason == "invalid_params"
    assert dump(path) == before
