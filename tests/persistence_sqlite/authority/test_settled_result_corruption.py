"""Corrupt settled-result state_meta rows refuse with storage_unavailable."""

import pytest

from gateway.session_results import admission_result, finish_result
from persistence.core.errors import AuthorityRefusal
from persistence.conversation.sessions import NewSession
from persistence.sqlite.authority._admission_store import admit_session_input, claim_session_input, settle_session_input
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.retirement import _compact_result
from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX, load_result


def _seed_terminal_admission(store, raw_result):
    holder = store.holder()
    store.sessions.create(NewSession(session_id="sess-corrupt", source="cli"))
    epoch = begin_runtime_epoch(holder, instance_id="owner")
    row, _ = admit_session_input(
        holder,
        epoch=epoch,
        principal_id="human",
        session_id="sess-corrupt",
        request_id="req-1",
        payload={"text": "hello"},
    )
    claimed = claim_session_input(holder, epoch=epoch, session_id="sess-corrupt")
    settle_session_input(
        holder,
        epoch=epoch,
        admission_id=row["admission_id"],
        generation=claimed["generation"],
        outcome="completed",
        result={"result": {"final_response": "ok", "messages": []}},
    )
    holder._execute_write(
        lambda conn: conn.execute(
            "UPDATE state_meta SET value=? WHERE key=?",
            (raw_result, RESULT_PREFIX + row["admission_id"]),
        )
    )
    return holder, epoch, claimed


@pytest.mark.parametrize("bad_value", ["{bad", "[1,2]", "null", "123", '"str"'])
def test_load_result_rejects_corrupt_or_non_object_values(bad_value):
    with pytest.raises(AuthorityRefusal) as exc_info:
        load_result(bad_value)
    assert exc_info.value.reason == "storage_unavailable"


@pytest.mark.parametrize("bad_value", ["{bad", "[1,2]"])
def test_settled_result_and_finish_result_refuse_corrupt_result_row(store, bad_value):
    holder, epoch, claimed = _seed_terminal_admission(store, bad_value)
    admission_id = claimed["admission_id"]

    with pytest.raises(AuthorityRefusal) as exc_info:
        store.admissions.settled_result(admission_id=admission_id)
    assert exc_info.value.reason == "storage_unavailable"

    with pytest.raises(AuthorityRefusal) as exc_info:
        store.admissions.settled_result(
            admission_id=admission_id,
            epoch=epoch,
            generation=claimed["generation"],
        )
    assert exc_info.value.reason == "storage_unavailable"

    with pytest.raises(AuthorityRefusal) as exc_info:
        admission_result(store, admission_id)
    assert exc_info.value.reason == "storage_unavailable"

    with pytest.raises(AuthorityRefusal) as exc_info:
        finish_result(store, epoch=epoch, row=claimed, response="fallback", outcome="completed")
    assert exc_info.value.reason == "storage_unavailable"

    with pytest.raises(AuthorityRefusal) as exc_info:
        holder._execute_write(lambda conn: _compact_result(conn, admission_id))
    assert exc_info.value.reason == "storage_unavailable"
