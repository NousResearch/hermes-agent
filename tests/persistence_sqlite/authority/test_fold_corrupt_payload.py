"""A queued completion whose stored payload cannot be decoded refuses the fold with a contract error instead of
leaking JSONDecodeError/TypeError: the admission row and the new batch are left as they were."""

from __future__ import annotations

import pytest

from persistence.authority.admissions import QueuedFold
from persistence.conversation.sessions import NewSession
from persistence.core.errors import PermanentStoreError
from tests.fixtures.storage_holder import raw_holder

SESSION = "sess-corrupt-fold"


@pytest.mark.parametrize("stored", ["{bad", "[1,2]"])
def test_a_corrupt_queued_payload_refuses_the_fold(backend, scope_a, stored):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SESSION, source="contract"))
    epoch = store.runtime.begin_epoch(instance_id="corrupt-fold")
    done, _ = store.admissions.admit(epoch=epoch, principal_id="p", session_id=SESSION, request_id="done-1",
                                     payload={"text": "done-1"})
    holder = raw_holder(store)
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET payload_json=? WHERE admission_id=?", (stored, done.admission_id)))

    with pytest.raises(PermanentStoreError, match="corrupt"):
        store.admissions.admit(epoch=epoch, principal_id="p", session_id=SESSION, request_id="batch-1",
                               payload={"text": "batch-1"}, fold=QueuedFold(done.admission_id, frozenset()))

    rows = holder._execute_write(lambda conn: conn.execute(
        "SELECT admission_id, status, outcome, payload_json FROM session_admissions "
        "WHERE target_session_id=? ORDER BY seq", (SESSION,)).fetchall())
    assert [tuple(row) for row in rows] == [(done.admission_id, "queued", None, stored)]
