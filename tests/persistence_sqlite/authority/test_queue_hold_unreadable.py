"""A stored queue hold that cannot be parsed holds nothing, and says so: the claim and the owner's read treat it as no
hold (an unreadable hold no view can show would otherwise refuse every claim forever) and log a WARNING naming the
session, and the next Stop overwrites it."""

from __future__ import annotations

import logging

import pytest

from persistence.conversation.sessions import NewSession
from persistence.sqlite.authority._queue_hold import QUEUE_HOLD_PREFIX
from tests.fixtures.storage_holder import raw_holder

SESSION = "sess-corrupt-hold"


@pytest.mark.parametrize("stored", ["{not json", '{"r1": true}', '["r1", 7]'])
def test_an_unreadable_stored_hold_warns_and_holds_nothing(backend, scope_a, caplog, stored):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SESSION, source="contract"))
    epoch = store.runtime.begin_epoch(instance_id="corrupt")
    store.admissions.admit(epoch=epoch, principal_id="p", session_id=SESSION, request_id="r1", payload={"text": "r1"})
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "INSERT INTO state_meta(key,value) VALUES(?,?)", (QUEUE_HOLD_PREFIX + SESSION, stored)))
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        assert store.admissions.queue_hold(session_id=SESSION) == frozenset()
    assert any(SESSION in record.getMessage() and "unreadable" in record.getMessage() for record in caplog.records)
    assert store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1"]) == frozenset({"r1"})
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset({"r1"})
