"""A claim's network-wait evidence is written from inside the live wait, so a busy writer on the same holder
refuses it within the short activity patience instead of holding the turn for the full write budget."""

from __future__ import annotations

import threading
import time

import pytest

from persistence import StoreContention
from persistence.conversation.sessions import NewSession


@pytest.fixture
def claimed(store):
    store.sessions.create(NewSession(session_id="sess-wait", source="test"))
    epoch = store.runtime.begin_epoch(instance_id="instance-wait")
    store.admissions.admit(epoch=epoch, principal_id="p", session_id="sess-wait", request_id="r1", payload={"text": "r1"})
    row = store.admissions.claim(epoch=epoch, session_id="sess-wait")
    return store, {"epoch": epoch, "admission_id": row.admission_id, "generation": row.generation}


def _busy_writer(store):
    """Hold the holder's writer through the real write path until released."""
    held, release = threading.Event(), threading.Event()

    def slow(conn):
        held.set()
        release.wait(10)
    worker = threading.Thread(target=lambda: store.holder()._execute_write(slow), name="busy-writer", daemon=True)
    worker.start()
    assert held.wait(5), "the busy writer never took the writer mutex"
    return worker, release


@pytest.mark.parametrize("verb", ["record_wait", "clear_wait"])
def test_a_busy_writer_refuses_the_wait_evidence_within_activity_patience(claimed, verb):
    store, fence = claimed
    store.admissions.record_wait(**fence, first_observed_at=100.0, deadline_at=3700.0)
    write = {"record_wait": lambda: store.admissions.record_wait(**fence, first_observed_at=200.0, deadline_at=3700.0),
             "clear_wait": lambda: store.admissions.clear_wait(**fence)}[verb]
    worker, release = _busy_writer(store)
    try:
        started = time.monotonic()
        with pytest.raises(StoreContention):
            write()
        elapsed = time.monotonic() - started
    finally:
        release.set()
        worker.join(5)
    assert elapsed < 5.0, f"{verb} waited {elapsed:.1f}s behind an unrelated writer"
    # The refused write changed nothing: the first record still stands until a later clear or settlement.
    assert store.admissions.wait(admission_id=fence["admission_id"]).first_observed_at == 100.0
    assert store.admissions.clear_wait(**fence) is True
