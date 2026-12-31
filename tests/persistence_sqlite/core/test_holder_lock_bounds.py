"""An in-process writer mutex held by slow (or trying) I/O must not pin unrelated threads.

A checkpoint is best-effort maintenance and a degraded read is a request thread's work: waiting
unbounded on ``StoreHolder._lock`` behind a writer stuck on a full disk kept both alive forever.
The checkpoint is skipped instead, and the read refuses with the transient ``StoreContention``
so the caller's retry policy can act on it.
"""

from __future__ import annotations

import threading
import time

import pytest

from persistence.core.errors import StoreContention
from persistence.sqlite import _holder as holder_module
from persistence.sqlite._holder import StoreHolder


@pytest.fixture()
def holder(tmp_path):
    store = StoreHolder(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


def test_checkpoint_is_skipped_instead_of_waiting_on_a_held_writer_mutex(holder, monkeypatch):
    monkeypatch.setattr(holder_module, "_CHECKPOINT_LOCK_TIMEOUT_S", 0.05)
    failures, done = [], threading.Event()

    def checkpoint():
        try:
            holder._try_wal_checkpoint()
        except BaseException as exc:  # never raises by contract
            failures.append(exc)
        finally:
            done.set()

    holder._lock.acquire()
    try:
        started = time.monotonic()
        worker = threading.Thread(target=checkpoint, name="checkpoint-probe", daemon=True)
        worker.start()
        assert done.wait(5), "the checkpoint blocked on the writer mutex"
        elapsed = time.monotonic() - started
    finally:
        holder._lock.release()

    assert failures == []
    assert elapsed < 2.0, f"the checkpoint waited {elapsed:.1f}s on a held writer mutex"


def test_read_degraded_to_the_writer_connection_refuses_contention(holder, monkeypatch):
    monkeypatch.setattr(holder_module, "_READ_WRITER_LOCK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)

    holder._lock.acquire()
    try:
        with pytest.raises(StoreContention):
            with holder._read_ctx() as conn:
                pytest.fail("a read entered the writer connection while its mutex was held")
    finally:
        holder._lock.release()

    # The mutex is free again, so the ordinary read path still works (the refusal is not sticky).
    with holder._read_ctx() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
