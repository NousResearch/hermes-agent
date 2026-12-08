"""A thread that already holds a pooled reader searches without a search permit; every other search on a writable
WAL handle waits for one, however long the searches holding them run."""

import threading

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session


def _store(tmp_path, **kw):
    holder = StoreHolder(tmp_path / "state.db", **kw)
    create_session(holder, "s1", "cli", model="m")
    append_message(holder, "s1", role="user", content="needle in the haystack")
    return holder


def _take_every_search_permit(holder):
    permits = holder._read_budget.search_permits
    taken = 0
    while permits.acquire(blocking=False):
        taken += 1
    return permits, taken


@pytest.mark.requires_wal
def test_a_search_on_a_thread_holding_a_reader_is_not_admitted_again(tmp_path):
    holder = _store(tmp_path)
    permits, taken = _take_every_search_permit(holder)
    try:
        result = []
        done = threading.Event()

        def nested_search():
            with holder._read_ctx():
                result.append(search_messages(holder, "needle"))
            done.set()

        threading.Thread(target=nested_search, daemon=True).start()
        assert done.wait(5), "a search reusing the thread's reader must not wait for a search permit"
        assert result[0][0]["session_id"] == "s1"
    finally:
        for _ in range(taken):
            permits.release()
        holder.close()


@pytest.mark.requires_wal
def test_a_search_waits_for_a_permit_with_no_deadline(tmp_path, monkeypatch):
    """Long searches outlast any read patience (#161937 reports 5 to 30 s), so the wait for a permit has no deadline:
    a search that went ahead without one could take the last reader and put the next read on the writer."""
    holder = _store(tmp_path, read_patience_s=0.2)
    permits, taken = _take_every_search_permit(holder)
    waiting = threading.Event()
    acquires = []

    class _RecordingPermits:
        def __enter__(self):
            acquires.append("blocking, no timeout")
            waiting.set()
            permits.acquire()
            return self

        def __exit__(self, *exc):
            permits.release()
            return False

    monkeypatch.setattr(holder._read_budget, "search_permits", _RecordingPermits())
    try:
        done = threading.Event()
        result = []
        threading.Thread(target=lambda: (result.append(search_messages(holder, "needle")), done.set()),
                         daemon=True).start()
        assert waiting.wait(5), "the search never asked for a permit"
        assert acquires == ["blocking, no timeout"]
        assert not done.is_set(), "every permit is taken, so the search cannot have run"
        permits.release()
        taken -= 1
        assert done.wait(5)
        assert result[0][0]["session_id"] == "s1"
    finally:
        for _ in range(taken):
            permits.release()
        holder.close()
