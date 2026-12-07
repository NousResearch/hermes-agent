"""Long searches must leave the WAL read pool usable by ordinary gateway traffic (#161937)."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.readpool import _READ_POOL_MAX
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session


@pytest.mark.requires_wal
@pytest.mark.parametrize("holder_count", [1, 2])
@pytest.mark.parametrize(
    "query, roles, stale",
    [
        ("needle", None, False),
        ("大别山", None, False),
        ("大别", None, False),
        ("needle", ["tool"], False),
        ("needle", None, True),
    ],
)
def test_search_burst_leaves_reads_and_writes_available(
    tmp_path, holder_count, query, roles, stale
):
    holders = [StoreHolder(tmp_path / "state.db") for _ in range(holder_count)]
    first = holders[0]
    create_session(first, "s1", "cli", model="m")
    append_message(first, "s1", role="user", content="needle 大别山")
    append_message(first, "s1", role="tool", content="needle 大别山")
    other = StoreHolder(tmp_path / "other.db")
    create_session(other, "other", "cli", model="m")
    append_message(other, "other", role="user", content="needle")
    release = threading.Event()
    entered = threading.Condition()
    pending = 0

    def hold_search(sql):
        nonlocal pending
        lowered = sql.lower()
        if "select" not in lowered or not (" match " in lowered or " like " in lowered):
            return
        with entered:
            pending += 1
            entered.notify_all()
        release.wait()

    search_count = first._read_pool.maxsize + 1
    start = threading.Barrier(search_count + 1)

    def search(index):
        start.wait(timeout=5)
        return search_messages(holders[index % holder_count], query, role_filter=roles)

    try:
        # Install the callback on every pooled connection and on the writer so
        # the pre-fix overflow search blocks exactly where a long query would.
        # One thread per reader: a thread reuses the reader it already holds.
        together = threading.Barrier(first._read_pool.maxsize)
        traced = []

        def trace_one(index):
            with holders[index % holder_count]._read_ctx(pooled_only=True) as conn:
                assert conn is not None
                conn.set_trace_callback(hold_search)
                traced.append(id(conn))
                together.wait(timeout=5)

        tracers = [threading.Thread(target=trace_one, args=(index,)) for index in range(first._read_pool.maxsize)]
        for tracer in tracers:
            tracer.start()
        for tracer in tracers:
            tracer.join(timeout=10)
        assert len(set(traced)) == first._read_pool.maxsize
        for holder in holders:
            holder._conn.set_trace_callback(hold_search)
            holder._fts_stale = stale

        with ThreadPoolExecutor(max_workers=search_count + 2) as workers:
            futures = [workers.submit(search, index) for index in range(search_count)]
            try:
                start.wait(timeout=5)
                with entered:
                    assert entered.wait_for(lambda: pending >= 1, timeout=5)
                    # Before admission control all nine statements can start,
                    # including one on the writer. A capped burst stays queued.
                    entered.wait_for(lambda: pending >= search_count, timeout=2)
                    assert pending == max(1, _READ_POOL_MAX // 2)
                reader = workers.submit(get_session, first, "s1")
                writer = workers.submit(
                    append_message,
                    first,
                    "s1",
                    role="assistant",
                    content="write during search",
                )
                assert reader.result(timeout=5)["id"] == "s1"
                assert writer.result(timeout=5) is not None
                independent = workers.submit(search_messages, other, "needle")
                assert independent.result(timeout=5)[0]["session_id"] == "other"
            finally:
                release.set()
            assert all(future.result(timeout=5) for future in futures)
        assert get_messages(first, "s1")[-1]["content"] == "write during search"
    finally:
        release.set()
        for holder in [*holders, other]:
            holder.close()


def test_invalid_search_releases_admission(tmp_path):
    holder = StoreHolder(tmp_path / "state.db")
    errors = []

    def invalid_search():
        try:
            search_messages(holder, "needle", fields=["unknown"])
        except ValueError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=invalid_search, daemon=True) for _ in range(9)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads), (
            "a failed search retained its permit"
        )
        assert len(errors) == len(threads)
        assert all("unknown search result field" in error for error in errors)
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_read_only_search_does_not_wait_for_admission(tmp_path):
    """A read-only handle searches on its own connection, so a full admission budget does not hold it."""
    writer = StoreHolder(tmp_path / "state.db")
    create_session(writer, "s1", "cli", model="m")
    append_message(writer, "s1", role="user", content="needle")
    reader = StoreHolder(tmp_path / "state.db", read_only=True)
    permits = writer._read_budget.search_permits
    taken = 0
    workers = ThreadPoolExecutor(max_workers=1)
    try:
        while permits.acquire(blocking=False):
            taken += 1
        search = workers.submit(search_messages, reader, "needle")
        try:
            hits = search.result(timeout=5)
        finally:
            for _ in range(taken):  # before shutdown: a search still waiting on admission must be able to finish
                permits.release()
            taken = 0
        assert hits and hits[0]["session_id"] == "s1"
    finally:
        for _ in range(taken):
            permits.release()
        workers.shutdown(wait=True)
        reader.close()
        writer.close()


@pytest.mark.requires_wal
def test_slow_search_line_times_the_search_not_the_admission_wait(tmp_path, monkeypatch, caplog):
    """A fast search that waited long for admission is not logged as slow; a slow one is, with its wait beside it.
    The search module's clock is driven by the test, so the result does not depend on how fast the runner is."""
    import logging
    from types import SimpleNamespace

    from persistence.sqlite.conversation._store import search as search_module

    monkeypatch.setenv("HERMES_SEARCH_SLOW_MS", "200")
    clock = [1000.0]
    monkeypatch.setattr(search_module, "time", SimpleNamespace(time=lambda: clock[0]))
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    append_message(holder, "s1", role="user", content="needle")

    class _PermitTakingTwoSeconds:
        def __enter__(self):
            clock[0] += 2.0
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(holder._read_budget, "search_permits", _PermitTakingTwoSeconds())
    try:
        with caplog.at_level(logging.INFO):
            assert search_messages(holder, "needle")[0]["session_id"] == "s1"
        assert not any("slow session search" in r.getMessage() for r in caplog.records)

        impl = search_module._search_messages_impl

        def slow_impl(*args, **kwargs):
            clock[0] += 0.5
            return impl(*args, **kwargs)

        monkeypatch.setattr(search_module, "_search_messages_impl", slow_impl)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            search_messages(holder, "needle")
        lines = [r.getMessage() for r in caplog.records if "slow session search" in r.getMessage()]
        assert len(lines) == 1 and "elapsed=500ms" in lines[0] and "admission_wait=2000ms" in lines[0], lines
    finally:
        holder.close()
