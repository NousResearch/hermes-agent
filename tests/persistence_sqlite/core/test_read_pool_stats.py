"""The read pool's counters record what a pool-size decision needs: reads, peak readers out, waits, writer reads."""

import logging
import sqlite3
import threading

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import readpool
from persistence.sqlite._state.readpool import _READ_POOL_MAX, read_pool_stats
from persistence.sqlite.conversation._store.sessions import create_session, get_session


def _stats(holder):
    return read_pool_stats()[readpool._read_budget_key(holder.db_path)]


class _HeldReaders:
    """``count`` pooled readers checked out by their own threads (a thread reuses its own reader, so one thread
    cannot hold two) until ``release()``."""

    def __init__(self, holder, count):
        self._release = threading.Event()
        self._holding = threading.Barrier(count + 1)
        self._threads = [threading.Thread(target=self._hold, args=(holder,)) for _ in range(count)]
        for thread in self._threads:
            thread.start()
        self._holding.wait(timeout=5)

    def _hold(self, holder):
        with holder._read_ctx(pooled_only=True) as conn:
            assert conn is not None
            self._holding.wait(timeout=5)
            self._release.wait(timeout=10)

    def release(self):
        self._release.set()
        for thread in self._threads:
            thread.join(timeout=5)


@pytest.mark.requires_wal
def test_a_wait_served_by_a_returned_reader_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(readpool, "_READ_POOL_WAIT_S", 5.0)
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        before = _stats(holder)
        held = _HeldReaders(holder, _READ_POOL_MAX)
        try:
            assert _stats(holder)["in_use"] == _READ_POOL_MAX
            waiting = threading.Event()
            wait_for_slot = readpool.wait_for_slot_since

            def noted_wait(*args, **kwargs):
                waiting.set()
                return wait_for_slot(*args, **kwargs)

            monkeypatch.setattr(readpool, "wait_for_slot_since", noted_wait)
            done = threading.Event()
            reader = threading.Thread(target=lambda: (get_session(holder, "s1"), done.set()))
            reader.start()
            assert waiting.wait(5), "the overflow read must wait for a pooled reader"
        finally:
            held.release()
        assert done.wait(5)
        reader.join()
        after = _stats(holder)
        assert after["peak_in_use"] == _READ_POOL_MAX
        assert after["waits"] == before["waits"] + 1
        assert after["waits_unserved"] == before["waits_unserved"]
        assert after["writer_reads"] == before["writer_reads"]
        assert after["reads"] == before["reads"] + _READ_POOL_MAX + 1
        assert after["in_use"] == 0
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_a_wait_that_runs_out_and_takes_the_writer_is_counted(tmp_path, monkeypatch):
    """Readers held past the bounded wait: the read waits, then runs on the writer connection; both are counted."""
    monkeypatch.setattr(readpool, "_READ_POOL_WAIT_S", 0.05)
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        before = _stats(holder)
        held = _HeldReaders(holder, _READ_POOL_MAX)
        try:
            assert get_session(holder, "s1")["id"] == "s1"
        finally:
            held.release()
        after = _stats(holder)
        assert after["waits"] == before["waits"] + 1
        assert after["waits_unserved"] == before["waits_unserved"] + 1
        assert after["writer_reads"] == before["writer_reads"] + 1
        assert after["wait_s_max"] >= 0.05
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_a_nested_read_is_not_a_second_read(tmp_path):
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        before = _stats(holder)["reads"]
        with holder._read_ctx():
            with holder._read_ctx():
                assert _stats(holder)["in_use"] == 1
        assert _stats(holder)["reads"] == before + 1
        assert _stats(holder)["in_use"] == 0
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_a_read_on_the_writer_is_counted(tmp_path, monkeypatch):
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        before = _stats(holder)["writer_reads"]
        monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)
        assert get_session(holder, "s1")["id"] == "s1"
        assert _stats(holder)["writer_reads"] == before + 1
    finally:
        holder.close()


def test_the_stats_line_waits_one_window_after_the_first_read(tmp_path, monkeypatch, caplog):
    """A file's first reads log nothing; the cumulative line comes once a window has passed while reads happen."""
    clock = [5000.0]
    monkeypatch.setattr(readpool.time, "monotonic", lambda: clock[0], raising=False)
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        with caplog.at_level(logging.INFO, logger="hermes_state"):
            get_session(holder, "s1")
            assert not [r for r in caplog.records if "read pool stats" in r.getMessage()]
            clock[0] += readpool._POOL_EXHAUSTION_WARN_INTERVAL_S + 1
            get_session(holder, "s1")
        lines = [r.getMessage() for r in caplog.records if "read pool stats" in r.getMessage()]
        assert len(lines) == 1 and "reads=" in lines[0], lines
    finally:
        holder.close()


def test_a_read_refused_by_a_closed_handle_is_not_counted(tmp_path):
    """``reopen=False`` on a closed handle refuses the read; it never ran on the writer, so it is not counted."""
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    budget_key = readpool._read_budget_key(holder.db_path)
    other = StoreHolder(tmp_path / "state.db")  # keeps the file's budget alive after the first handle closes
    try:
        holder.close()
        before = read_pool_stats()[budget_key]["writer_reads"]
        with pytest.raises(sqlite3.ProgrammingError):
            with holder._read_ctx(reopen=False):
                pass
        assert read_pool_stats()[budget_key]["writer_reads"] == before
    finally:
        other.close()


@pytest.mark.requires_wal
def test_the_peak_never_exceeds_the_pool_when_readers_change_hands(tmp_path):
    """A returned reader is counted back before another thread can borrow it, so the peak is a real count."""
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        go = threading.Barrier(_READ_POOL_MAX * 2)

        def reads():
            go.wait(timeout=5)
            for _ in range(200):
                get_session(holder, "s1")

        threads = [threading.Thread(target=reads) for _ in range(_READ_POOL_MAX * 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        stats = _stats(holder)
        assert stats["peak_in_use"] <= _READ_POOL_MAX, stats
        assert stats["in_use"] == 0
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_a_lease_still_open_is_counted_whatever_order_its_contexts_exit(tmp_path):
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        outer, inner = holder._read_ctx(), holder._read_ctx()
        outer.__enter__()
        inner.__enter__()
        outer.__exit__(None, None, None)
        assert _stats(holder)["in_use"] == 1, "the thread still holds its reader"
        inner.__exit__(None, None, None)
        assert _stats(holder)["in_use"] == 0
    finally:
        holder.close()


@pytest.mark.requires_wal
def test_a_window_of_writer_reads_still_logs_its_stats_line(tmp_path, monkeypatch, caplog):
    clock = [5000.0]
    monkeypatch.setattr(readpool.time, "monotonic", lambda: clock[0], raising=False)
    holder = StoreHolder(tmp_path / "state.db")
    create_session(holder, "s1", "cli", model="m")
    try:
        monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)
        clock[0] += readpool._POOL_EXHAUSTION_WARN_INTERVAL_S + 1
        with caplog.at_level(logging.INFO, logger="hermes_state"):
            get_session(holder, "s1")
        lines = [r.getMessage() for r in caplog.records if "read pool stats" in r.getMessage()]
        assert len(lines) == 1 and "writer_reads=1" in lines[0], lines
    finally:
        holder.close()
