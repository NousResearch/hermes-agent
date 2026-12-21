"""The state.db writer mutex serves queued writers in arrival order.

``threading.Lock`` wakes an arbitrary waiter and lets a newly arriving thread acquire before the
woken one runs. Under a stream of short activity writes, a transcript write or deadline-bound
worker receipt could wait past its patience and fail with ``WriterMutexTimeout`` even though no
holder was slow. ``StoreHolder`` now takes its writer mutex from ``FairFifoLock``, whose tickets
bound that wait by the work already queued ahead of it.

These contracts pin the behavior end to end through ``StoreHolder``:
* writes through ``StoreHolder._execute_write`` are served in arrival order, and a newcomer
  cannot take the mutex ahead of queued writers;
* a timed-out waiter cancels its ticket and leaves the mutex free for the next waiter;
* a write made in a turn awaiting its first model reply (``FOREGROUND_TURN``) is served before
  background writes already queued, so a person's turn never waits for other sessions' backlog.
"""

import threading
from contextlib import closing

from persistence.core.context import FOREGROUND_TURN
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from tests.waiting import wait_until


def _queue_waiter(lock, target, args, queued, *, foreground=False):
    waiter = threading.Thread(target=target, args=args, daemon=True)
    waiter.start()
    wait_until(
        lambda: len(lock._waiters[0 if foreground else 1]) == queued,
        timeout=5.0,
        what=f"waiter queued at position {queued}",
    )
    return waiter


def test_holder_writes_are_served_in_arrival_order_without_newcomer_barging(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        create_session(db, "owned", "test")
        order = []
        probed = threading.Event()  # the first writer holds the mutex until the barging probe ran

        def write(index):
            def update(conn):
                order.append(index)
                if index == 0:
                    probed.wait(5.0)
                conn.execute(
                    "UPDATE sessions SET title = ? WHERE id = ?", (str(index), "owned")
                )

            db._execute_write(update)

        waiters = []
        assert db._lock.acquire()
        try:
            waiters = [
                _queue_waiter(db._lock, write, (index,), index + 1)
                for index in range(3)
            ]
            assert order == [], "a write ran while the holder held the writer mutex"
            db._lock.release()
            barged = db._lock.acquire(blocking=False)
            probed.set()
            try:
                assert not barged, (
                    "a new arrival took the writer mutex ahead of queued writers"
                )
            finally:
                if barged:
                    db._lock.release()
            for thread in waiters:
                thread.join(5.0)
                assert not thread.is_alive(), (
                    "queued writer did not finish after the holder released"
                )
        finally:
            if db._lock.locked():
                db._lock.release()
            for thread in waiters:
                thread.join(5.0)
        assert order == [0, 1, 2], (
            f"StoreHolder writes were served out of arrival order: {order}"
        )
        assert get_session(db, "owned")["title"] == "2"


def test_timed_out_waiter_cancels_its_ticket_without_stranding_the_next(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        lock = db._lock
        assert lock.acquire()
        outcomes = []

        def timed_acquire():
            acquired = lock.acquire(timeout=0.05)
            outcomes.append(acquired)
            if acquired:
                lock.release()

        timed = threading.Thread(target=timed_acquire, daemon=True)
        timed.start()
        timed.join(5.0)
        assert outcomes == [False], (
            f"a waiter behind the holder acquired within the holder's turn: {outcomes}"
        )

        def next_waiter():
            with lock:
                outcomes.append("next")

        queued = None
        try:
            queued = _queue_waiter(lock, next_waiter, (), 1)
            lock.release()
            queued.join(5.0)
            assert not queued.is_alive(), (
                "the lock skipped a live ticket after a cancelled one"
            )
            assert outcomes == [False, "next"], (
                f"next waiter did not acquire: {outcomes}"
            )
            assert not lock.locked(), "lock stayed held after the next waiter left"
        finally:
            if lock.locked():
                lock.release()
            if queued is not None and queued.is_alive():
                queued.join(5.0)


class _Turn:
    awaiting_reply = True


def test_foreground_turn_write_is_served_before_queued_background_writes(tmp_path):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        create_session(db, "owned", "test")
        order = []

        def write(name, turn=None):
            FOREGROUND_TURN.set(turn)  # each thread runs in its own context

            def update(conn):
                order.append(name)
                conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (name, "owned"))

            db._execute_write(update)

        assert db._lock.acquire()
        waiters = []
        try:
            waiters = [_queue_waiter(db._lock, write, (f"bg{index}",), index + 1) for index in range(2)]
            waiters.append(_queue_waiter(db._lock, write, ("turn", _Turn()), 1, foreground=True))
            # A finished turn (its first reply shown) is background again: it queues behind bg0, bg1.
            done = _Turn()
            done.awaiting_reply = False
            waiters.append(_queue_waiter(db._lock, write, ("after", done), 3))
        finally:
            db._lock.release()
            for thread in waiters:
                thread.join(5.0)
        assert order == ["turn", "bg0", "bg1", "after"], (
            f"a turn awaiting its first reply waited behind background writes: {order}"
        )
