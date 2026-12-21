"""The state.db writer mutex serves queued writers in arrival order.

``threading.Lock`` wakes an arbitrary waiter and lets a newly arriving thread acquire before the
woken one runs. Under a stream of short activity writes, a transcript write or deadline-bound
worker receipt could wait past its patience and fail with ``WriterMutexTimeout`` even though no
holder was slow. ``StoreHolder`` now takes its writer mutex from ``FairFifoLock``, whose tickets
bound that wait by the work already queued ahead of it.

These contracts pin the behavior end to end through ``StoreHolder``:
* writes through ``StoreHolder._execute_write`` are served in arrival order, and a newcomer
  cannot take the mutex ahead of queued writers;
* a timed-out waiter cancels its ticket and leaves the mutex free for the next waiter; under random
  timeouts, interrupts at any point and mixed queues there is one owner, no stranded ticket, and no
  grant after a waiter's deadline;
* a write made in a turn awaiting its first model reply (``FOREGROUND_TURN``) is served before
  background writes already queued, at most ``FOREGROUND_RUN`` in a row, and a turn that ended
  without output is background in every context that copied it.
"""

import contextvars
import random
import threading
import time
from contextlib import closing

from agent import stream_diag
from persistence.core.context import FOREGROUND_TURN, foreground_write
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import write as write_state
from persistence.sqlite._state.write import FairFifoLock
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


class _Interrupt(BaseException):
    """Stands in for KeyboardInterrupt landing inside ``acquire``."""


class _LockClock:
    """The lock module's ``time``: real monotonic plus a settable offset, raising ``_Interrupt``
    at random in threads that opted in (every ``acquire`` step that reads the clock)."""

    def __init__(self):
        self.offset, self.rate, self.local = 0.0, 0.0, threading.local()

    def monotonic(self):
        if getattr(self.local, "interruptible", False) and random.random() < self.rate:
            raise _Interrupt
        return time.monotonic() + self.offset


def test_timed_out_waiter_cancels_its_ticket_without_stranding_the_next(tmp_path, monkeypatch):
    clock = _LockClock()
    monkeypatch.setattr(write_state, "time", clock)
    # A waiter woken after its deadline passed is refused, like threading.Lock, not granted late.
    lock = FairFifoLock()
    assert lock.acquire()
    late = []
    waiter = _queue_waiter(lock, lambda: late.append(lock.acquire(timeout=30)), (), 1)
    clock.offset = 60.0  # its deadline passes while the holder still holds
    lock.release()
    waiter.join(5.0)
    assert late == [False], f"a waiter was granted after its deadline: {late}"
    clock.offset = 0.0
    assert not lock.locked() and not any(lock._waiters)

    # Property stress: random queues, timeouts and interrupts at any clock read inside acquire.
    clock.rate = 0.05
    inside, errors, counts = [0], [], {"granted": 0, "refused": 0, "interrupted": 0}

    def worker(seed):
        rng = random.Random(seed)
        clock.local.interruptible = True
        for _ in range(100):
            try:
                got = lock.acquire(timeout=rng.choice([0.001, 0.01, 0.05, 0.3]), foreground=rng.random() < 0.5)
            except _Interrupt:
                counts["interrupted"] += 1
                continue
            if not got:
                counts["refused"] += 1
                continue
            inside[0] += 1
            if inside[0] != 1:
                errors.append("two owners")
            time.sleep(rng.choice([0, 0.0005]))  # health: allow HX013 -- a holder's write, so waiters queue
            inside[0] -= 1
            counts["granted"] += 1
            lock.release()

    workers = [threading.Thread(target=worker, args=(seed,), daemon=True) for seed in range(12)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join(60.0)
    assert not any(thread.is_alive() for thread in workers), "a waiter never returned"
    assert errors == [], errors
    assert counts["interrupted"] and counts["granted"], counts
    assert not any(lock._waiters) and not lock.locked(), (
        f"stranded: queues {[len(queue) for queue in lock._waiters]}, locked {lock.locked()}, {counts}")
    clock.rate = 0.0
    assert lock.acquire(timeout=1.0), "the lock is wedged after the stress"
    lock.release()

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

        # Bounded overtake: a queued background write waits out at most FOREGROUND_RUN foreground ones.
        run = db._lock.FOREGROUND_RUN
        order.clear()
        assert db._lock.acquire()
        waiters = []
        try:
            waiters = [_queue_waiter(db._lock, write, ("bg",), 1)]
            waiters += [_queue_waiter(db._lock, write, (f"t{index}", _Turn()), index + 1, foreground=True)
                        for index in range(run + 2)]
        finally:
            db._lock.release()
            for thread in waiters:
                thread.join(5.0)
        expected = [f"t{index}" for index in range(run)] + ["bg", f"t{run}", f"t{run + 1}"]
        assert order == expected, f"foreground writes starved a queued background write: {order}"

    # A turn that ended without output (no first reply) is background in every context that copied
    # it, e.g. a thread the turn created and starts later (auto-title): claimed rows and the rest.
    with stream_diag.claimed_turn_trace("admission-1", "owned"):
        during = contextvars.copy_context()
        assert during.run(foreground_write), "a claimed turn awaiting its reply is not foreground"
    assert not during.run(foreground_write), "a claimed turn's spawned context stayed foreground after it ended"

    def unclaimed_turn():
        stream_diag.turn_trace_begin("inbound")
        spawned = contextvars.copy_context()
        stream_diag.turn_trace_end()
        return spawned.run(foreground_write)

    assert not contextvars.copy_context().run(unclaimed_turn), "an ended turn's spawned context stayed foreground"


def test_turn_reads_on_writer_connection_observe_state_before_queued_update(tmp_path, monkeypatch):
    with closing(StoreHolder(tmp_path / "state.db")) as db:
        monkeypatch.setattr(db, "_checkout_read_conn", lambda: None)
        db.set_meta("phase", "before")
        start = db._write_generation()
        seen = {}

        def read(name, fn, waiting):
            turn = _Turn()
            turn.awaiting_reply = waiting
            FOREGROUND_TURN.set(turn)
            seen[name] = fn()

        def fallback():
            row = db._read_one("SELECT value FROM state_meta WHERE key='phase'")
            assert row is not None
            return row[0]

        workers = []
        with db._lock:
            workers.append(_queue_waiter(db._lock, db.set_meta, ("phase", "after"), 1))
            for index, (name, fn) in enumerate((
                ("meta", lambda: db.get_meta("phase")),
                ("generation", db._write_generation),
                ("fallback", fallback),
            ), 1):
                workers.append(_queue_waiter(db._lock, read, (name, fn, True), index, foreground=True))
            workers.append(_queue_waiter(db._lock, read, ("done", lambda: db.get_meta("phase"), False), 2))
        for worker in workers:
            worker.join(5.0)
            assert not worker.is_alive()
        assert seen == {"meta": "before", "generation": start, "fallback": "before", "done": "after"}
