"""PC-9: every test of the pool-open pass runs under a per-test time limit, so a loop fails.

Two guarantees, deliberately distinct (P4-08, coordinator ruling):

- With SIGALRM (POSIX, main thread) an interval timer interrupts the test, also inside most
  blocking calls (the signal handler runs when the interrupted call returns EINTR).
- Without it (Windows) the in-process fallback is a COOPERATIVE per-test limit: a watchdog
  thread raises the same failure in the test's thread at its next bytecode
  (`PyThreadState_SetAsyncExc`). A loop in Python code, the kind of non-termination this suite
  guards against, is stopped that way; a blocked native call is not interrupted, the failure is
  delivered only once that call returns.

Neither is a hard wall-clock deadline for a hung process. Hard hangs (a native call that never
returns, a deadlock in C code) are bounded out of process: the gate runs pytest under
`timeout`. Copies of this file in the pool routine test directories must stay identical
(test_time_limit.py checks it).
"""

import ctypes
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

LIMIT = 60  # seconds; a module may lower it with TIME_LIMIT


class TimeLimitExceeded(BaseException):
    """Not an Exception: code under test that catches Exception cannot swallow the limit."""

    def __init__(self, *args: object) -> None:
        super().__init__(*(args or ("exceeded the time limit (non-termination is a failure)",)))


@contextmanager
def hard_limit(seconds: float, *, use_signal: bool | None = None) -> Iterator[None]:
    if use_signal is None:
        use_signal = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if use_signal:
        def expire(_signum, _frame):
            raise TimeLimitExceeded(f"exceeded the {seconds} s time limit (non-termination is a failure)")

        previous = signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        return
    target = threading.get_ident()
    done = threading.Event()
    fired = threading.Event()

    def watchdog() -> None:
        if not done.wait(seconds):
            fired.set()
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(target), ctypes.py_object(TimeLimitExceeded)
            )

    thread = threading.Thread(target=watchdog, name="time-limit", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        if fired.is_set():
            # Drop an exception still pending for this thread so that it cannot surface in
            # pytest's own code; the overrun is reported here instead.
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(target), None)
            raise TimeLimitExceeded(f"exceeded the {seconds} s time limit (non-termination is a failure)")


@pytest.fixture(autouse=True)
def time_limit(request):
    with hard_limit(getattr(request.module, "TIME_LIMIT", LIMIT)):
        yield
