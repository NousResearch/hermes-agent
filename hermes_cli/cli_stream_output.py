"""Who may paint the classic CLI's reply stream: the one gate every agent-worker display callback runs through.

``StreamOutput`` (one per CLI instance) serialises worker paints; ``seal_worker`` seals the worker of
an interrupted turn the CLI settled without it; ``worker_output`` decorates each worker callback;
``defer_paint`` keeps ``_cprint``'s lines behind a footer such a worker still owes. The rendering
itself, including the box close a seal owes, stays in ``cli_stream_mixin``.
"""

from __future__ import annotations

import functools
import threading
import weakref
from collections import deque
from contextlib import contextmanager

# The ``StreamOutput``s whose sealed worker still owes its box's footer. The terminal is one, so a line
# from any thread (``_cprint``) waits behind that footer. Changed only under the output's ``mutex``.
_ORDERING: set[StreamOutput] = set()
_ORDERING_LOCK = threading.Lock()


class StreamOutput:
    """The one owner of who may paint the reply stream, and change its shared state, right now.

    Every display callback an agent worker calls runs under ``lock``, and not at all on a thread in
    ``sealed``: the worker of an interrupted turn the CLI settled without it. Admission is decided once,
    at the outermost entry: a callback admitted before the seal finishes, including the calls it nests
    (``_stream_delta(None)`` and ``_on_tool_gen_start`` flush inside it), so it never leaves the box
    half-closed. Sealing never waits for that worker, which may be stuck: while it holds the lock, the
    settlement's flush is ``owed`` and runs at its outermost release, so the rest of that paint lands in
    the box above the one footer, and no later turn's reset can come between. Until then (``ordering``)
    a terminal line from any other thread waits in ``behind`` and prints right after that footer, in
    order. ``mutex`` makes seal-try-owe, queue-or-paint and check-owed-release atomic: no release slips
    between a failed try and the owed flag, and no line between the last queued one and the release.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.mutex = threading.Lock()
        self.sealed = weakref.WeakSet()
        self.owed = None  # the settlement flush the lock holder runs before it lets go
        self.ordering = False  # a footer is owed: other threads' lines wait in ``behind``
        self.behind = deque()
        self.holder = None  # the thread holding ``lock``; written only while holding it
        self.depth = 0  # the holder's nesting; written only while holding ``lock``

    @contextmanager
    def admitted(self):
        """Hold the lock; yield whether this callback may paint. Only the outermost entry checks the
        seal: a nested call runs inside an admitted callback, or inside the owed settlement flush."""
        self.lock.acquire()
        self.holder = threading.current_thread()
        self.depth += 1
        try:
            yield self.depth > 1 or threading.current_thread() not in self.sealed
        finally:
            self.depth -= 1
            if self.depth:
                self.lock.release()
            else:
                self._release()

    def seal(self, thread: threading.Thread, flush) -> None:
        """Nothing *thread* paints from now on reaches the screen; *flush* closes its box now, or when
        the paint *thread* is in the middle of ends."""
        with self.mutex:
            self.sealed.add(thread)
            self.owed = flush
            if not self.lock.acquire(blocking=False):
                self.ordering = True
                with _ORDERING_LOCK:
                    _ORDERING.add(self)
                return
            self.holder = threading.current_thread()
        self._release()

    def defer(self, paint) -> bool:
        """Queue *paint* behind the owed footer, unless none is owed or this thread holds the lock."""
        with self.mutex:
            if not self.ordering or threading.current_thread() is self.holder:
                return False
            self.behind.append(paint)
            return True

    def _release(self) -> None:
        """The outermost release: run any owed flush, then the lines queued behind it, still holding
        the lock, then let go. A task that raises does not strand the rest: they run, then it raises."""
        while (task := self._next_task()) is not None:
            self.depth += 1
            try:
                task()
            except BaseException:
                self.depth -= 1  # before letting go: ``depth`` is written only under the lock
                self._release()
                raise
            self.depth -= 1

    def _next_task(self):
        """The holder's next task under the lock, or None once it let go of the lock."""
        with self.mutex:
            if self.owed is not None:
                task, self.owed = self.owed, None
                return task
            if self.behind:
                return self.behind.popleft()
            if self.ordering:
                self.ordering = False
                with _ORDERING_LOCK:
                    _ORDERING.discard(self)
            self.holder = None
            self.lock.release()
            return None


def defer_paint(paint) -> bool:
    """``_cprint``'s check: True when *paint* waits behind a footer a sealed worker still owes (it runs
    right after that footer, in order), False when it may paint now."""
    with _ORDERING_LOCK:
        outputs = tuple(_ORDERING)
    return any(output.defer(paint) for output in outputs)


def stream_output(cli) -> StreamOutput:
    """*cli*'s ``StreamOutput``, created on first use (test doubles skip ``__init__``)."""
    output = cli.__dict__.get("_stream_output")
    return output if output is not None else cli.__dict__.setdefault("_stream_output", StreamOutput())


def seal_worker(cli, thread: threading.Thread) -> None:
    """*cli* settles the interrupted turn *thread* runs without it: close that turn's box (now, or when
    the paint the worker is in the middle of ends) and paint nothing it delivers later, in this turn's
    box or a later one's. Lines printed meanwhile wait for that box's footer; its queued credit notices
    wait for the next clean boundary."""
    stream_output(cli).seal(thread, cli._close_stream_box)


def worker_output(paint):
    """A display callback an agent worker calls: runs under the CLI's ``StreamOutput`` lock, and not
    at all on a worker thread the CLI already sealed (``seal_worker``)."""
    @functools.wraps(paint)
    def gated(cli, *args, **kwargs) -> None:
        with stream_output(cli).admitted() as admitted:
            if admitted:
                paint(cli, *args, **kwargs)
    return gated
