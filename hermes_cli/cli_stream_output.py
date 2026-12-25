"""Who may paint the classic CLI's reply stream: the one gate every agent-worker display callback runs through.

``StreamOutput`` (one per CLI instance) serialises worker paints; ``seal_worker`` seals the worker of
an interrupted turn the CLI settled without it; ``worker_output`` decorates each worker callback. The
rendering itself, including the box close a seal owes, stays in ``cli_stream_mixin``.
"""

from __future__ import annotations

import functools
import threading
import weakref
from contextlib import contextmanager


class StreamOutput:
    """The one owner of who may paint the reply stream, and change its shared state, right now.

    Every display callback an agent worker calls runs under ``lock``, and not at all on a thread in
    ``sealed``: the worker of an interrupted turn the CLI settled without it. Admission is decided once,
    at the outermost entry: a callback admitted before the seal finishes, including the calls it nests
    (``_stream_delta(None)`` and ``_on_tool_gen_start`` flush inside it), so it never leaves the box
    half-closed. Sealing never waits for that worker, which may be stuck: while it holds the lock, the
    settlement's flush is ``owed`` and runs at its outermost release, so the rest of that paint lands in
    the box above the one footer, and no later turn's reset can come between. ``mutex`` makes
    seal-try-owe and check-owed-release atomic, so no release slips between a failed try and the owed flag.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.mutex = threading.Lock()
        self.sealed = weakref.WeakSet()
        self.owed = None  # the settlement flush the lock holder runs before it lets go
        self.depth = 0  # the holder's nesting; written only while holding ``lock``

    @contextmanager
    def admitted(self):
        """Hold the lock; yield whether this callback may paint. Only the outermost entry checks the
        seal: a nested call runs inside an admitted callback, or inside the owed settlement flush."""
        self.lock.acquire()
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
                return
        self._release()

    def _release(self) -> None:
        """The outermost release: run any owed flush first, still holding the lock."""
        try:
            while True:
                with self.mutex:
                    owed, self.owed = self.owed, None
                    if owed is None:
                        self.lock.release()
                        return
                self.depth += 1
                try:
                    owed()
                finally:
                    self.depth -= 1
        except BaseException:
            self.lock.release()
            raise


def stream_output(cli) -> StreamOutput:
    """*cli*'s ``StreamOutput``, created on first use (test doubles skip ``__init__``)."""
    output = cli.__dict__.get("_stream_output")
    return output if output is not None else cli.__dict__.setdefault("_stream_output", StreamOutput())


def seal_worker(cli, thread: threading.Thread) -> None:
    """*cli* settles the interrupted turn *thread* runs without it: close that turn's box (now, or when
    the paint the worker is in the middle of ends) and paint nothing it delivers later, in this turn's
    box or a later one's. Its queued credit notices wait for the next clean boundary."""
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
