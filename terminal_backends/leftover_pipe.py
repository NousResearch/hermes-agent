"""The output pipe of a finished command that left a process running (``server &``)."""

import logging
import threading
from contextlib import suppress

logger = logging.getLogger(__name__)

# A drained pipe costs one thread and one fd until the leftover process exits. At this many, a
# further leftover's pipe is closed at completion, so a long-lived gateway runs out of neither.
MAX_DRAINED_PIPES = 64
_slots = threading.BoundedSemaphore(MAX_DRAINED_PIPES)


def drain_leftover_pipe(stream) -> bool:
    """Read and discard ``stream`` (a text-mode stdout pipe) on a daemon thread until every writer is
    gone, then close it. Closing the last read end instead fails the leftover process's next write
    (EPIPE/SIGPIPE), and keeping it open unread blocks that process once the pipe fills (#175821).
    True when the thread took the stream; False when the caller must close it."""
    if not _slots.acquire(blocking=False):
        logger.warning("%d finished commands already have a process writing to their output; closing "
                       "this one's pipe, its next write will fail", MAX_DRAINED_PIPES)
        return False

    def discard() -> None:
        try:
            # The raw file, not its buffer: a kill's close() must not wait on a blocked read's lock.
            with suppress(OSError, ValueError):
                while stream.buffer.raw.read(65536):
                    pass
            with suppress(OSError, ValueError):
                stream.close()
        finally:
            _slots.release()

    try:
        threading.Thread(target=discard, daemon=True, name="proc-leftover-pipe").start()
    except RuntimeError:  # the interpreter cannot start another thread
        _slots.release()
        return False
    return True
