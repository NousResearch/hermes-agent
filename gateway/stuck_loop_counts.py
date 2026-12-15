"""Persisted per-session restart-failure counters (``.restart_failure_counts``, #7536).

Every load/mutate/save of the file runs under one lock: session completions clear their
counter from worker threads concurrently, and an unserialized pair rewrites a stale snapshot
that resurrects the other session's counter.
"""

import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# Nothing re-acquires it while held, so a plain Lock suffices.
_COUNTS_LOCK = threading.Lock()


def read_restart_failure_counts(path: Path) -> dict:
    """``{key: int}`` counters; a missing, unreadable or non-map file reads as empty, so a
    corrupt file can never raise out of shutdown or crash recovery."""
    from utils import read_json_or_empty
    data = read_json_or_empty(path)
    return {k: v for k, v in data.items() if isinstance(v, int)} if isinstance(data, dict) else {}


def _write_counts(path: Path, counts: dict) -> None:
    from utils import atomic_json_write
    try:
        if counts:
            atomic_json_write(path, counts, indent=None)
        else:
            path.unlink(missing_ok=True)
    except Exception:
        logger.debug("Could not write restart-failure counters to %s", path, exc_info=True)


def increment_restart_failure_counts(path: Path, active_session_keys: set, *, carry: set = frozenset()) -> None:
    """Graceful stop: increment the counters of *active_session_keys*, keep those in *carry* as
    they are (the next boot's crash recovery counts them), drop the rest (their loop is broken)."""
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        kept = {key: counts[key] for key in carry if key in counts}
        _write_counts(path, {**kept, **{key: counts.get(key, 0) + 1 for key in active_session_keys}})


def add_restart_failure_counts(path: Path, session_keys: set) -> None:
    """Unclean exit: increment *session_keys* and keep every other counter (nothing ran the
    graceful rewrite, so no other session is known to have broken its loop)."""
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        _write_counts(path, {**counts, **{key: counts.get(key, 0) + 1 for key in session_keys}})


def drop_restart_failure_counts(path: Path, session_keys: list) -> None:
    """Forget the counters of *session_keys* (just suspended); every other count survives."""
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        dropped = [key for key in session_keys if counts.pop(key, None) is not None]
        if dropped:
            _write_counts(path, counts)


def clear_restart_failure_count(path: Path, session_key: str) -> None:
    """Drop a completed session's counter; removes the file once no counter is left.

    Blocking (``atomic_json_write`` fsyncs): callers on the event loop run it via ``asyncio.to_thread``.
    """
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        if counts.pop(session_key, None) is not None:
            _write_counts(path, counts)
