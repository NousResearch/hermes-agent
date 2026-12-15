"""Persisted per-session restart-failure counters (``.restart_failure_counts``, #7536).

Every load/mutate/save of the file runs under one lock: session completions clear their
counter from worker threads concurrently, and an unserialized pair rewrites a stale snapshot
that resurrects the other session's counter.
"""

import logging
import asyncio
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, Iterable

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


def increment_restart_failure_counts(path: Path, active_session_keys: Iterable[str], *, carry: Iterable[str] = ()) -> None:
    """Graceful stop: increment the counters of *active_session_keys*, keep those in *carry* as
    they are (the next boot's crash recovery counts them), drop the rest (their loop is broken)."""
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        kept = {key: counts[key] for key in carry if key in counts}
        _write_counts(path, {**kept, **{key: counts.get(key, 0) + 1 for key in active_session_keys}})


def add_restart_failure_counts(path: Path, session_keys: Iterable[str]) -> None:
    """Unclean exit: increment *session_keys* and keep every other counter (nothing ran the
    graceful rewrite, so no other session is known to have broken its loop)."""
    with _COUNTS_LOCK:
        counts = read_restart_failure_counts(path)
        _write_counts(path, {**counts, **{key: counts.get(key, 0) + 1 for key in session_keys}})


def drop_restart_failure_counts(path: Path, session_keys: Iterable[str]) -> None:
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


async def count_crash_left_turns(runner: Any, max_age_seconds: int) -> None:
    """Unclean start: count each turn the dead process left in flight that recovery is about to
    re-arm (same age bound: a marker recovery discards is not a replay). The dead process never
    reached shutdown's count, so a resume that hangs until the next SIGKILL was otherwise replayed
    at every boot (#96181)."""
    struck = await runner.async_session_store.live_turn_marker_keys(max_age_seconds=max_age_seconds)
    if struck:
        await asyncio.to_thread(add_restart_failure_counts, runner._stuck_loop_counts_path(), struck)


def suspend_stuck_loop_sessions(path: Path, store: Any, threshold: int) -> int:
    """Suspend sessions active across *threshold* consecutive restarts (startup, after crash-turn
    recovery). Only their counters are cleared: the rest must survive the boot or no count ever
    reaches the threshold (#96181)."""
    counts = read_restart_failure_counts(path)
    stuck_keys = [k for k, v in counts.items() if v >= threshold]
    suspended = 0
    for session_key in stuck_keys:
        with suppress(Exception):
            entry = store._entries.get(session_key)
            if entry and not entry.suspended:
                entry.suspended = True
                suspended += 1
                logger.warning(
                    "Auto-suspended stuck session %s (active across %d consecutive restarts — likely a stuck loop)",
                    session_key, counts[session_key],
                )
    if suspended:
        with suppress(Exception):
            store._save()
    if stuck_keys:
        drop_restart_failure_counts(path, stuck_keys)
    return suspended
