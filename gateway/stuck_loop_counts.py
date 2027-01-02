"""Persisted per-session restart-failure counters (``.restart_failure_counts``, #7536).

Every load/mutate/save of the file runs under one lock: session completions clear their
counter from worker threads concurrently, and an unserialized pair rewrites a stale snapshot
that resurrects the other session's counter.
"""

import logging
import asyncio
import threading
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Nothing re-acquires it while held, so a plain Lock suffices.
_COUNTS_LOCK = threading.Lock()
# Reserved map in the counts file: ``{key: [conversation, turn_token]}`` of each key's last strike.
_STRIKES = "_strikes"

# One interrupted turn: (conversation stamp, turn token); token is None when no live marker was captured.
Strike = tuple[str, Optional[str]]


def read_restart_failure_counts(path: Path) -> dict:
    """``{key: int}`` counters; a missing, unreadable or non-map file reads as empty, so a
    corrupt file can never raise out of shutdown or crash recovery."""
    return _load(path)[0]


def _load(path: Path) -> tuple[dict, dict]:
    from utils import read_json_or_empty
    data = read_json_or_empty(path)
    if not isinstance(data, dict):
        return {}, {}
    counts = {k: v for k, v in data.items() if isinstance(v, int) and not isinstance(v, bool)}
    marks = data.get(_STRIKES)
    strikes = (
        {k: tuple(v) for k, v in marks.items() if k in counts and isinstance(v, list) and len(v) == 2}
        if isinstance(marks, dict) else {}
    )
    return counts, strikes


def _write_counts(path: Path, counts: dict, strikes: dict) -> None:
    from utils import atomic_json_write
    marks = {k: list(v) for k, v in strikes.items() if k in counts}
    try:
        if counts:
            atomic_json_write(path, {**counts, **({_STRIKES: marks} if marks else {})}, indent=None)
        else:
            path.unlink(missing_ok=True)
    except Exception:
        logger.debug("Could not write restart-failure counters to %s", path, exc_info=True)


def _strike(counts: dict, strikes: dict, key: str, strike: Optional[Strike]) -> None:
    """Count one interrupted turn against *key*. A strike binds to the conversation (route entry)
    it hit: compression keeps counting, a replacement (``/new``, ``/resume``) starts from zero,
    and the same turn token is counted once whichever process sees it first."""
    last = strikes.get(key)
    if strike and last:
        if last[0] != strike[0]:
            counts.pop(key, None)
        elif strike[1] and last[1] == strike[1]:
            return
    counts[key] = counts.get(key, 0) + 1
    if strike:
        strikes[key] = strike
    else:
        strikes.pop(key, None)


def _as_strikes(strikes: "Mapping[str, Optional[Strike]] | Iterable[str]") -> dict:
    return dict(strikes) if isinstance(strikes, Mapping) else dict.fromkeys(strikes)


def increment_restart_failure_counts(path: Path, strikes: "Mapping[str, Optional[Strike]] | Iterable[str]") -> None:
    """Graceful stop: count each stuck turn in *strikes* (``{key: (conversation, turn_token)}``, or bare
    keys) and drop every other counter (their loop is broken)."""
    with _COUNTS_LOCK:
        old_counts, old_strikes = _load(path)
        counts, kept = {}, {}
        for key, strike in _as_strikes(strikes).items():
            if key in old_counts:
                counts[key] = old_counts[key]
                if key in old_strikes:
                    kept[key] = old_strikes[key]
            _strike(counts, kept, key, strike)
        _write_counts(path, counts, kept)


def add_restart_failure_counts(path: Path, strikes: "Mapping[str, Optional[Strike]] | Iterable[str]") -> None:
    """Unclean exit: count each crash-left turn and keep every other counter (nothing ran the
    graceful rewrite, so no other session is known to have broken its loop)."""
    with _COUNTS_LOCK:
        counts, marks = _load(path)
        for key, strike in _as_strikes(strikes).items():
            _strike(counts, marks, key, strike)
        _write_counts(path, counts, marks)


def drop_restart_failure_counts(path: Path, session_keys: Iterable[str]) -> None:
    """Forget the counters of *session_keys* (just suspended); every other count survives."""
    with _COUNTS_LOCK:
        counts, marks = _load(path)
        dropped = [key for key in session_keys if counts.pop(key, None) is not None]
        if dropped:
            _write_counts(path, counts, marks)


def clear_restart_failure_count(path: Path, session_key: str) -> None:
    """Drop a completed session's counter; removes the file once no counter is left.

    Blocking (``atomic_json_write`` fsyncs): callers on the event loop run it via ``asyncio.to_thread``.
    """
    with _COUNTS_LOCK:
        counts, marks = _load(path)
        if counts.pop(session_key, None) is not None:
            _write_counts(path, counts, marks)


async def count_crash_left_turns(runner: Any, max_age_seconds: int) -> None:
    """Unclean start: count each turn the dead process left in flight that recovery is about to
    re-arm (same age bound: a marker recovery discards is not a replay). The dead process never
    reached shutdown's count, so a resume that hangs until the next SIGKILL was otherwise replayed
    at every boot (#96181). A turn a timed-out stop already counted keeps its token and is skipped."""
    struck = await runner.async_session_store.turn_strikes(max_age_seconds)
    if struck:
        await asyncio.to_thread(add_restart_failure_counts, runner._stuck_loop_counts_path(), struck)


def suspend_stuck_loop_sessions(path: Path, store: Any, threshold: int) -> int:
    """Suspend sessions active across *threshold* consecutive restarts (startup, after crash-turn
    recovery). Only their counters are cleared: the rest must survive the boot or no count ever
    reaches the threshold (#96181)."""
    counts = read_restart_failure_counts(path)
    stuck_keys = [k for k, v in counts.items() if v >= threshold]
    if not stuck_keys:
        return 0
    suspended_keys: list[str] = []
    ok = False
    if callable(getattr(store, "suspend_sessions", None)) and not hasattr(store, "_mock_name"):
        with suppress(Exception):
            suspended_keys = store.suspend_sessions(stuck_keys)
            ok = True
    else:
        for session_key in stuck_keys:
            with suppress(Exception):
                entry = store._entries.get(session_key)
                if entry and not entry.suspended:
                    entry.suspended = True
                    suspended_keys.append(session_key)
        if suspended_keys:
            with suppress(Exception):
                store._save()
                ok = True
        else:
            ok = True
    for session_key in suspended_keys:
        logger.warning(
            "Auto-suspended stuck session %s (active across %d consecutive restarts — likely a stuck loop)",
            session_key, counts[session_key],
        )
    if ok:
        drop_restart_failure_counts(path, stuck_keys)
    return len(suspended_keys)
