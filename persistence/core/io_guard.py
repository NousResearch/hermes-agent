"""In-memory locks that storage I/O must never run under.

The owner event loop takes a session's stream lock (``SessionEvents.lock``) and the routing
index lock (``SessionStore._lock``) blocking: they guard in-memory state only. A holder that
waits on SQLite meanwhile (a busy writer, an exhausted read pool) stalls the loop and every
session behind it, until the liveness watchdog restarts the gateway. ``MemoryLock`` marks such a
lock, and ``check_storage_io`` (the storage holder's read and write entry points call it)
reports SQLite access by a thread that holds one.

Read with no lock, then take the lock for the in-memory part (``SessionEvents.read_then_lock``).

Mode (``set_mode``): ``raise`` (set by ``tests/conftest.py``) raises ``StorageIOUnderMemoryLock``
unless every held critical section is listed in ``io_guard_allowlist.txt`` (known debt: delete its
line with the fix); ``off`` skips the check; ``warn`` (default) logs one warning per unlisted
critical section.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import traceback
from functools import lru_cache
from pathlib import Path

from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger(__name__)

_held = threading.local()
_warned: set[str] = set()
_warned_lock = threading.Lock()
_mode = "warn"


def set_mode(mode: str) -> str:
    """Set the guard mode (``"warn"``, ``"raise"``, or ``"off"``); returns the previous mode."""
    global _mode
    previous = _mode
    _mode = mode
    return previous


@lru_cache(maxsize=1)
def _root_prefixes() -> tuple[str, ...]:
    raw = os.path.normpath(project_root_str())
    resolved = os.path.realpath(raw)
    return tuple(dict.fromkeys(prefix.rstrip(os.sep) + os.sep for prefix in (raw, resolved)))


def warm() -> None:
    """Preload the install root and allowlist outside any guarded lock (no import-time I/O)."""
    _root_prefixes()
    allowlist()


class StorageIOUnderMemoryLock(RuntimeError):
    """Storage I/O attempted while this thread holds an in-memory-only lock."""


class MemoryLock:
    """A ``threading.Lock`` / ``RLock`` for in-memory state only (see the module docstring)."""

    __slots__ = ("_inner", "name")

    def __init__(self, name: str, inner=None):
        warm()
        self.name = name
        self._inner = inner if inner is not None else threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        acquired = self._inner.acquire(blocking, timeout)
        if acquired:
            entries = getattr(_held, "entries", None)
            if entries is None:
                entries = []
                _held.entries = entries
            # The critical section's owner: the frame that took the lock (``with`` or ``acquire()``).
            entries.append((id(self), self.name, sys._getframe(1).f_code))
        return acquired

    def release(self) -> None:
        self._inner.release()
        entries = getattr(_held, "entries", None)
        if not entries:
            return
        lock_id = id(self)
        if entries[-1][0] == lock_id:
            entries.pop()
            return
        for index in range(len(entries) - 1, -1, -1):
            if entries[index][0] == lock_id:
                del entries[index]
                break

    def locked(self) -> bool:
        return self._inner.locked()

    __enter__ = acquire

    def __exit__(self, *exc) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"<MemoryLock {self.name} {self._inner!r}>"


@lru_cache(maxsize=2048)
def _section(name: str, code) -> str:
    # Purely lexical normalization against the warmed root prefixes: zero filesystem syscalls
    # while a guarded lock is held, even on a cold cache miss.
    filename = os.path.normpath(code.co_filename)
    for prefix in _root_prefixes():
        if filename.startswith(prefix):
            rel = filename[len(prefix):].replace("\\", "/")
            return f"{name} {rel}:{code.co_qualname}"
    return f"{name} {os.path.basename(filename)}:{code.co_qualname}"


@lru_cache(maxsize=1)
def allowlist() -> frozenset:
    """The critical sections known to do storage I/O under their lock (``io_guard_allowlist.txt``)."""
    try:
        lines = Path(__file__).with_name("io_guard_allowlist.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    return frozenset(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def held_sections() -> tuple:
    """``"<lock> <file>:<qualname>"`` of every in-memory lock this thread holds, outermost first."""
    entries = getattr(_held, "entries", None)
    if not entries:
        return ()
    return tuple(_section(name, code) for _, name, code in entries)


def check_storage_io(operation: str) -> None:
    entries = getattr(_held, "entries", None)
    if not entries:
        return
    mode = _mode
    if mode == "off":
        return
    allowed = allowlist()
    unknown = [section for section in held_sections() if section not in allowed]
    if not unknown:
        return
    message = f"storage {operation} while holding in-memory lock(s): {'; '.join(unknown)}"
    if mode == "raise":
        raise StorageIOUnderMemoryLock(message)
    with _warned_lock:
        fresh = [section for section in unknown if section not in _warned]
        _warned.update(fresh)
    if fresh:
        logger.warning("%s\n%s", message, "".join(traceback.format_stack(limit=12)[:-1]))
