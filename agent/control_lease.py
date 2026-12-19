"""Shared cross-platform file-locked control lease primitives.

Used by both ``bots/desktop/lease.py`` (Linux Bot Desktop) and ``browser/screen_lease.py``
(cross-platform CDP Browser Screen) so both surfaces share one cross-process file lock
(``pm.filesystem.lock_fd`` / ``unlock_fd``), one atomic private JSON writer, one fail-closed
corrupt-file policy with operator warnings, and one thread-safe listener registry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Generic, Optional, TypeVar

from hermes_constants import secure_parent_dir
from pm.filesystem import lock_fd, unlock_fd

logger = logging.getLogger(__name__)

AGENT = "agent"
HUMAN = "human"
UNREADABLE_VIEWER_ID = "unreadable-lease"

_LOCK_TIMEOUT_S = 15.0
_REPLACE_RETRY_ATTEMPTS = 25
_REPLACE_RETRY_DELAY_S = 0.02
_READ_RETRY_ATTEMPTS = 5
_READ_RETRY_DELAY_S = 0.01

T = TypeVar("T")

_corrupt_warn_lock = threading.Lock()
_corrupt_warned: dict[tuple[str, str], float] = {}
_CORRUPT_WARN_COOLDOWN_S = 60.0


class HumanHasControl(RuntimeError):
    """Raised by screen- or browser-driving tools while a human holds control."""


def control_moved(admitted: object, current: object) -> bool:
    """True if control is now held by a human or the lease epoch changed since *admitted*."""
    return getattr(current, "holder", HUMAN) == HUMAN or getattr(current, "epoch", -1) != getattr(admitted, "epoch", -2)


def viewer_hash(viewer_id: Optional[str]) -> Optional[str]:
    """12-hex-char public identifier derived from a raw viewer capability token."""
    if not viewer_id:
        return None
    return hashlib.sha256(viewer_id.encode("utf-8")).hexdigest()[:12]


def private_dir(path: Path) -> None:
    """Create *path*'s parent directory and tighten its permissions to owner-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    secure_parent_dir(path)


def open_private(path: str | bytes | os.PathLike[str], flags: int) -> int:
    """``open(..., opener=open_private)``: create the file with mode 0600 regardless of umask."""
    return os.open(path, flags, 0o600)


def replace_with_retry(src: Path, dst: Path) -> None:
    """Atomically replace *dst* with *src*, retrying transient Windows ``PermissionError``."""
    for attempt in range(_REPLACE_RETRY_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= _REPLACE_RETRY_ATTEMPTS:
                raise
            time.sleep(_REPLACE_RETRY_DELAY_S)


def write_json_private(path: Path, payload: dict[str, object]) -> None:
    """Atomically write *payload* as 0600 JSON to *path* inside an owner-only parent directory."""
    private_dir(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", opener=open_private) as fh:
        fh.write(json.dumps(payload))
    replace_with_retry(tmp, path)


def warn_corrupt_lease(path: Path, reason: str) -> None:
    """Rate-limited WARNING when a lease file fails closed, with recovery guidance."""
    key = (str(path), reason)
    now = time.monotonic()
    with _corrupt_warn_lock:
        last = _corrupt_warned.get(key)
        if last is not None and now - last < _CORRUPT_WARN_COOLDOWN_S:
            return
        _corrupt_warned[key] = now
    logger.warning(
        "Control lease at %s failed closed (%s); agent actions are refused until a forced release "
        "or the corrupt file is removed.",
        path,
        reason,
    )


def clear_corrupt_warning(path: Path) -> None:
    """Clear any rate-limit state for *path* once a valid lease is read or written."""
    prefix = str(path)
    with _corrupt_warn_lock:
        for key in [k for k in _corrupt_warned if k[0] == prefix]:
            del _corrupt_warned[key]


_MISSING = object()


def read_json_lease(path: Path) -> tuple[object, Optional[str]]:
    """Read and parse JSON from *path*.

    Returns ``(_MISSING, None)`` when *path* does not exist, ``(data, None)`` on success, or
    ``(None, error_reason)`` when the file is unreadable or invalid JSON (and logs a WARNING).
    """
    raw: Optional[str] = None
    for attempt in range(_READ_RETRY_ATTEMPTS):
        try:
            raw = path.read_text(encoding="utf-8-sig")
            break
        except FileNotFoundError:
            clear_corrupt_warning(path)
            return _MISSING, None
        except PermissionError:
            if attempt + 1 < _READ_RETRY_ATTEMPTS:
                time.sleep(_READ_RETRY_DELAY_S)
                continue
            warn_corrupt_lease(path, "lease file unreadable")
            return None, "lease file unreadable"
        except (OSError, UnicodeDecodeError):
            warn_corrupt_lease(path, "lease file unreadable")
            return None, "lease file unreadable"
    if raw is None:
        warn_corrupt_lease(path, "lease file unreadable")
        return None, "lease file unreadable"
    try:
        return json.loads(raw), None
    except ValueError:
        warn_corrupt_lease(path, "lease file corrupt")
        return None, "lease file corrupt"


class FileLock:
    """Cross-process critical section over a sibling ``.lock`` file using ``pm.filesystem.lock_fd``."""

    def __init__(self, path: Path, *, timeout_s: float = _LOCK_TIMEOUT_S) -> None:
        self._lockfile = path.with_suffix(".lock")
        self._timeout_s = timeout_s
        self._fd: Optional[int] = None

    def __enter__(self) -> FileLock:
        private_dir(self._lockfile)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._lockfile, flags, 0o600)
        try:
            try:
                if not lock_fd(fd, wait=True, timeout=self._timeout_s):
                    raise TimeoutError(f"timed out acquiring control lease lock {self._lockfile}")
            except ImportError:
                os.close(fd)
                return self
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            unlock_fd(fd)
        finally:
            os.close(fd)


class LeaseListeners(Generic[T]):
    """Thread-safe subscription list for in-process lease change notifications."""

    def __init__(self, label: str) -> None:
        self._label = label
        self._lock = threading.Lock()
        self._listeners: list[Callable[[str, T], None]] = []

    def subscribe(self, listener: Callable[[str, T], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)

        def _off() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return _off

    def notify(self, key: str, value: T) -> None:
        with self._lock:
            snapshot = list(self._listeners)
        for cb in snapshot:
            try:
                cb(key, value)
            except Exception:  # health: allow BLE001 -- one broken subscriber must not wedge handoff
                logger.debug("%s listener failed", self._label, exc_info=True)
