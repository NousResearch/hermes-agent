"""Call mode for voice chat: one hands-free call at a time, machine-wide.

A *call* is a voice chat that keeps listening on its own: no key press per sentence, no
hang-up after a few silent captures, and what you say is sent straight to the agent (no draft
step). Only one session may hold the call at a time because there is one microphone, so the
call is guarded by a non-blocking ``flock`` on ``<HERMES_HOME>/runtime/voice-call.lock`` with the
holder's session id written inside. The kernel drops the lock when the process dies, so a crashed
TUI never leaves a call stuck.
"""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path
from typing import Optional

try:  # POSIX only; on Windows the in-process guard still serialises calls of one process.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

# Spoken hang-up words, on top of ``voice.stop_phrases``. Matched like stop phrases: the whole
# utterance must equal one of them, so "no cuelgues todavía" still reaches the agent.
CALL_STOP_PHRASES = ("colgar", "cuelga", "stop", "hang up")

_guard = threading.Lock()
_fd: Optional[int] = None
_holder: str = ""


def lock_path() -> Path:
    # Root, not the active profile: one microphone, so one call for the whole machine.
    from hermes_constants import get_default_hermes_root

    return Path(get_default_hermes_root()) / "runtime" / "voice-call.lock"


def _read_holder(fd: int) -> str:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        return os.read(fd, 256).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def acquire(session_id: str) -> tuple[bool, str]:
    """Take the call for *session_id* → ``(True, session_id)`` or ``(False, holder_session_id)``.

    Re-acquiring by the session that already holds it succeeds (idempotent)."""
    global _fd, _holder
    session_id = str(session_id or "").strip() or "unknown"
    with _guard:
        if _fd is not None:
            return (True, session_id) if _holder == session_id else (False, _holder)
        path = lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = _read_holder(fd) or "?"
            os.close(fd)
            return False, holder
        os.ftruncate(fd, 0)
        os.write(fd, session_id.encode("utf-8"))
        _fd, _holder = fd, session_id
        return True, session_id


def release(session_id: Optional[str] = None) -> bool:
    """Hang up. With *session_id* only that session's call is released; True when released."""
    global _fd, _holder
    with _guard:
        if _fd is None or (session_id is not None and _holder != str(session_id)):
            return False
        fd, _fd, _holder = _fd, None, ""
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
        with contextlib.suppress(OSError):
            os.close(fd)  # closing the descriptor drops the flock
        return True


def holder() -> str:
    """Session id holding the call in THIS process, else ``""``."""
    with _guard:
        return _holder


def is_active(session_id: Optional[str] = None) -> bool:
    """True while a call is held by this process (by *session_id* when given)."""
    with _guard:
        return _fd is not None and (session_id is None or _holder == str(session_id))
