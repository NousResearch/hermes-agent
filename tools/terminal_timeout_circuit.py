"""In-process circuit for exact terminal retries after Hermes-owned timeouts.

A terminal command that hit its execution deadline may have completed some of
its side effects before it was killed. Re-running the exact same command in the
same session is therefore unsafe: the model should inspect the external state
and continue from what completed instead of repeating the whole operation.

The circuit is deliberately process-local and session-scoped. It keeps only
salted hashes in memory, never writes command text or fingerprints to disk, and
resets when the Hermes process exits. There is no cross-process or cross-restart
state and no time-based expiry; a bounded FIFO keeps memory finite.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections import OrderedDict

_MAX_ENTRIES = 512
_entries: OrderedDict[tuple[str, str], None] = OrderedDict()
_entries_lock = threading.Lock()
# A per-process salt keeps raw command text out of any ephemeral dump of the
# dict; the salt itself never leaves memory either.
_ephemeral_salt = secrets.token_bytes(32)


def scope_key(session_id: str | None, task_id: str | None) -> str:
    """Namespace the two caller identifiers so equal strings cannot collide."""
    if session_id:
        return f"session:{session_id}"
    if task_id:
        return f"task:{task_id}"
    return ""


def _fingerprint(*, env_type: str, command: str, workdir: str | None, pty: bool) -> str:
    payload = json.dumps(
        {
            "env_type": env_type,
            "command": command,
            "workdir": workdir or "",
            "pty": bool(pty),
        },
        sort_keys=True,
        separators=(",", ":"),
        # Escape non-ASCII (including surrogateescape filenames) so .encode("utf-8")
        # cannot raise on a lone surrogate before any timeout exists.
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(_ephemeral_salt + payload).hexdigest()


def is_blocked(
    session_key: str,
    *,
    env_type: str,
    command: str,
    workdir: str | None = None,
    pty: bool = False,
) -> bool:
    """Whether this exact terminal operation already timed out in the session."""
    if not session_key:
        return False
    key = (session_key, _fingerprint(env_type=env_type, command=command, workdir=workdir, pty=pty))
    with _entries_lock:
        return key in _entries


def record_timeout(
    session_key: str,
    *,
    env_type: str,
    command: str,
    workdir: str | None = None,
    pty: bool = False,
) -> None:
    """Remember an exact operation whose Hermes-owned deadline expired."""
    if not session_key:
        return
    key = (session_key, _fingerprint(env_type=env_type, command=command, workdir=workdir, pty=pty))
    with _entries_lock:
        _entries[key] = None
        _entries.move_to_end(key)
        while len(_entries) > _MAX_ENTRIES:
            _entries.popitem(last=False)


def reset_for_tests() -> None:
    """Clear the process-local circuit (tests only)."""
    with _entries_lock:
        _entries.clear()
