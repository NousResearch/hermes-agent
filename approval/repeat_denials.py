"""What the person refused, held until they next tell the agent something.

A human Deny already tells the model not to retry, but the model (or a subagent or a parallel tool
call working for the same chat) can still propose the identical operation again, and each proposal
used to raise a fresh card. The gate remembers an explicit human Deny per approval session key and
refuses an identical later request without asking again. Only a new instruction from the person
clears the memory: the start of a turn they sent, or a /steer they typed mid-turn. Tool results,
background notices, subagent turns and other synthesized turns never clear it, and nothing here
ever approves anything: a later request after a new instruction is asked about as usual.

"Identical" is the gate's noun (command, code, action) plus the exact text the card would show.
"""

from __future__ import annotations

import hashlib
import threading

_lock = threading.Lock()
_denied: dict[str, set[str]] = {}
_MAX_SESSIONS = 256


def _fingerprint(noun: str, command: str) -> str:
    return hashlib.sha256(f"{noun}\0{command}".encode("utf-8", "surrogatepass")).hexdigest()


def remember(session_key: str, noun: str, command: str) -> None:
    """Record an explicit human Deny for this exact operation in this chat."""
    with _lock:
        denied = _denied.pop(session_key, set())
        denied.add(_fingerprint(noun, command))
        _denied[session_key] = denied
        while len(_denied) > _MAX_SESSIONS:
            _denied.pop(next(iter(_denied)))


def was_denied(session_key: str, noun: str, command: str) -> bool:
    """True when the person refused this exact operation since their last instruction."""
    with _lock:
        return _fingerprint(noun, command) in _denied.get(session_key, ())


def note_user_instruction(session_key: str) -> None:
    """The person spoke: every earlier refusal is theirs to revisit, so ask again next time."""
    with _lock:
        _denied.pop(session_key, None)
