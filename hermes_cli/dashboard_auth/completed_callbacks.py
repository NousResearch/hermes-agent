"""OAuth callbacks that already signed someone in, remembered briefly.

A sign-in can reach ``/auth/callback`` twice with the same ``code`` and ``state``: the Android
app's custom tab opens the callback a second time a moment after the first (#147738). Providers
accept an authorization code once, so redeeming it again fails with ``invalid_grant``, and that
error was what the visible tab showed although the sign-in had worked. ``routes.auth_callback``
records each completed ``state`` here (the random value from its own PKCE cookie, checked against
the query first) and answers a repeat without redeeming the code again. Only digests are kept, for
:data:`TTL_SECONDS`; nothing here grants a session.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Optional

#: How long a completed callback is recognised; a duplicate tab arrives within about a second.
TTL_SECONDS = 120.0
_MAX_ENTRIES = 1024

_lock = threading.Lock()
#: digest of the PKCE ``state`` -> (expiry on the monotonic clock, whether it was a native sign-in)
_completed: OrderedDict[bytes, tuple[float, bool]] = OrderedDict()


def _digest(state: str) -> bytes:
    return hashlib.sha256(state.encode()).digest()


def record(state: str, *, native: bool) -> None:
    """Remember that the callback carrying *state* completed a sign-in."""
    now = time.monotonic()
    with _lock:
        _completed[_digest(state)] = (now + TTL_SECONDS, native)
        _completed.move_to_end(_digest(state))
        while _completed and (len(_completed) > _MAX_ENTRIES or next(iter(_completed.values()))[0] <= now):
            _completed.popitem(last=False)


def completed(state: str) -> Optional[bool]:
    """Whether the sign-in that *state* belongs to was native, or ``None`` when no callback with
    *state* completed within :data:`TTL_SECONDS`."""
    with _lock:
        entry = _completed.get(_digest(state))
    if entry is None or entry[0] <= time.monotonic():
        return None
    return entry[1]
