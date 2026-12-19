"""Password managers unlocked from the app itself lock once the app is gone.

Desktop only attaches to the gateway: quitting it closes its sockets and leaves this process, and the
session tokens in its memory, running. An unlock a chat asked for ends with that chat; one made in
Settings or the Browser bar belongs to no chat, so it ends here, once no app is left.

The rule: this module keeps its own set of app connections, changed only under ``_guard``. A
connection joins when it names its kind (``client.kind``: Desktop, the Webapp, a TUI, a phone) or
calls ``vault.unlock``, and leaves the moment ``handle_ws`` sees it disconnect, before its in-flight
requests drain. When the set empties a grace starts; if no app joined by its end, the app's unlocks are
released and the lock epoch moves on. An unlock that began in an older epoch is released when it
returns, so a slow ``bw unlock`` never outlives the lock that ended its app. Cron jobs, ACP and bot
delivery dial the same WebSocket without a kind and never call ``vault.unlock``, so they never keep an
app's unlock alive.
"""

from __future__ import annotations

import logging
import weakref
from threading import Lock, Timer
from typing import Any, Optional

logger = logging.getLogger(__name__)

# A reload or a network blip reconnects well within this.
GRACE_S = 20.0

_guard = Lock()
_apps: set[Any] = set()
_departed: weakref.WeakSet[Any] = weakref.WeakSet()  # a request still draining must not rejoin
_pending: Optional[Timer] = None
_generation = 0  # moves whenever a grace is armed or abandoned: an older timer firing does nothing
_epoch = 0  # moves every time the app's unlocks are released


def _release() -> None:
    from agent.vault_backends import unlock  # lazy: ws.py imports this module on attach

    logger.info("no app connected: ending password-manager unlocks made in the app")
    unlock.release_session(unlock.APP_OWNER)


def _gone(transport: Any) -> bool:
    try:
        return transport in _departed
    except TypeError:  # a transport that cannot be weakly referenced never disconnects through handle_ws
        return False


def _join(transport: Any) -> None:
    global _pending, _generation
    if transport is None or _gone(transport):
        return
    _apps.add(transport)
    if _pending is not None:  # back within the grace
        _pending.cancel()
        _pending = None
        _generation += 1


def client_declared(transport: Any) -> None:
    """*transport* just said who it is: it is the app when that names a kind."""
    from gateway.session_client import client_kind

    if client_kind(getattr(transport, "client_identity", None) or {}) is None:
        return
    with _guard:
        _join(transport)


def client_left(transport: Any) -> None:
    """*transport* disconnected: if it was the last app, end the app's unlocks after the grace."""
    global _pending, _generation
    with _guard:
        _departed.add(transport)
        if transport not in _apps:
            return
        _apps.discard(transport)
        if _apps:
            return
        _generation += 1
        mine = _generation

        def lock_if_still_alone() -> None:
            global _pending, _epoch
            with _guard:
                if mine != _generation or _apps:
                    return
                _pending = None
                _epoch += 1
                _release()

        timer = Timer(GRACE_S, lock_if_still_alone)
        timer.daemon = True
        timer.start()
        _pending = timer


def unlock_started(transport: Any) -> Optional[int]:
    """An app unlock begins on *transport*, which counts as the app from now on. Returns the lock epoch,
    or ``None`` for an in-process call with no connection to end it (only the idle lock applies)."""
    if transport is None:
        return None
    with _guard:
        _join(transport)
        return _epoch


def unlock_finished(started_epoch: Optional[int]) -> None:
    """The unlock begun in *started_epoch* returned. The token it just stored goes too when the app's
    unlocks were released meanwhile, or when no app is left and no grace is running to end it."""
    if started_epoch is None:
        return
    with _guard:
        if started_epoch != _epoch or (not _apps and _pending is None):
            _release()
