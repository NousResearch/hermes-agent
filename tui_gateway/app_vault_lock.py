"""Password managers unlocked from the app itself lock once the app is gone.

Desktop only attaches to the gateway: quitting it closes its sockets and leaves this process, and the
session tokens in its memory, running. An unlock a chat asked for ends with that chat; one made in
Settings or the Browser bar belongs to no chat, so it ends here, when the last client has left."""

from __future__ import annotations

import logging
from threading import Lock, Timer
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# A reload or a network blip reconnects well within this.
GRACE_S = 20.0

_guard = Lock()
_pending: Optional[Timer] = None
_generation = 0


def _any_client() -> bool:
    from tui_gateway import server
    with server._live_transports_lock:
        return bool(server._live_transports)


def client_left(any_client: Callable[[], bool] = _any_client) -> None:
    """Call after a client disconnected: unless one is connected when the grace ends, end the app's unlocks.

    Only the newest disconnect's grace counts: a client that left, came back and left again cancels the
    earlier timer, and one already firing finds a newer generation and does nothing."""
    global _pending, _generation
    if any_client():
        return
    with _guard:
        _generation += 1
        mine = _generation
        if _pending is not None:
            _pending.cancel()

        def lock_if_still_alone() -> None:
            global _pending
            with _guard:
                if mine != _generation:
                    return
                _pending = None
            if not any_client():
                from agent.vault_backends import unlock  # lazy: ws.py imports this module on attach

                logger.info("no client for %.0fs: ending password-manager unlocks made in the app", GRACE_S)
                unlock.release_session(unlock.APP_OWNER)

        timer = Timer(GRACE_S, lock_if_still_alone)
        timer.daemon = True
        timer.start()
        _pending = timer
