"""Password managers unlocked from the app itself lock once the app is gone.

Desktop only attaches to the gateway: quitting it closes its sockets and leaves this process, and the
session tokens in its memory, running. An unlock a chat asked for ends with that chat; one made in
Settings or the Browser bar belongs to no chat, so it ends here, once no app is left.

An app is a connection that named its kind in its hello (``client.kind``: Desktop, the Webapp, a TUI,
a phone). Cron jobs, ACP and bot delivery dial the same WebSocket without one, so they never keep an
app's unlock alive."""

from __future__ import annotations

import logging
from threading import Lock, Timer
from typing import Any, Optional

logger = logging.getLogger(__name__)

# A reload or a network blip reconnects well within this.
GRACE_S = 20.0

_guard = Lock()
_pending: Optional[Timer] = None
_generation = 0


def _is_app(transport: Any) -> bool:
    from gateway.session_client import client_kind
    return client_kind(getattr(transport, "client_identity", None) or {}) is not None


def _any_app() -> bool:
    from tui_gateway import server
    with server._live_transports_lock:
        return any(_is_app(transport) for transport in server._live_transports)


def _release() -> None:
    from agent.vault_backends import unlock  # lazy: ws.py imports this module on attach

    logger.info("no app connected: ending password-manager unlocks made in the app")
    unlock.release_session(unlock.APP_OWNER)


def client_left(transport: Any) -> None:
    """Call once *transport* is unregistered: if it was the last app, end the app's unlocks after the grace.

    Only the newest disconnect's grace counts: an app that left, came back and left again cancels the
    earlier timer, and one already firing finds a newer generation and does nothing."""
    global _pending, _generation
    with _guard:
        if not _is_app(transport) or _any_app():
            return
        _generation += 1
        mine = _generation
        if _pending is not None:
            _pending.cancel()

        def lock_if_still_alone() -> None:
            global _pending
            with _guard:  # the whole decision, so a newer disconnect cannot arm its grace in between
                if mine != _generation:
                    return
                _pending = None
                if not _any_app():
                    _release()

        timer = Timer(GRACE_S, lock_if_still_alone)
        timer.daemon = True
        timer.start()
        _pending = timer


def unlock_finished(transport: Any) -> None:
    """Call after an app unlock returned. If the connection that asked is gone and no grace is left to end
    it (a slow ``bw unlock`` outlived the disconnect and its grace), the token it just stored ends now."""
    from tui_gateway import server
    if not _is_app(transport):
        return  # only an app's disconnect arms the grace, so only an app's unlock can outlive one
    with _guard:
        with server._live_transports_lock:
            gone = transport not in server._live_transports
        if gone and _pending is None and not _any_app():
            _release()
