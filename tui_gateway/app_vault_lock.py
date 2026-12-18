"""Password managers unlocked from the app itself lock once the app is gone.

Desktop only attaches to the gateway: quitting it closes its sockets and leaves this process, and the
session tokens in its memory, running. An unlock a chat asked for ends with that chat; one made in
Settings or the Browser bar belongs to no chat, so it ends here, when the last client has left."""

from __future__ import annotations

from threading import Timer
from typing import Callable

from agent.vault_backends import unlock

# A reload or a network blip reconnects well within this.
GRACE_S = 20.0


def client_left(any_client: Callable[[], bool]) -> None:
    """Call after a client disconnected: unless one is connected when the grace ends, end the app's unlocks."""
    if any_client():
        return

    def lock_if_still_alone() -> None:
        if not any_client():
            unlock.release_session(unlock.APP_OWNER)

    timer = Timer(GRACE_S, lock_if_still_alone)
    timer.daemon = True
    timer.start()
