"""Retire profile-local routes without importing the auxiliary router on sign-in."""

import threading
from collections.abc import Callable

from hermes_constants import hermes_home_key

clients: dict[tuple, tuple] = {}
lock = threading.Lock()


def evict_endpoints(matches: Callable[[object], bool]) -> None:
    home = hermes_home_key()
    with lock:
        for key, (client, _, _) in list(clients.items()):
            if key[0] == home and matches(getattr(client, "base_url", None)):
                del clients[key]  # A concurrent caller may still be using the client.
