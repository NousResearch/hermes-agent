"""Whether a server could be reached while its model list was requested. A listing that fails falls back to
saved models, so a picker row alone cannot tell "nothing new" from "the server is off"."""

import ssl
import urllib.error
from contextlib import contextmanager
from contextvars import ContextVar

_asked: ContextVar[dict[str, bool] | None] = ContextVar("catalog_asked", default=None)


def watch_catalog_requests() -> dict[str, bool]:
    """From here on, until the next watch: ``reached`` is absent while nothing was sent, else whether any request got through."""
    _asked.set(asked := {})
    return asked


@contextmanager
def catalog_request():
    """Any HTTP reply (a refused key too) and a server that connects but is slow count as reached."""
    reached = True
    try:
        yield
    except urllib.error.URLError as exc:  # a slow reply is a bare TimeoutError
        reached = isinstance(exc, urllib.error.HTTPError) or not isinstance(exc.reason, OSError) or isinstance(exc.reason, ssl.SSLError)
        raise
    finally:
        if (asked := _asked.get()) is not None:
            asked["reached"] = reached or asked.get("reached", False)
