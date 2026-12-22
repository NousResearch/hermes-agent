"""Who an MCP server's OAuth sign-in may ask.

One connection serves every caller in the process, but its task runs in the context of whoever opened it, so a
reconnect asked (or stayed silent) on the opener's behalf. Now a connect attempt asks only while a caller who can
answer is waiting for it, with time to finish a sign-in, and only if the server was launched where a sign-in may
be asked: a gateway or startup discovery pass suppresses it for the server's life. With nobody waiting, an
attempt after the first connect stays silent (idle reconnects, keepalive drops); a self-probe never asks.
"""

from __future__ import annotations

import itertools
import logging
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from approval.context import _LOCAL_INTERACTIVE_SOURCES, _get_session_platform, _is_cron_approval_context, is_unattended_call
from tools.mcp.auth import flows

logger = logging.getLogger("tools.mcp.client")
_tokens = itertools.count()
_lock = threading.Lock()


def launch_allows_sign_in() -> bool:
    """Read where a server task is created. A discovery pass that suppressed sign-in (gateway, CLI startup,
    reload) sets the server's policy; a watch's or script's own suppression is about that one request only."""
    return flows._oauth_interactive_enabled.get() or is_unattended_call()


def caller_accepts_sign_in() -> bool:
    """Whether the current caller may be asked to sign in, if this process has a terminal to ask on. A chat on a
    messaging platform is not at that terminal, and a dashboard sign-in reports to its own flow, not here."""
    return (flows._oauth_interactive_enabled.get() and not is_unattended_call() and not _is_cron_approval_context()
            and flows.get_dashboard_oauth_flow() is None
            and (_get_session_platform() or "cli") in _LOCAL_INTERACTIVE_SOURCES)


def sign_in_wait(server: Any) -> float:
    """How long a caller must be willing to wait for a sign-in to finish."""
    return flows.login_connect_timeout(getattr(server, "_config", None) or {})


@contextmanager
def owner(server: Any, timeout: float) -> Iterator[None]:
    """While a caller waits ``timeout`` s for ``server`` to connect, the connect attempts it starts or joins may
    ask it to sign in, if it can be asked and can wait out a sign-in. A shorter wait never starts one."""
    owners = getattr(server, "_sign_in_owners", None)
    if not isinstance(owners, set) or timeout < sign_in_wait(server) or not caller_accepts_sign_in():
        yield
        return
    token = next(_tokens)
    with _lock:
        owners.add(token)
    try:
        yield
    finally:
        with _lock:
            owners.discard(token)


def attempt_policy(server: Any) -> bool | None:
    """For a connect attempt starting now: True to ask, False to stay silent, None to let the opener's context
    decide (the first connect, before the server ever connected, which its opener is waiting on)."""
    if server._oauth_suppressed_for_revival or not server._launch_allows_sign_in:
        return False
    if server._sign_in_owners:
        return True
    return None if not server._ever_connected else False


def caller_may_be_asked(server: Any) -> bool:
    """The server's launch policy and the caller's, before asking whether this process has a terminal."""
    return getattr(server, "_launch_allows_sign_in", False) is True and caller_accepts_sign_in()


def caller_can_sign_in(server: Any) -> bool:
    """Whether the current caller can be asked to sign in to ``server`` here and now."""
    # A rejected static header cannot be repaired by an OAuth reconnect.
    return getattr(server, "_auth_type", "") == "oauth" and caller_may_be_asked(server) and flows._is_interactive()


def can_ask_now(server: Any) -> bool:
    """Whether ``server`` is parked on a sign-in nobody was asked for, and the current caller can be asked.
    False once someone was asked and did not sign in: the park then holds until the credentials change."""
    return (isinstance(getattr(server, "_auth_park", None), tuple) and getattr(server, "_sign_in_asked", True) is False
            and caller_can_sign_in(server))


def wait_for_sign_in(server_name: str, server: Any, what: str, wait) -> bool:
    """``wait()``, then once more if it only joined an attempt that had started silently (a watch's, an idle
    reconnect) and parked without asking anyone: this caller's own attempt asks."""
    if wait():
        return True
    if not can_ask_now(server):
        return False
    logger.info("MCP server '%s': %s joined a connect that could not ask for sign-in; asking now", server_name, what)
    return wait()
