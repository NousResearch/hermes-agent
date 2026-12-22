"""Who an MCP server's OAuth sign-in may ask.

One connection serves every caller in the process, but its task runs in the context of whoever opened it. A
reconnect there would ask (or stay silent) on the opener's behalf: a watch's reconnect opened a browser because
a chat had connected the server first, and a chat's reconnect never asked because a watch had. So each request
notes itself on the server, and the next connect attempt asks only if the latest request came from someone who
can answer. With no request yet, the opener's own context still decides; a self-probe never asks.
"""

from __future__ import annotations

from typing import Any

from approval.context import _LOCAL_INTERACTIVE_SOURCES, _get_session_platform, _is_cron_approval_context, is_unattended_call
from tools.mcp.auth import flows


def caller_accepts_sign_in() -> bool:
    """Whether the current caller may be asked to sign in, if this process has a terminal to ask on. A chat on a
    messaging platform is not at that terminal, and a dashboard sign-in reports to its own flow, not here."""
    return (flows._oauth_interactive_enabled.get() and not is_unattended_call() and not _is_cron_approval_context()
            and flows.get_dashboard_oauth_flow() is None
            and (_get_session_platform() or "cli") in _LOCAL_INTERACTIVE_SOURCES)


def note_requester(server: Any, *, shared: bool) -> None:
    """Record the current caller as the one the next connect attempt serves. ``shared``: another request is
    still being served or waiting for the same reconnect, so a caller who cannot be asked must not silence it."""
    accepts = caller_accepts_sign_in()
    if accepts or not shared:
        server._sign_in_allowed = accepts
        server._oauth_suppressed_for_revival = False


def can_ask_now(server: Any) -> bool:
    """Whether ``server`` is parked on a sign-in nobody was asked for, and the current caller can be asked.
    False once someone was asked and did not sign in: the park then holds until the credentials change."""
    return (isinstance(getattr(server, "_auth_park", None), tuple) and getattr(server, "_sign_in_asked", True) is False
            and caller_accepts_sign_in() and flows._is_interactive())
