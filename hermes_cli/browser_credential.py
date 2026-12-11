"""The browser credential, and how every grant made under it ends when it is replaced.

The browser credential is the dashboard session token (``hermes_cli.web_server._SESSION_TOKEN``). A
loopback Webapp tab holds it; behind the sign-in gate each Webapp login is bound to it
(``hermes_cli.webapp_sign_in``). The gateway keeps the Webapp's credential in its home
(``gateway.webapp_listener.browser_session_token``) and sets it when its listener starts.

Every grant a browser gets under the credential records the credential's generation, a SHA-256 digest
of it, when the grant is made, and is honoured only while :func:`is_current` says that generation is
still the one in use: window and launch tickets (``web_routers.webapp``), socket tickets
(``web_session_sockets.ticket_refusal``), Bot Desktop viewer tickets (``web_routers.display``), file
tickets (``web_server_file_tickets``), open sockets (``web_session_sockets.track``) and a cookie
login's binding (``webapp_sign_in.check``). Stores keep the generation, never the credential.

:func:`rotate` (``hermes webapp --sign-out``) replaces the credential, then runs every revoker
registered with :func:`on_rotate`: grants that stay in use without being presented again (open
sockets) end at once, and stores drop what can no longer be redeemed.
"""
from __future__ import annotations

import hashlib
import hmac
import threading
from typing import Any, Callable, Optional

_lock = threading.Lock()
#: Revoker name -> callable that ends the grants made under a replaced credential and returns how
#: many it ended.
_revokers: dict[str, Callable[[], int]] = {}
#: Browser credential owned by the gateway's active Webapp listener (isolated from
#: ``web_server._SESSION_TOKEN``, which remains the process/private-listener token).
_webapp_credential: Optional[str] = None
_webapp_overlay: Any = None


def set_webapp_credential(credential: str, overlay: Any = None) -> None:
    """Record *credential* as the active gateway Webapp listener's browser credential."""
    global _webapp_credential, _webapp_overlay
    with _lock:
        _webapp_credential = credential
        _webapp_overlay = overlay
    if overlay is not None:
        overlay.webapp_session_token = credential


def clear_webapp_credential(overlay: Any = None) -> None:
    """Clear the active Webapp browser credential (identity-conditional when *overlay* is given, so
    closing a superseded listener during a hot rebind never wipes its replacement's credential)."""
    global _webapp_credential, _webapp_overlay
    if overlay is not None:
        overlay.webapp_session_token = ""
    with _lock:
        if overlay is not None and _webapp_overlay is not overlay:
            return
        _webapp_credential = None
        _webapp_overlay = None


def current() -> str:
    """The browser credential in use now."""
    from hermes_cli import web_server
    from hermes_cli.web_server_surface import active_listener_state, session_token_for, surface

    overlay = active_listener_state()
    if overlay is not None:
        if surface(overlay) != "webapp":
            return session_token_for(overlay)
        if hasattr(overlay, "webapp_session_token"):
            return overlay.webapp_session_token or ""
    with _lock:
        if _webapp_credential is not None:
            return _webapp_credential
    return web_server._SESSION_TOKEN


def generation_of(credential: str) -> str:
    """The generation a grant made under *credential* records."""
    return hashlib.sha256(credential.encode()).hexdigest()


def generation() -> str:
    """The generation of the credential in use now."""
    return generation_of(current())


def is_current(recorded: Optional[str]) -> bool:
    """Whether a grant that recorded generation *recorded* was made under the credential in use now."""
    return current_if(recorded) is not None


def current_if(recorded: Optional[str]) -> Optional[str]:
    """The credential in use now when *recorded* is its generation, else None. For a grant that
    hands the credential over or binds a login to it: one read, so a rotation between the check
    and the use cannot pass on the credential that replaced the one the grant was made under."""
    credential = current()
    if not credential or recorded is None or not hmac.compare_digest(recorded, generation_of(credential)):
        return None
    return credential


def on_rotate(name: str, revoker: Callable[[], int]) -> None:
    """Run *revoker* each time the credential is replaced; registering a name again replaces it."""
    with _lock:
        _revokers[name] = revoker


def revoke_all() -> dict[str, int]:
    """Run every registered revoker without changing the credential (e.g. when stopping Webapp)."""
    with _lock:
        revokers = dict(_revokers)
    return {name: revoker() for name, revoker in revokers.items()}


def rotate(credential: str) -> dict[str, int]:
    """Make *credential* the browser credential and end every grant made under the one it replaces.
    Returns how many grants each registered revoker ended, by name. Safe from any thread.

    When managed by the gateway's Webapp listener, updates the Webapp credential and overlay only
    without mutating ``web_server._SESSION_TOKEN`` (the private listener's process token).
    """
    global _webapp_credential
    from hermes_cli import web_server

    with _lock:
        managed = _webapp_credential is not None or _webapp_overlay is not None
        if managed:
            _webapp_credential = credential
            overlay = _webapp_overlay
        else:
            overlay = None
        revokers = dict(_revokers)
    if managed:
        if overlay is not None:
            overlay.webapp_session_token = credential
    else:
        web_server._SESSION_TOKEN = credential
    return {name: revoker() for name, revoker in revokers.items()}
