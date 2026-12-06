"""Who an ADDED account belongs to: the dashboard principal that added it.

On a gateway with dashboard auth (a Hermes Cloud machine's Webapp shared with teammates) every
signed-in person reaches the same ``/api/cloud/*`` routes. An added account records the principal
that added it, and the account-scoped routes, the Machines snapshot and the relay's machine passes
serve it to that principal only; anyone else is told no such account exists. Without dashboard
auth (local Desktop, loopback, one user) there is no principal and every added account is served
as before. The install account (this install's own Nous login) is the install's, never owned.

The principal is bound per request (:func:`bind`) by the routes that serve accounts or relay to
their rows; worker threads see it because every hop copies the request's context.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Optional

#: A request on an auth-gated gateway that carries no identity this module reads: owns nothing.
NOBODY = "nobody:"

_principal: ContextVar[Optional[str]] = ContextVar("cloud_account_principal", default=None)


def _key(provider: Any, issuer: Any, subject: Any) -> Optional[str]:
    if not isinstance(subject, str) or not subject:
        return None
    return f"{provider or ''}|{issuer or ''}|{subject}"


def principal_of(identity: Any) -> str:
    """The stable principal of a verified dashboard identity: a ``Session``, a ``TokenPrincipal``
    or a consumed ws-ticket's ``{user_id, provider, issuer}``; :data:`NOBODY` for anything else."""
    if isinstance(identity, dict):
        key = _key(identity.get("provider"), identity.get("issuer"), identity.get("user_id"))
    elif hasattr(identity, "user_id"):
        key = _key(identity.provider, getattr(identity, "issuer", ""), identity.user_id)
    else:
        key = _key(getattr(identity, "provider", ""), "", getattr(identity, "principal", None))
    return key or NOBODY


def of_request(app_state: Any, request_state: Any, identity: Any = None) -> Optional[str]:
    """The principal a request acts as: None on a gateway without dashboard auth."""
    if not getattr(app_state, "auth_required", False):
        return None
    found = identity or getattr(request_state, "session", None) or getattr(request_state, "native_http_principal", None)
    return principal_of(found) if found is not None else NOBODY


def bind(principal: Optional[str]) -> None:
    """Act as *principal* for the rest of this request's task (and the threads it hands work to)."""
    _principal.set(principal)


def current() -> Optional[str]:
    return _principal.get()


def may_use(record: dict) -> bool:
    """Whether the current principal may see and use this added-account record."""
    who = _principal.get()
    return who is None or record.get("owner") == who
