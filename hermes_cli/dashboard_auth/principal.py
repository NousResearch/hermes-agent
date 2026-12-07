"""The dashboard principal a request acts as: who is signed in, as one stable string.

On a gateway with dashboard auth (a Hermes Cloud machine's Webapp shared with teammates) several
people reach the same routes, each through a verified identity: a cookie or bearer ``Session``, a
``TokenPrincipal``, or a consumed ws-ticket's ``{user_id, provider, issuer}``. :func:`principal_of`
keys each one by provider, issuer and subject, so one subject string at two providers is two
people. Without dashboard auth (local Desktop, loopback, one user) a request has no principal
(``None``), and every store that scopes by principal serves it everything, as before.

Routers bind the principal once per request (:func:`bind`, through
``web_routers._common.act_as_dashboard_principal``); worker threads see it because every hop copies
the request's context. Work outside a request (pollers, the machine sync) binds nothing and so acts
for the machine itself.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

#: A request on an auth-gated gateway that carries no identity this module reads: owns nothing.
NOBODY = "nobody:"

_principal: ContextVar[Optional[str]] = ContextVar("dashboard_principal", default=None)


def _key(provider: Any, issuer: Any, subject: Any) -> Optional[str]:
    if not isinstance(subject, str) or not subject:
        return None
    return f"{provider or ''}|{issuer or ''}|{subject}"


def principal_of(identity: Any) -> str:
    """The stable principal of a verified identity; :data:`NOBODY` for anything else."""
    if isinstance(identity, dict):
        key = _key(identity.get("provider"), identity.get("issuer"), identity.get("user_id"))
    elif hasattr(identity, "user_id"):
        key = _key(identity.provider, getattr(identity, "issuer", ""), identity.user_id)
    else:
        key = _key(getattr(identity, "provider", ""), "", getattr(identity, "principal", None))
    return key or NOBODY


def of_request(app_state: Any, request_state: Any, identity: Any = None) -> Optional[str]:
    """The principal a request (or socket) acts as: None on a gateway without dashboard auth."""
    if not getattr(app_state, "auth_required", False):
        return None
    found = identity or getattr(request_state, "session", None)
    return principal_of(found) if found is not None else NOBODY


def bind(principal: Optional[str]) -> None:
    """Act as *principal* for the rest of this request's task (and the threads it hands work to)."""
    _principal.set(principal)


def current() -> Optional[str]:
    return _principal.get()


@contextmanager
def acting_as(principal: Optional[str]) -> Iterator[None]:
    """Act as *principal* inside the block only (work done for the principal that began it, such as
    a sign-in its own browser's redirect completes)."""
    token = _principal.set(principal)
    try:
        yield
    finally:
        _principal.reset(token)
