"""Which inference URL stored with a Nous sign-in may receive its bearer."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from agent.secret_scope import UnscopedSecretError, get_secret
from hermes_cli.auth_constants import DEFAULT_NOUS_INFERENCE_URL, DEFAULT_NOUS_WELCOME_URL
from hermes_cli.auth_nous import _ALLOWED_NOUS_INFERENCE_HOSTS
from utils import base_url_origin

logger = logging.getLogger(__name__)
_reported: set[str] = set()


def usable_inference_url(state: Mapping[str, Any]) -> str:
    """The ``inference_base_url`` of *state* (a stored sign-in or pool row), ``""`` when it has none.

    Login and refresh check the URL a Portal response names, but one saved before they did would
    keep receiving the bearer until the next refresh. A URL that is neither on a production host nor
    on the origin (host and port) of the profile's ``NOUS_INFERENCE_BASE_URL`` gives that override
    instead, or the production default without one.

    Checked where a request takes its destination, never written back: profiles that share the root
    sign-in have different overrides, and a borrowed row is saved into the root's own file.
    """
    stored = state.get("inference_base_url")
    if not isinstance(stored, str) or not stored.strip():
        return ""
    origin = _http_origin(stored)
    try:
        override = str(get_secret("NOUS_INFERENCE_BASE_URL") or "").strip()
    except UnscopedSecretError:
        # Without its profile scope a multiplexed call cannot tell the operator's own host from a
        # foreign one. A URL no request can use, or plain http to production, is wrong in any scope.
        if origin and (origin[0] == "https" or origin[1] not in _ALLOWED_NOUS_INFERENCE_HOSTS):
            return stored
        override = ""
    own = _http_origin(override)
    if origin and _allowed(origin, own):
        return stored
    from hermes_cli.anon_auth import is_guest_state
    if own:
        default = override.rstrip("/")
    else:  # a guest never falls back to the paid host, which refuses an anonymous JWT
        default = DEFAULT_NOUS_WELCOME_URL if is_guest_state(state) else DEFAULT_NOUS_INFERENCE_URL
    if stored not in _reported:  # read many times per turn
        _reported.add(stored)
        # The raw value, never a re-parse of it: ``urlparse`` raises on some (``https://[``).
        logger.warning("nous: stored inference URL %.120r is not allowed, using %s", stored,
                       "NOUS_INFERENCE_BASE_URL" if own else default)
    return default


def _http_origin(url: str) -> tuple[str, str, int] | None:
    """``(scheme, host, port)`` of *url*; None when no http request can be sent to it."""
    try:
        origin = base_url_origin(url)
    except ValueError:  # ``https://[``
        return None
    return origin if origin[0] in ("http", "https") else None


def _allowed(origin: tuple[str, str, int], own: tuple[str, str, int] | None) -> bool:
    if origin[0] == "https" and origin[1] in _ALLOWED_NOUS_INFERENCE_HOSTS:
        return True  # any port: the host is Nous's own, and sign-in stores what the Portal names there
    # The operator's http endpoint may be stored as https (443 for 80, else the same port).
    return origin == own or (own is not None and own[0] == "http"
                             and origin == ("https", own[1], 443 if own[2] == 80 else own[2]))
