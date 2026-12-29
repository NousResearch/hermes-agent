"""Which inference URL stored with a Nous sign-in may receive its bearer."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from agent.secret_scope import UnscopedSecretError, get_secret
from hermes_cli.auth_constants import DEFAULT_NOUS_INFERENCE_URL, DEFAULT_NOUS_WELCOME_URL
from hermes_cli.auth_nous import _ALLOWED_NOUS_INFERENCE_HOSTS

logger = logging.getLogger(__name__)
_reported: set[str] = set()


def usable_inference_url(state: Mapping[str, Any]) -> str:
    """The ``inference_base_url`` of *state* (a stored sign-in or pool row), ``""`` when it has none.

    Login and refresh check the URL a Portal response names, but one saved before they did would
    keep receiving the bearer until the next refresh. A URL that is neither on a production host nor
    on the host of the profile's ``NOUS_INFERENCE_BASE_URL`` gives the production default instead.

    Checked where a request takes its destination, never written back: profiles that share the root
    sign-in have different overrides, and a borrowed row is saved into the root's own file.
    """
    stored = state.get("inference_base_url")
    if not isinstance(stored, str) or not stored.strip():
        return ""
    try:
        override = str(get_secret("NOUS_INFERENCE_BASE_URL") or "").strip()
    except UnscopedSecretError:  # without its profile scope a multiplexed call cannot tell the
        return stored  # operator's own host from a foreign one
    if _allowed(stored.strip(), override):
        return stored
    from hermes_cli.anon_auth import is_guest_state
    # A guest never falls back to the paid host, which refuses an anonymous JWT.
    default = DEFAULT_NOUS_WELCOME_URL if is_guest_state(state) else DEFAULT_NOUS_INFERENCE_URL
    if stored not in _reported:  # read many times per turn
        _reported.add(stored)
        # The raw value, never a re-parse of it: ``urlparse`` raises on some (``https://[``).
        logger.warning("nous: stored inference URL %.120r is not allowed, using %s", stored, default)
    return default


def _allowed(url: str, override: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.hostname in _ALLOWED_NOUS_INFERENCE_HOSTS:
            return True
        own = urlparse(override)
        return bool(own.hostname) and parsed.hostname == own.hostname and parsed.scheme in ("https", own.scheme)
    except ValueError:
        return False
