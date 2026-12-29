"""The second factor on password sign-in.

A password provider with ``requires_second_factor`` never signs anyone in on its password alone.
``/auth/password-login`` parks its verified first factor here, keyed by the WebAuthn ceremony handle
that rides the challenge cookie, and answers with the request options of the registered
``supports_webauthn`` provider. ``/auth/webauthn/verify`` takes the first factor back (single use),
verifies the assertion, and only then asks the password provider to mint the session
(``complete_second_factor``). ``routes._complete_login`` re-verifies every session it delivers for
such a provider, and the provider rejects any session minted without the second factor.

When a provider requires the second factor and no ``supports_webauthn`` provider is registered
(unconfigured, or its library missing), password sign-in fails closed instead of falling back to
the password alone.

In memory and process-local, like ``native_flow`` and ``webauthn_state``: one gateway process serves
sign-in. Entries live as long as the ceremony challenge they ride.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

from hermes_cli.dashboard_auth.registry import ProviderEntry, list_provider_entries

# A first factor is parked only after a correct password (the password route is rate limited), so
# the cap bounds memory, not guessing.
_MAX_ENTRIES = 256

_lock = threading.Lock()


@dataclass(frozen=True)
class FirstFactor:
    """A password sign-in that passed its first factor and waits for the second."""

    provider: str  # registry key of the password provider that verified the credentials
    user_id: str
    broker_state: str  # the native sign-in handle; "" for a browser sign-in
    next: str  # the landing path the sign-in asked for
    expires_at: int


_parked: dict[str, FirstFactor] = {}


def second_factor_entry() -> Optional[ProviderEntry]:
    """The registered provider that runs the second-factor ceremony, or ``None``."""
    for entry in list_provider_entries():
        if getattr(entry.provider, "supports_webauthn", False):
            return entry
    return None


def requires_second_factor(provider) -> bool:
    """Whether *provider* is a password provider whose password never signs in alone."""
    return bool(getattr(provider, "supports_password", False)
                and getattr(provider, "requires_second_factor", False))


def _now(now: Optional[int]) -> int:
    return int(time.time()) if now is None else now


def _gc_locked(now: int) -> None:
    for handle in [h for h, entry in _parked.items() if entry.expires_at < now]:
        _parked.pop(handle, None)


def park(handle: str, first_factor: FirstFactor, *, now: Optional[int] = None) -> bool:
    """Hold *first_factor* under the ceremony *handle*; ``False`` when the store is full."""
    with _lock:
        _gc_locked(_now(now))
        if len(_parked) >= _MAX_ENTRIES:
            return False
        _parked[handle] = first_factor
        return True


def take(handle: str, *, now: Optional[int] = None) -> Optional[FirstFactor]:
    """The first factor parked under *handle*, removed so it serves one attempt; ``None`` when
    unknown, already taken or expired."""
    now = _now(now)
    with _lock:
        _gc_locked(now)
        entry = _parked.pop(handle, None) if handle else None
    if entry is None or entry.expires_at < now:
        return None
    return entry


def _reset_for_tests() -> None:
    with _lock:
        _parked.clear()
