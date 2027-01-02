"""The logins of an ``external_process`` provider, as rows of the profile's credential pool.

An agent CLI keeps each login itself; a pool row only names one (a token, or the CLI's config folder),
as the provider's ``auth_handler`` stored it. ``ExternalLogins`` is how that plugin and the gateway's
account screens read and change those rows. Hermes keeps the pool, its rotation and its storage, and a
handle serves one registered external-process provider, never another provider's credentials.
"""

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent.credential_pool.entries import AUTH_TYPE_OAUTH, STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential
from agent.credential_pool.pool import CredentialPool
from agent.credential_pool.seeding import load_pool
from hermes_cli.auth_plugin_providers import pool_is_per_profile
from hermes_constants import get_hermes_home

LoginState = Literal["active", "ready", "rate_limited", "signed_out"]
"""Whether a pooled login is in use, ready, rate limited or signed out."""
SOURCE_PREFIX = "manual:"


@dataclass(frozen=True, slots=True)
class ExternalLogin:
    """Account metadata only. The login reference stays in the pool."""

    id: str
    label: str
    kind: str
    state: LoginState
    reset_at: float | None
    login_dir: str


def _view(entry: PooledCredential, current_id: str | None, now: float) -> ExternalLogin:
    reset = float(entry.last_error_reset_at or 0)
    state: LoginState
    if entry.last_status == STATUS_DEAD:
        state = "signed_out"
    elif entry.last_status == STATUS_EXHAUSTED and reset > now:
        state = "rate_limited"
    else:
        state = "active" if entry.id == current_id else "ready"
    return ExternalLogin(
        id=entry.id, label=entry.label, kind=entry.source.removeprefix(SOURCE_PREFIX), state=state,
        reset_at=reset if state == "rate_limited" else None,
        login_dir=str((entry.extra or {}).get("login_dir") or ""))


@dataclass(frozen=True, slots=True)
class ExternalLogins:
    """The pooled logins of one registered ``external_process`` provider in the active profile."""

    provider: str
    _home: Path = field(default_factory=get_hermes_home, init=False, repr=False)

    def __post_init__(self) -> None:
        if not pool_is_per_profile(self.provider):
            raise ValueError(f"{self.provider!r} is not a registered external-process provider")

    def _pool(self) -> CredentialPool:
        if get_hermes_home() != self._home or not pool_is_per_profile(self.provider):
            raise RuntimeError("The active profile or provider changed; reopen its logins")
        return load_pool(self.provider)

    def logins(self) -> tuple[ExternalLogin, ...]:
        """Every pooled login with its current state, without those saved by another plugin package."""
        pool = self._pool()
        current = pool.peek()
        now = time.time()
        return tuple(_view(entry, current.id if current else None, now) for entry in pool.candidates())

    def find(self, login_id: str) -> ExternalLogin | None:
        """Return the login with this ID, or `None`."""
        return next((login for login in self.logins() if login.id == login_id), None)

    def add(self, reference: str, *, label: str, kind: str, login_dir: str = "",
            priority: int | None = None) -> ExternalLogin:
        """Add a login the CLI already holds. `priority` sets its place in the rotation."""
        pool = self._pool()
        entry = pool.add_entry(PooledCredential(
            provider=self.provider, id=uuid.uuid4().hex[:6], label=label, auth_type=AUTH_TYPE_OAUTH, priority=0,
            source=SOURCE_PREFIX + kind, access_token=reference, base_url=f"process://{self.provider}",
            extra={"login_dir": login_dir} if login_dir else {}))
        if priority is not None:
            entry = pool.move_entry(entry.id, priority) or entry
        current = pool.peek()
        return _view(entry, current.id if current else None, time.time())

    def sign_out(self, login_id: str, message: str) -> None:
        """Take a login out of rotation until it is reinstated, as a request on a signed-out login does."""
        if not login_id.strip():
            raise ValueError("Signing out requires a login ID")
        self._pool().mark_exhausted_and_rotate(
            status_code=401, credential_id=login_id, error_context={"reason": "invalid_token", "message": message})

    def reinstate(self, login_id: str) -> bool:
        """Return a login to rotation. `False` when the ID is unknown."""
        return self._pool().reset_status(login_id) is not None

    def record_login_dir(self, login_id: str, login_dir: str) -> bool:
        """Save the CLI's config folder for a login. `False` when the ID is unknown."""
        return self._pool().set_extra(login_id, login_dir=login_dir) is not None
