"""The pooled logins of one plugin provider, as the package that published it reads and changes them.

``hermes_cli.plugin_sdk.owned_logins`` decides who may open one. A row this profile only inherits from the
default profile is listed and never changed: the default profile owns it, and saving it here would leave two
stores rotating one grant.

Each row saved here names its package, so a later package that takes over the provider's name does not see it, and its
client never runs on it (``credential_pool_selection.rows_for_publisher``). A row saved by other means, or before rows
named one, names none: the profile that holds it lists it, and a profile that inherits it does so only for a bundled
or reviewed package.
"""

import logging
import time
import uuid
from collections.abc import Callable

from agent.credential_persistence import _is_secret_payload_key
from agent.credential_pool.entries import (
    AUTH_TYPE_OAUTH,
    EXPLICIT_SIGN_OUT,
    STATUS_DEAD,
    PooledCredential,
    _exhausted_until,
)
from agent.credential_pool.logins import SOURCE_PREFIX, LoginState
from agent.credential_pool.pool import CredentialPool
from agent.credential_pool.providers import get_pool_strategy
from agent.credential_pool.seeding import load_pool
from agent.credential_pool_model_cooldowns import model_cooldown_until
from agent.credential_pool_selection import PUBLISHED_BY, eligible_pool_entries, pick_pool_entry, sole_credential
from hermes_sdk.models import OwnedLogin

logger = logging.getLogger(__name__)

# The operations that take no auth-store lock.
READS = frozenset({"open", "open_external", "logins", "find_reference", "current", "reference"})
CHANGE_IN_REFRESH = ("refresh_credential cannot change logins: Hermes holds the login store until it has saved the "
                     "refreshed login. If that login is dead, raise AuthError with relogin_required=True and Hermes "
                     "signs it out. Make any other change outside refresh_credential")

# The row key `hermes auth logout --sub` matches by default (``OAuthPKCEConfig.subject_extra_keys``).
_SUBJECT = "sub"


class OwnedLoginPool:
    """The rows *package* has for an OAuth provider. *reviewed* tells whether its install may also read inherited
    rows that name no package. *subject_extra_keys* also name the account on rows saved before ``add``."""

    default_kind = "loopback_pkce"

    def __init__(self, provider: str, package: str, reviewed: Callable[[], bool],
                 subject_extra_keys: tuple[str, ...] = ()) -> None:
        if secret := [key for key in subject_extra_keys if _is_secret_payload_key(key)]:
            raise ValueError(f"{', '.join(secret)} may hold a token, not an account ID")
        self.provider = provider
        self._package = package
        self._reviewed = reviewed
        self._subject_keys = tuple(dict.fromkeys((_SUBJECT, *subject_extra_keys)))

    def _owns(self, pool: CredentialPool, entry: PooledCredential) -> bool:
        package = entry.extra.get(PUBLISHED_BY)
        if package:
            return package == self._package
        return entry.id not in pool.inherited_ids() or self._reviewed()

    def _rows(self, pool: CredentialPool) -> list[PooledCredential]:
        return [entry for entry in pool.entries() if self._owns(pool, entry)]

    def _subjects(self, entry: PooledCredential) -> list[str]:
        return [str(value) for key in self._subject_keys if (value := entry.extra.get(key))]

    def operations(self) -> dict[str, Callable[..., object]]:
        return {"open": lambda: None, "logins": self.logins, "add": self.add, "remove": self.remove,
                "find_reference": self.find_reference, "sign_out": self.sign_out, "reinstate": self.reinstate}

    def logins(self) -> tuple[OwnedLogin, ...]:
        pool = load_pool(self.provider)
        ready = eligible_pool_entries(pool.candidates())
        current = pick_pool_entry(ready, get_pool_strategy(self.provider)).id if ready else None
        return tuple(self._view(pool, entry, current) for entry in self._rows(pool))

    def add(self, reference: str, *, label: str, kind: str = "", login_dir: str = "", priority: int | None = None,
            refresh_token: str = "", expires_at: float | None = None, subject: str = "") -> OwnedLogin:
        from hermes_cli.auth import _auth_store_lock

        if not reference.strip():
            raise ValueError("A login needs a reference")
        self._check_fields(login_dir=login_dir, refresh_token=refresh_token, expires_at=expires_at)
        extra = {key: value for key, value in (
            ("login_dir", login_dir), (_SUBJECT, subject), (PUBLISHED_BY, self._package)) if value}
        entry = PooledCredential(
            provider=self.provider, id=uuid.uuid4().hex[:6], label=label, auth_type=AUTH_TYPE_OAUTH, priority=0,
            source=SOURCE_PREFIX + (kind or self.default_kind), access_token=reference,
            refresh_token=refresh_token or None, base_url=self._base_url(),
            expires_at_ms=None if expires_at is None else int(expires_at * 1000), extra=extra)
        with _auth_store_lock():  # two sign-ins of one account at once still leave one row
            pool = load_pool(self.provider)
            if pool.inherited_ids():
                pool = CredentialPool(self.provider, [])  # save this row alone, never a copy of the lent ones
            replaced = self._replaced_by(pool, subject)
            entry = pool.add_entry(entry)
            dropped = [self._drop(pool, old.id) for old in replaced]
            place = priority if priority is not None else replaced[0].priority if replaced else None
            if place is not None:
                pool.move_entry(entry.id, place)
        for old in dropped:  # not under the store lock: a package's removal hook may wait for another thread's save
            self._release(old)
        return next(login for login in self.logins() if login.id == entry.id)

    def remove(self, login_id: str) -> bool:
        pool = self._pool_owning(login_id)
        removed = self._drop(pool, login_id) if pool is not None else None
        self._release(removed)
        return removed is not None

    def find_reference(self, reference: str) -> OwnedLogin | None:
        rows = self._rows(load_pool(self.provider))
        match = next((e.id for e in rows if reference and e.access_token == reference), None)
        return next((login for login in self.logins() if login.id == match), None)

    def sign_out(self, login_id: str, message: str) -> bool:
        from hermes_cli.auth import _auth_store_lock

        with _auth_store_lock():  # read after a refresh under way saved its pair, or that newer pair voids the sign-out
            pool = self._pool_owning(login_id)
            if pool is None:
                return False
            # This is an administrative change, not a retry that consumes the next login's turn.
            entry = pool._find(lambda row: row.id == login_id)
            if entry is None:
                return False
            if entry.last_status != STATUS_DEAD:  # a grant that already failed keeps that verdict
                pool._mark_exhausted(entry, 401, {"reason": "invalid_token", "message": message},
                                     failure_reason=EXPLICIT_SIGN_OUT)
            return True

    def reinstate(self, login_id: str) -> bool:
        pool = self._pool_owning(login_id)
        return pool is not None and pool.reset_status(login_id) is not None

    def _check_fields(self, *, login_dir: str, refresh_token: str, expires_at: float | None) -> None:
        if login_dir:
            raise ValueError("Only a login an external CLI keeps has a login_dir")

    def _base_url(self) -> str | None:
        return None

    def _replaced_by(self, pool: CredentialPool, subject: str) -> list[PooledCredential]:
        return [e for e in self._rows(pool) if subject and subject in self._subjects(e)]

    def _pool_owning(self, login_id: str) -> CredentialPool | None:
        """The pool, when this profile has a login of its own with that ID, and it is the package's."""
        pool = load_pool(self.provider)
        own = {entry.id for entry in self._rows(pool)} - pool.inherited_ids()
        return pool if login_id in own else None

    @staticmethod
    def _drop(pool: CredentialPool, login_id: str) -> PooledCredential | None:
        index = next((i for i, e in enumerate(pool.entries(), start=1) if e.id == login_id), 0)
        return pool.remove_index(index)

    def _release(self, removed: PooledCredential | None) -> None:
        """Clean up what seeded the *removed* row, as ``hermes auth remove`` does, so no later load brings it back."""
        from hermes_cli.auth_commands import release_removed_source

        if removed is not None:
            for line in release_removed_source(self.provider, removed):
                logger.info("%s: %s", self.provider, line)

    def _view(self, pool: CredentialPool, entry: PooledCredential, current: str | None) -> OwnedLogin:
        now = time.time()
        account = _exhausted_until(entry, sole_credential=sole_credential(pool.candidates())) or 0.0
        until = max(account, model_cooldown_until(entry, None) or 0.0)
        state: LoginState
        if entry.last_status == STATUS_DEAD:
            state = "signed_out"
        elif until > now:
            state = "rate_limited"
        else:
            state = "active" if entry.id == current else "ready"
        benched = state == "rate_limited"
        return OwnedLogin(
            id=entry.id, label=entry.label, kind=entry.source.removeprefix(SOURCE_PREFIX), state=state,
            reset_at=until if benched else None, login_dir=str(entry.extra.get("login_dir") or ""),
            subject=next(iter(self._subjects(entry)), ""), inherited=entry.id in pool.inherited_ids(),
            limit_bench=benched and account > now and entry.last_error_code == 429)


class ExternalLoginPool(OwnedLoginPool):
    """The rows of an ``external_process`` provider, whose reference only names a login its CLI keeps."""

    default_kind = "cli"

    def operations(self) -> dict[str, Callable[..., object]]:
        return {**super().operations(), "open_external": lambda: None, "current": self.current,
                "reference": self.reference, "record_login_dir": self.record_login_dir}

    def current(self) -> tuple[OwnedLogin, str] | None:
        from agent.credential_pool_plugin import external_process_login

        picked = external_process_login(self.provider, mode="choose", refuse=False)
        if picked is None or not self._owns(picked.pool, picked.entry) or not self._names_cli_login(picked.entry):
            return None
        return self._view(picked.pool, picked.entry, picked.entry.id), picked.api_key.strip()

    def reference(self, login_id: str) -> str | None:
        return next((e.access_token for e in self._rows(load_pool(self.provider))
                     if e.id == login_id and self._names_cli_login(e)), None)

    def record_login_dir(self, login_id: str, login_dir: str) -> bool:
        pool = self._pool_owning(login_id)
        return pool is not None and pool.set_extra(login_id, login_dir=login_dir) is not None

    @staticmethod
    def _names_cli_login(entry: PooledCredential) -> bool:
        """Whether the row holds a reference, not the token or key of an HTTP provider that had this name before."""
        scheme = (entry.base_url or "").partition("://")[0].lower()
        return not entry.refresh_token and scheme not in ("", "http", "https")

    def _check_fields(self, *, login_dir: str, refresh_token: str, expires_at: float | None) -> None:
        if refresh_token or expires_at is not None:
            raise ValueError("An external CLI refreshes its own logins: leave out refresh_token and expires_at")

    def _base_url(self) -> str | None:
        return f"process://{self.provider}"

    def _replaced_by(self, pool: CredentialPool, subject: str) -> list[PooledCredential]:
        return []
