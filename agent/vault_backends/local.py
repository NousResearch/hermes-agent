"""Local Fernet vault as a login backend (the always-on default)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Generator, Optional

from agent.vault_backends.base import LoginBackend
from agent.vault_store import VaultError, VaultItemMeta

# Inside ``fill_context``: the one locked read of the vault that this fill checks and resolves from.
_SNAPSHOT: ContextVar[Optional[dict[str, tuple[VaultItemMeta, dict[str, Any]]]]] = ContextVar(
    "local_vault_fill_snapshot", default=None)


def _store():
    # Late import: tests and callers patch ``agent.vault_store.get_vault_store``; binding it here
    # at call time keeps that facade name the single seam.
    from agent.vault_store import get_vault_store
    return get_vault_store()


class LocalLoginBackend(LoginBackend):
    name = "local"
    display_name = "Hermes vault"
    prefix = "vault_"

    @contextmanager
    def fill_context(self) -> Generator[None]:
        """Freeze the vault for one fill: the in-context origin re-check (``snapshot_refusal``) and every
        secret resolved inside read the same locked snapshot, so an item edited mid-fill (origin and
        password changed under the same id) can never put the new site's secret on the checked page.
        The store lock is not held across the fill; a concurrent edit lands and the next fill sees it."""
        token = _SNAPSHOT.set(_store().snapshot())
        try:
            yield
        finally:
            _SNAPSHOT.reset(token)

    def list_items(self) -> list[VaultItemMeta]:
        return _store().list_items()

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        snapshot = _SNAPSHOT.get()
        if snapshot is None:
            return _store().get_meta(handle)
        entry = snapshot.get(handle)
        return entry[0] if entry else None

    def _secret(self, handle: str) -> dict[str, Any]:
        snapshot = _SNAPSHOT.get()
        if snapshot is None:
            return _store().resolve_secret(handle)
        entry = snapshot.get(handle)
        if entry is None:
            raise VaultError(f"no vault item with id {handle!r}")
        return dict(entry[1])

    def resolve_password(self, handle: str) -> str:
        return str(self._secret(handle).get("password") or "")

    def resolve_otp(self, handle: str) -> Optional[str]:
        from agent.vault_store import totp_now
        seed = str(self._secret(handle).get("otp_secret") or "")
        return totp_now(seed) if seed else None

    def resolve_secret(self, handle: str) -> dict[str, str]:
        return {k: str(v) for k, v in self._secret(handle).items()}
