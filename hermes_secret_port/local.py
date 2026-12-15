"""Profile-local secret store backed by the existing .env and auth.json writers."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hermes_cli import auth, config, guest_handoff
from hermes_constants import get_hermes_home
from hermes_scope import LOCAL_TENANT, current_scope
from tui_gateway.launch_profile_policy import owner_secret_scope

from .base import (
    LEVELS,
    SecretAdminRefused,
    SecretLevelRefused,
    SecretPinRefused,
    SecretStore,
    SecretStoreProvider,
    write_failure,
)


def _home_key(path: str | Path) -> str:
    # Re-resolve literal paths: a relative home or a symlink can change targets.
    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _require_agent_level(level: str) -> None:
    if level not in LEVELS:
        del level
        raise ValueError("not a secret level; the secret levels are 'agent', 'owner' and 'tenant'")
    if level != "agent":
        del level
        raise SecretLevelRefused("the local secret store holds the agent level only")


def _run_writer(operation: str, key: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Discard the failing writer's exception and frames before raising a clean error."""
    try:
        return fn(*args, **kwargs)
    except Exception:  # health: allow BLE001 -- any writer error can contain plaintext
        del fn, args, kwargs
    # Raising inside the handler would keep the original error as __context__.
    raise write_failure(operation, key) from None


def _merge_own(store: dict[str, Any], provider: str, record: dict[str, Any]) -> None:
    # The usual auth hook falls back to the root profile's guest. Only a
    # replacement of this profile's own guest should start a handoff.
    if provider == "nous":
        guest_handoff.note_replacement(auth._provider_state_in(store, provider), record)
    auth._store_section(store, "providers")[provider] = record


def _write_auth(provider: str, record: dict[str, Any]) -> None:
    store = record_copy = None
    try:
        with auth._auth_store_lock():
            store = auth._load_auth_store()
            record_copy = dict(record)
            _merge_own(store, provider, record_copy)
            auth._save_auth_store(store)
    finally:
        del record, record_copy, store


class LocalSecretStore(SecretStore):
    """One profile, frozen at open and checked against the current scope on use."""

    def __init__(self, home: str | Path) -> None:
        self.home = Path(home).resolve(strict=False)
        self._home_key = os.path.normcase(str(self.home))

    def _pin(self, *, administering: bool = False) -> None:
        scope = current_scope()
        if scope is not None and scope.tenant != LOCAL_TENANT:
            raise SecretPinRefused("a local secret store serves only the local tenant")
        agent = scope.agent if scope is not None else get_hermes_home()
        if _home_key(agent) != self._home_key:
            raise SecretPinRefused("the bound agent is not this secret store's profile")
        if not administering:
            return
        # Writers use the ambient home. A partial bind can change the agent
        # without changing that home, so checking the agent alone is not enough.
        if _home_key(get_hermes_home()) != self._home_key:
            raise SecretPinRefused("the bound home is not this secret store's profile")
        if scope is not None and not scope.can_administer:
            raise SecretAdminRefused("this scope may not administer this agent's credentials")

    def _resolved(self) -> dict[str, str]:
        return owner_secret_scope(self.home)

    def get(self, name: str) -> str | None:
        self._pin()
        return self._resolved().get(name)

    def names(self) -> list[str]:
        self._pin()
        return sorted(self._resolved())

    def set(self, name: str, value: str, *, level: str) -> None:
        try:
            self._pin(administering=True)
            _require_agent_level(level)
            config.require_env_writable(name, "set")
            _run_writer("set", name, config.save_env_value, name, value)
        finally:
            del level, value

    def delete(self, name: str, *, level: str) -> bool:
        try:
            self._pin(administering=True)
            _require_agent_level(level)
            config.require_env_writable(name, "remove")
        finally:
            del level
        had = name in self._resolved()
        _run_writer("delete", name, config.remove_env_value, name)
        return had and name not in self._resolved()

    def get_auth(self, provider: str) -> dict[str, Any] | None:
        self._pin()
        return auth._provider_state_in(auth._load_auth_store(self.home / "auth.json"), provider)

    def set_auth(self, provider: str, record: dict[str, Any]) -> None:
        try:
            self._pin(administering=True)
            _run_writer("set_auth", provider, _write_auth, provider, record)
        finally:
            del record


class LocalSecretStoreProvider(SecretStoreProvider):
    """The local person's profile files hold only agent-level secrets."""

    files_backed = True
    levels = frozenset({"agent"})

    @property
    def name(self) -> str:
        return "local"

    def open(self, home: Any = None) -> LocalSecretStore:
        # A bound home is literal. Expand ~ only at the explicit input boundary.
        return LocalSecretStore(get_hermes_home() if home is None else Path(home).expanduser())

    def assert_isolating(self) -> None:
        """Every local operation checks the profile pin; there is no shared role."""
