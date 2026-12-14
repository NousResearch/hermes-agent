"""Scope-bound secret storage for environment keys and provider auth records.

An agent's own keys take precedence over its owner's keys, then tenant-wide
keys. The owner is the agent's owner, not necessarily the current actor.
Provider auth records belong to the agent only. There is no participant level.
"""

from __future__ import annotations

import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

SECRET_STORE_ENV = "HERMES_SECRET_STORE"
LEVELS = frozenset({"agent", "owner", "tenant"})


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    return value


def thaw_secret(value):
    """Return a detached, JSON-compatible copy of a snapshot record."""
    if isinstance(value, Mapping):
        return {k: thaw_secret(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return list(map(thaw_secret, value))
    return value


@dataclass(frozen=True)
class SecretSnapshot:
    version: int
    env: Mapping[str, str] = field(repr=False)
    auth: Mapping[str, Any] = field(repr=False)

    def __post_init__(self):
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        object.__setattr__(self, "auth", _freeze(self.auth))


class SecretSnapshotCell:
    """One immutable reference. An opt-in observer follows the provider's actual home cell."""

    _reads: ContextVar[list | None] = ContextVar("secret_cell_reads", default=None)

    def __init__(self):
        self.lock = threading.Lock()
        self._current = SecretSnapshot(0, {}, {})
        self._listeners = weakref.WeakSet()

    @classmethod
    def observe(cls, provider, home, listener):
        """Subscribe during selection, without exposing a provider's internal home index."""
        reads = []
        token = cls._reads.set(reads)
        try:
            snapshot = provider.current_snapshot(home)
        finally:
            cls._reads.reset(token)
        # The provider can consult several cells. Follow only the exact image it returned.
        for cell, value in reversed(reads):
            if value is snapshot:
                with cell.lock:
                    cell._listeners.add(listener)
                    return cell._current  # includes a refresh racing the subscription
        return snapshot

    @property
    def current(self):
        snapshot = self._current
        if (reads := self._reads.get()) is not None:
            reads.append((self, snapshot))
        return snapshot

    def install(self, snapshot: SecretSnapshot) -> bool:
        with self.lock:
            if self._current.version >= snapshot.version:
                return False
            self._current = snapshot
            listeners = list(self._listeners)
        for listener in listeners:  # compose in the publisher, never under the cell lock
            listener(snapshot)
        return True


class SecretPinRefused(PermissionError):
    """The store cannot serve the current tenant or agent."""


class SecretAdminRefused(PermissionError):
    """The bound scope may not administer this agent's credentials."""


class SecretLevelRefused(PermissionError):
    """The level is valid but this backend does not store it."""


class SecretWriteFailed(OSError):
    """A backend write failed. The underlying error may contain plaintext."""


def write_failure(operation: str, key: str) -> SecretWriteFailed:
    """Build a replacement error from the operation and key alone."""
    return SecretWriteFailed(f"the credential write failed: {operation} {key!r}")


class SecretStore(ABC):
    """Read the scope from ``hermes_scope.current_scope()`` on every call.

    Refuse an unsupported pin before reading, and require ``can_administer``
    before any write. A refusal must not reveal whether the key exists.
    Writes take their target identity from the scope, never from caller IDs.
    Reject unknown levels with ValueError and unsupported ones with
    SecretLevelRefused rather than silently writing at a different level.

    Never log values or include them in errors. Replace writer exceptions
    with ``write_failure`` outside the handler and clear value and record
    bindings: error reporters may capture chains and traceback locals.
    """

    @abstractmethod
    def get(self, name: str) -> str | None:
        """Return the resolved value, or None if the name is not visible."""

    @abstractmethod
    def names(self) -> list[str]:
        """List the visible names across all levels, sorted and unique."""

    @abstractmethod
    def set(self, name: str, value: str, *, level: str) -> None:
        """Create or replace a key at the given ownership level."""

    @abstractmethod
    def delete(self, name: str, *, level: str) -> bool:
        """Return True if the key existed and was removed at this level.

        A wider level may still resolve it. A read-only source at the same
        level that continues to supply the key makes the result False.
        """

    @abstractmethod
    def get_auth(self, provider: str) -> dict[str, Any] | None:
        """Return this agent's provider record, or None if absent."""

    @abstractmethod
    def set_auth(self, provider: str, record: dict[str, Any]) -> None:
        """Replace this agent's record without changing the active provider."""


class SecretStoreProvider(ABC):
    """A backend registered by a secret store plugin or supplied locally."""

    files_backed: bool = False
    levels: frozenset[str] = frozenset({"agent"})

    @property
    @abstractmethod
    def name(self) -> str:
        """Short provider identifier."""

    def is_available(self) -> bool:
        """Check local prerequisites without making network calls."""
        return True

    @abstractmethod
    def open(self, home: Any = None) -> SecretStore:
        """Open a store. Only file-backed providers need a profile home."""

    @abstractmethod
    def assert_isolating(self) -> None:
        """Raise unless storage isolates tenants and agents from each other.

        Callers must check this before opening a store. Hosted providers
        must also verify encryption and refuse roles that bypass isolation.
        """

    def bootstrap_env_names(self) -> frozenset[str]:
        return frozenset()

    def bootstrap_auth_records(self) -> frozenset[str]:
        return frozenset()

    def deployment_env_names(self) -> frozenset[str]:
        return frozenset()

    def supports_file_tooling(self) -> bool:
        return self.files_backed

    def boot(self, home: Any) -> None:
        """Initialize the process view for this home. Must be idempotent."""

    def current_snapshot(self, home: Any) -> SecretSnapshot:
        raise NotImplementedError("No process-wide secret view")

    def env_view(self, home: Any) -> dict[str, str]:
        return dict(self.current_snapshot(home).env)

    def auth_view(self, home: Any) -> dict[str, dict[str, Any]]:
        return thaw_secret(self.current_snapshot(home).auth)

    def write_view(self, home: Any, *, env_set: dict[str, str] | None = None,
                   env_unset: tuple[str, ...] = (), auth: dict[str, Any] | None = None) -> None:
        """Apply a delta atomically. None deletes an auth record."""
        raise NotImplementedError("No process-wide secret writer")

    def view_version(self, home: Any) -> str:
        return str(self.current_snapshot(home).version)

    def doctor_warnings(self, home: Any) -> tuple:
        return ()

    def describe(self, home: Any) -> str:
        return f"secret store {self.name!r}"


def resolve_secret_store(name: str) -> SecretStoreProvider:
    """Resolve a selected provider. Never fall back to local files on error."""
    if name in ("", "local"):
        from .local import LocalSecretStoreProvider

        return LocalSecretStoreProvider()

    from plugins.secret_store import SecretStoreRefused, load_secret_store

    try:
        provider = load_secret_store(name)
    except SecretStoreRefused as exc:
        raise LookupError(f"secret store {name!r}: {exc}") from exc
    if provider is None:
        raise LookupError(f"secret store {name!r}: no such secret store provider")
    if not provider.is_available():
        raise LookupError(f"secret store {name!r} is not available here")
    return provider
