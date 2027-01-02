"""The assembled sqlite-v2 backend (``persistence.provider: sqlite-v2``).

One ``SQLiteV2Backend`` holds the stores one assembly was built for, each profile's ``hermes_home_key`` mapped to its
``state.db`` path (the store's other two files sit beside it). ``open(scope)`` returns a ``SQLiteV2Store`` handle bound
to that profile: every repository of the handle acts on that store only, through the registry's shared holder for it (a
read-only backend opens its own read-only holder instead and never creates a file), and no verb takes a scope.

The handle carries every ``PersistenceStore`` attribute: ``scope``, ``read_only``, ``capabilities``, ``aio`` and the 22
repositories and facades of :data:`CAPABILITY_ATTRIBUTES`. Each repository module calls ``register_repository`` at
import with a factory that receives the bound handle; the package ``__init__`` imports every module, so a family
registers without touching this file. A module still marked ``__stub__ = True`` registers a stub from
``stub_repository`` whose verbs raise ``NotImplementedError`` until its implementation replaces the module.

SQLite failures cross the repository boundary only as the contract's error family, through ``translated``.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Generator, Literal, Mapping, Optional

from persistence import (
    AwaitableStore, CorruptStoreError, DeclarativeDrift, DeletedWalGeneration, DiskFull, MalformedSchema,
    PermanentStoreError, PersistenceCapabilities, PersistenceError, ProfileScope, SearchIndexCorrupt, StoreContention,
    StoreReplaced, StoreUnavailable, TransientStoreError,
)
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported
from storage_errors import (
    classify_persistence_error, is_disk_full_error, is_fts_scoped_corruption_error, is_sqlite_lock_error,
)
from storage_space import release_reserve
from storage_user_copy import reserve_release_notice

from . import _registry
from ._ddl import StoreFileMissing, StoreKindMismatch
from ._holder import DriftError, StoreFileReplacedError, StoreHolder, WalGenerationLostError

logger = logging.getLogger("hermes_state")

__all__ = [
    "CAPABILITY_ATTRIBUTES", "PROVIDER", "SQLiteV2Backend", "SQLiteV2Store", "last_init_error", "register_admin",
    "register_repository", "stub_repository", "translated",
]

#: The provider name of this backend (``persistence.provider`` and ``AdminUnsupported.backend_kind``).
PROVIDER = "sqlite-v2"

#: The repository attributes a store handle carries, each once its module registers.
CAPABILITY_ATTRIBUTES: tuple[str, ...] = (
    "sessions", "messages", "lineage", "search", "usage", "usage_analytics", "admissions", "runtime", "bindings",
    "coordination", "worker_executions", "maintenance", "state_meta", "profile_identity", "routing", "hosted_rooms",
    "hosted_room_peers", "hosted_room_replicas", "hosted_room_driver", "hosted_room_policy",
    "hosted_room_attachments", "health",
)

# Facts of a per-profile three-file SQLite store; every flag a repository earns by its behaviour starts False and is
# set by that repository's registration. physical_admin is earned by ``register_admin``.
_BASE_CAPABILITIES = PersistenceCapabilities(
    full_text_search=False, substring_search=False, transactional_claims=False, cross_process=True, remote=False,
    reopen_durability=True, authority_fences=False, durable_admissions=False, receipted_writes=False,
    physical_admin=False,
)

RepositoryFactory = Callable[["SQLiteV2Store"], Any]

_REPOSITORY_FACTORIES: dict[str, RepositoryFactory] = {}
_CAPABILITY_OVERRIDES: dict[str, bool] = {}
_ADMIN: dict[str, Callable[..., Any]] = {}


def register_repository(attribute: str, factory: RepositoryFactory,
                        capabilities: Optional[Mapping[str, bool]] = None) -> None:
    """Register the repository assembled as ``attribute`` on every new store handle, with the capability flags its
    behaviour earns. Registering an attribute twice fails."""
    if attribute not in CAPABILITY_ATTRIBUTES:
        raise ValueError(f"unknown capability attribute {attribute!r}")
    if attribute in _REPOSITORY_FACTORIES:
        raise ValueError(f"sqlite-v2 repository {attribute!r} already registered")
    for name in (capabilities or {}):
        if not hasattr(_BASE_CAPABILITIES, name) or name == PHYSICAL_ADMIN:
            raise ValueError(f"unknown capability field {name!r}")
    _REPOSITORY_FACTORIES[attribute] = factory
    _CAPABILITY_OVERRIDES.update(capabilities or {})


def register_admin(store_admin: Callable[..., Any], profile_repair: Callable[..., Any]) -> None:
    """Register the physical admin doors: ``store_admin(path, read_only=...)`` and
    ``profile_repair(path, read_only=...)``; a backend then declares ``physical_admin``."""
    if _ADMIN:
        raise ValueError("sqlite-v2 admin doors already registered")
    _ADMIN["store_admin"] = store_admin
    _ADMIN["profile_repair"] = profile_repair


class _Unimplemented:
    """Base of a stub repository (see ``stub_repository``)."""

    _attribute = ""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def __repr__(self) -> str:
        return f"<sqlite-v2 stub {self._attribute}>"


def stub_repository(attribute: str, protocol: type) -> RepositoryFactory:
    """A factory for a stub of ``protocol``: every public member the protocol declares is a method with that member's
    signature, raising ``TypeError`` for a call the verb's signature refuses and ``NotImplementedError`` otherwise; the
    stub's module carries ``__stub__ = True``."""

    def unimplemented(verb: str) -> Callable[..., Any]:
        member = getattr(protocol, verb, None)

        def verb_stub(self: Any, *args: Any, **kwargs: Any) -> Any:
            if callable(member):
                member(self, *args, **kwargs)       # the protocol's empty body: refuses what its signature refuses
            raise NotImplementedError(f"sqlite-v2 {attribute}.{verb} is not implemented yet")

        verb_stub.__name__ = verb
        return functools.wraps(member)(verb_stub) if callable(member) else verb_stub

    names = {name for name in dir(protocol) if not name.startswith("_")}
    names |= {name for name in inspect.get_annotations(protocol) if not name.startswith("_")}
    namespace: dict[str, Any] = {name: unimplemented(name) for name in sorted(names)}
    namespace["_attribute"] = attribute
    return type(f"Stub{protocol.__name__}", (_Unimplemented,), namespace)


# ------------------------------------------------------------------ errors

_DISK_IO_MARKER = "disk i/o error"
_MALFORMED_SCHEMA_MARKER = "malformed database schema"


def _store_error(exc: sqlite3.Error) -> PersistenceError:
    """The contract error for one SQLite error the store raised."""
    message = str(exc)
    lower = message.lower()
    if is_disk_full_error(exc):
        return DiskFull(message)
    if is_sqlite_lock_error(exc):
        return StoreContention(message)
    if _DISK_IO_MARKER in lower:
        return TransientStoreError(message)
    if is_fts_scoped_corruption_error(exc):
        return SearchIndexCorrupt(message)
    if _MALFORMED_SCHEMA_MARKER in lower:
        return MalformedSchema(message)
    if classify_persistence_error(exc) == "corrupt":
        return CorruptStoreError(message)
    if "unable to open database file" in lower:
        return StoreUnavailable(message)
    return PermanentStoreError(message)


def _contract_error(exc: BaseException) -> Optional[PersistenceError]:
    """The contract error a store failure raises as, or None for an exception that passes through unchanged."""
    if isinstance(exc, WalGenerationLostError):
        return DeletedWalGeneration(str(exc))
    if isinstance(exc, StoreFileReplacedError):
        return StoreReplaced(str(exc))
    if isinstance(exc, DriftError):
        return DeclarativeDrift(str(exc))
    if isinstance(exc, StoreKindMismatch):
        return PermanentStoreError(str(exc))
    if isinstance(exc, StoreFileMissing):
        return StoreUnavailable(str(exc))
    if isinstance(exc, sqlite3.Error):
        return _store_error(exc)
    if isinstance(exc, FileNotFoundError):
        return None                        # a missing named profile, raised unchanged as the current store raises it
    if isinstance(exc, OSError):
        return StoreUnavailable(str(exc))
    return None


class _Translated:
    """``translated()``'s context manager: stateless, so one instance serves every block (nested and concurrent)
    without a generator frame per call."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: object, exc: Optional[BaseException], tb: object) -> Literal[False]:
        if exc is None:
            return False
        error = _contract_error(exc)
        if error is None:
            return False
        # Give back the emergency reserve so the writes after this one (and the log line) have room
        # (main 3fe131678a6, 50e4b5e6342).
        if isinstance(error, DiskFull) and release_reserve():
            logger.warning("%s", reserve_release_notice())
        raise error from exc


_TRANSLATED = _Translated()


def translated() -> _Translated:
    """Raise the store's failures as the contract's error family, chaining the original (``with translated():``)."""
    return _TRANSLATED


_init_error_lock = threading.Lock()
_last_init_error: Optional[BaseException] = None


def last_init_error() -> Optional[BaseException]:
    """The last failure opening a sqlite-v2 store in this process (recorded unless the opener opted out)."""
    with _init_error_lock:
        return _last_init_error


def _record_init_error(exc: BaseException) -> None:
    global _last_init_error
    with _init_error_lock:
        _last_init_error = exc


# ------------------------------------------------------------------ executor

_EXECUTOR_WORKERS = min(32, (os.cpu_count() or 1) + 4)
_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()


def _store_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=_EXECUTOR_WORKERS, thread_name_prefix="hermes-sqlite-v2-store")
        return _executor


# ------------------------------------------------------------------ backend and handle

@contextmanager
def _home_bound(home: Path) -> Generator[None, None, None]:
    """``home`` as the current Hermes home while its store opens, so the open reads that profile's own ``database.*``
    settings, as the current store's does. A folder without a ``config.yaml`` has no settings of its own and is left
    unbound: reading the configuration under a bound home sets that folder up as a Hermes home."""
    from hermes_constants import get_hermes_home, hermes_home_key
    from hermes_scope import push_state

    bind = (home / "config.yaml").is_file() and hermes_home_key(home) != hermes_home_key(get_hermes_home())
    token = push_state(home=str(home)) if bind else None
    try:
        yield
    finally:
        if token is not None:
            token.reset()


class SQLiteV2Backend:
    """Every store one assembly was built for; ``open(scope)`` binds a handle to one of them."""

    def __init__(self, stores: Mapping[str, Path], *, read_only: bool = False, read_patience_s: Optional[float] = None,
                 check_drift: bool = False, record_init_error: bool = True) -> None:
        """``stores`` maps each served ``hermes_home_key`` to its ``state.db`` path. ``read_patience_s`` is the wait of
        each read; None keeps the holder's default. ``check_drift`` makes a read-only holder's open raise
        ``DeclarativeDrift`` for a store missing a declared table. With ``record_init_error`` False a failed open is
        reported to the caller only."""
        self._stores = {key: Path(path) for key, path in stores.items()}
        self.read_only = read_only
        self._read_patience_s = read_patience_s
        self._check_drift = check_drift
        self._record_init_error = record_init_error
        self._budgeted = True
        self.executor = _store_executor()
        self._lock = threading.Lock()
        self._holders: dict[str, StoreHolder] = {}
        self._retired: list[StoreHolder] = []
        self._lent = False
        self._closed = False
        self.capabilities = dataclasses.replace(_BASE_CAPABILITIES, **_CAPABILITY_OVERRIDES,
                                                physical_admin=bool(_ADMIN))

    @classmethod
    def lending(cls, key: str, holder: StoreHolder) -> SQLiteV2Backend:
        """A backend serving the one store ``holder`` holds, through that holder alone; its close releases nothing."""
        backend = cls({key: Path(holder.db_path)})
        backend._holders[key] = holder
        backend._lent = True
        return backend

    def open(self, scope: ProfileScope) -> SQLiteV2Store:
        """A handle bound to ``scope``'s store; opening touches no file. An unserved profile raises ``ValueError``."""
        path = self._stores.get(scope.hermes_home_key)
        if path is None:
            raise ValueError(f"this sqlite-v2 backend holds no store for {scope.profile_dir}")
        self._require_open()
        return SQLiteV2Store(self, scope, path)

    def _require_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("sqlite-v2 backend used after close")

    def _holder(self, key: str, *, held: Optional[StoreHolder] = None) -> StoreHolder:
        """The open holder for one served store, acquired on first touch. ``held`` is the holder the asking handle
        already uses: it keeps it (fenced if its file was replaced) while it is open; a closed one is acquired again."""
        path = self._stores[key]
        with self._lock:
            if self._closed:
                raise RuntimeError("sqlite-v2 backend used after close")
            if self._lent:
                return self._holders[key]
            current = self._holders.get(key)
            if held is not None and not held.closed and (held is current or held in self._retired):
                return held
            if current is not None and not current.closed and (self.read_only or _registry.is_current(current)):
                return current
        try:
            with translated(), _home_bound(path.parent):
                fresh = (StoreHolder(path, read_only=True, read_patience_s=self._read_patience_s,
                                     check_drift=self._check_drift, budgeted=self._budgeted)
                         if self.read_only else _registry.acquire(path))
        except BaseException as exc:
            if self._record_init_error and not self._check_drift:   # a drift probe reports to its caller only
                _record_init_error(exc)
            raise
        with self._lock:
            closed = self._closed
            current = self._holders.get(key)
            if not closed:
                if current is not None and not current.closed:
                    self._retired.append(current)
                self._holders[key] = fresh
                return fresh
        _registry.release_or_close(fresh)
        raise RuntimeError("sqlite-v2 backend used after close")

    def _release_holders(self) -> None:
        with self._lock:
            if self._lent:
                return
            holders = list(self._holders.values()) + self._retired
            self._holders.clear()
            self._retired = []
        for holder in holders:
            _registry.release_or_close(holder)

    def _admin_file(self, target: ProfileScope | Path) -> Path:
        if not isinstance(target, ProfileScope):
            return Path(target)
        path = self._stores.get(target.hermes_home_key)
        if path is None:
            raise ValueError(f"this sqlite-v2 backend holds no store for {target.profile_dir}")
        return path

    def open_store_admin(self, target: ProfileScope | Path, *, read_only: bool = True) -> Any:
        """The registered ``StoreAdmin`` bound to ``target``, or ``AdminUnsupported`` until one registers."""
        door = _ADMIN.get("store_admin")
        if door is None:
            return AdminUnsupported(PHYSICAL_ADMIN, PROVIDER)
        return door(self._admin_file(target), read_only=read_only)

    def open_profile_repair(self, scope: ProfileScope, *, read_only: bool) -> Any:
        """The registered ``ProfileRepairAdmin`` bound to ``scope``'s store, or ``AdminUnsupported``."""
        door = _ADMIN.get("profile_repair")
        if door is None:
            return AdminUnsupported(PHYSICAL_ADMIN, PROVIDER)
        return door(self._admin_file(scope), read_only=read_only)

    def reopen(self) -> None:
        """Drop every held reference; the next touch acquires the store again."""
        self._release_holders()

    def close(self) -> None:
        """Release every holder this backend acquired and refuse further use."""
        with self._lock:
            self._closed = True
        self._release_holders()


class SQLiteV2Store:
    """One store handle bound to one profile: its repositories, capability facts and awaitable view ``aio``."""

    def __init__(self, backend: SQLiteV2Backend, scope: ProfileScope, store_path: Path) -> None:
        self.scope = scope
        self.store_path = store_path
        self.read_only = backend.read_only
        self.read_patience_s = backend._read_patience_s   # the lock wait a reader was opened with; None = default
        self.capabilities = backend.capabilities
        self.executor = backend.executor
        self._backend = backend
        self._held: Optional[StoreHolder] = None
        self.aio = AwaitableStore(self)
        for attribute in CAPABILITY_ATTRIBUTES:
            factory = _REPOSITORY_FACTORIES.get(attribute)
            if factory is not None:
                setattr(self, attribute, factory(self))

    def holder(self) -> StoreHolder:
        """The open holder for this profile's store, acquired on first touch."""
        self._held = self._backend._holder(self.scope.hermes_home_key, held=self._held)
        return self._held

    def leave_read_budget(self) -> None:
        """Open this read-only handle's store outside the process's read budget. Only ``long_read.side_reader`` calls
        it, before the store opens and after its own admission."""
        self._backend._budgeted = False

    def ready(self) -> None:
        """Open the store now, so an unopenable store raises its typed error here instead of on the first verb."""
        self.holder()

    def serves_same_store(self, other: object) -> bool:
        """Whether ``other`` serves the same files and generation as this handle (a reader and a writer on one
        unchanged store do; a handle still on a replaced generation does not)."""
        if not isinstance(other, SQLiteV2Store):
            return False
        mine, theirs = self.holder(), other.holder()
        return mine is theirs or (mine.store_id is not None and mine.generation == theirs.generation)

    def require_open(self) -> None:
        """Raise ``RuntimeError`` once the backend has closed; touches no file."""
        self._backend._require_open()
