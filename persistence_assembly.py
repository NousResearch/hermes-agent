"""The one door from application code to persistence.

``profile_scope`` resolves the profile a caller works on; ``open_persistence(scope)`` returns a handle on that profile's
process-shared store; ``open_persistence_reader`` returns an owned read-only handle over one target that never creates,
migrates or repairs a store. A handle's repositories act on its profile only and no verb takes a scope. Opening a
handle reads no configuration and touches no file: the provider is read and the backend assembled on the handle's first
use. Every handle releases its reference on ``close``; the last release of a profile's shared backend releases its
store. ``storage_health``, ``store_exists`` and ``store_location`` answer for a profile without opening its store; ``live_stores`` lends a handle on
every store the process holds open. ``open_store_admin``
and ``open_profile_repair`` open the physical admin capability, or answer ``AdminUnsupported`` on a backend without it.
Only this module names a backend package: callers branch on ``capabilities``, never on a provider name.
"""

from __future__ import annotations

import inspect
import logging
import queue
import re
import sys
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

from persistence import ProfileScope, StorageHealth
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported, ProfileRepairAdmin, StoreAdmin
from persistence.core.backend import PersistenceStore
from persistence.core.context import _canonical_dir

__all__ = [
    "Persistence",
    "close_all_stores",
    "close_stores_under",
    "close_when_collected",
    "configured_provider",
    "ensure_collected_reaper",
    "live_stores",
    "open_long_read",
    "open_persistence",
    "open_persistence_reader",
    "open_profile_repair",
    "open_store_admin",
    "profile_scope",
    "storage_health",
    "store_exists",
    "store_home_key",
    "store_location",
    "store_owner_name",
    "store_schema_version",
    "transcript_write_patience_s",
]

_KNOWN_PROVIDERS = ("sqlite", "sqlite-v2")
# The sqlite-v2 provider's store registry, when this process loaded the provider: a process that never opened a
# sqlite-v2 store holds none, and the shutdown and profile-delete sweeps need not import the package to learn it.
_V2_REGISTRY = "persistence.sqlite_v2._registry"


def store_schema_version() -> int | None:
    """Return the active store backend's integer schema version, or None if unavailable: the version of the provider
    the current home configures (``configured_provider``), so a sqlite-v2 profile answers sqlite-v2's."""
    from hermes_constants import get_hermes_home

    if configured_provider(get_hermes_home()) == "sqlite-v2":
        from persistence.sqlite_v2._ddl import SCHEMA_VERSION as V2_SCHEMA_VERSION

        return int(V2_SCHEMA_VERSION)
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION

    return int(SCHEMA_VERSION)


def transcript_write_patience_s() -> float:
    """The store's own transcript-writer lock patience, in seconds: the longest legitimate
    server-side answer time for a persisted write.

    Application code issuing a request whose server-side handling includes such a write
    must derive its reply deadline from this value, never hardcode one, or the client
    deadline can silently fall below the store's own budget and book a successful commit
    as failed (the #145022 worker-persist signature; see
    ``agent.runtime_session_store._worker_rpc_patience_s``)."""
    from persistence.sqlite._holder import StoreHolder
    return StoreHolder._TRANSCRIPT_WRITE_PATIENCE_S

# The names a handle forwards to its bound store: the storage interface's attributes and the eager open.
_FORWARDED = frozenset(inspect.get_annotations(PersistenceStore)) | {"ready"}

_cache_lock = threading.Lock()
# hermes_home_key -> [shared backend (None until a handle's first use), open handles]
_shared: dict[str, list[Any]] = {}


class Persistence:
    """A caller's handle on one profile's store. ``scope`` and ``read_only`` (True for a reader's handle) are known at
    open; ``capabilities``, ``aio``, ``ready`` and every repository attribute are the bound store's, bound on the
    first access to any of them. ``close`` releases this handle's reference once; any of them read after it raises.
    A name ``PersistenceStore`` does not declare, other than ``ready``, raises ``AttributeError``, open or closed.
    A repository, ``aio`` view or bound method taken before ``close`` belongs to the backend, not to this handle, and
    must not outlive it: the check runs on attribute lookup only. Once the backend's last handle closes, such a view
    refuses too."""

    def __init__(self, scope: ProfileScope, *, read_only: bool, bind: Callable[[], Any], release: Callable[[], None]) -> None:
        self.scope = scope
        self.read_only = read_only
        self._bind = bind
        self._release: Optional[Callable[[], None]] = release
        self._store: Any = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        if name not in _FORWARDED:
            raise AttributeError(name)
        return getattr(self._bound_store(), name)

    def require_open(self) -> None:
        """Raise ``RuntimeError`` once ``close`` has run, as every read through this handle does."""
        if self._release is None:
            raise RuntimeError("persistence handle used after close")

    def _bound_store(self) -> Any:
        """The bound store, bound now if this is the first use; raises after ``close``."""
        with self._lock:
            self.require_open()
            if self._store is None:
                self._store = self._bind()
            return self._store

    def serves_same_store(self, other: Persistence) -> bool:
        """``PersistenceStore.serves_same_store`` between the stores the two handles are bound to."""
        return self._bound_store().serves_same_store(other._bound_store())

    def close(self) -> None:
        with self._lock:
            release, self._release = self._release, None
        if release is not None:
            release()

    def __enter__(self) -> Persistence:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# Store handles whose owner was collected before closing them. A finalizer runs on whatever thread the collector does,
# which can hold a lock the release takes (the handle's, the shared-backend cache's, the registry's, a path's lifecycle
# lock, the read budget's, the WAL guard's), so it only puts the handle here (SimpleQueue.put is safe in a finalizer)
# and the reaper thread closes it, holding no lock.
_collected: queue.SimpleQueue[Any] = queue.SimpleQueue()
_reaper: Optional[threading.Thread] = None
_reaper_lock = threading.Lock()
# Bound at import: a caller that later swaps threading.Thread for a synchronous stand-in (a test fixture) would
# otherwise run the reaper's endless loop on its own thread at its first writable open.
_ReaperThread = threading.Thread


def _reap_collected() -> None:
    """The reaper: close each queued handle as it arrives, logging (never raising) a failed release."""
    while True:
        handle = _collected.get()
        try:
            handle.close()
        except Exception:  # health: allow BLE001 -- a collected handle has no caller to raise to
            logging.getLogger("hermes_state").debug("Releasing a collected store handle failed", exc_info=True)
        del handle  # never pin a released handle while waiting for the next one


def ensure_collected_reaper() -> None:
    """Start the reaper at the first need, or again whenever it isn't running."""
    global _reaper
    with _reaper_lock:
        if _reaper is None or not _reaper.is_alive():
            # health: allow HX012 -- the reaper releases handles on every profile's store and reads no profile state
            _reaper = _ReaperThread(target=_reap_collected, name="sessiondb-reaper", daemon=True)
            _reaper.start()


def close_when_collected(owner: Any, handle: Any) -> weakref.finalize:
    """Have ``handle`` closed once ``owner`` is collected. Never pass a store handle's ``close`` to
    ``weakref.finalize`` itself: it would run on the collector's thread, inside any lock that thread holds."""
    ensure_collected_reaper()
    reference = weakref.finalize(owner, _collected.put, handle)
    reference.atexit = False
    return reference


def profile_scope(profile: Optional[str] = None, *, home: Optional[Path] = None) -> ProfileScope:
    """The scope a target names: an explicit ``home`` first, then a named profile under the default root, then the
    current home. Only a named profile's own home carries its name; any other target is its own root, labelled
    ``default``."""
    from hermes_constants import get_default_hermes_root, get_hermes_home, named_profile_home, profile_name_for_home

    if home is not None:
        target = Path(home)
    elif profile is not None and profile != "default":
        target = get_default_hermes_root() / "profiles" / profile
    elif profile == "default":
        target = get_default_hermes_root()
    else:
        target = get_hermes_home()
    canonical = _canonical_dir(target)  # the scope's own memoised resolve: this runs per watcher tick
    name = profile_name_for_home(canonical)
    if name is not None and name != "default" and (named_profile_home(canonical) or canonical) == canonical:
        return ProfileScope(profile_dir=canonical, name=name, canonical=True)
    return ProfileScope(profile_dir=canonical, name="default", canonical=True)


def store_owner_name(profile_dir: Path) -> Optional[str]:
    """The profile owning the store in ``profile_dir``: ``default`` for the default root, the profile's name for a
    folder directly under ``<root>/profiles`` with a valid profile name, else None. Never raises: a failure logs at
    debug and answers None."""
    try:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root().resolve()
        folder = Path(profile_dir).resolve()
        if folder == root:
            return "default"
        if folder.parent == root / "profiles" and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", folder.name):
            return folder.name
    except Exception:  # health: allow BLE001 -- an underivable owner is None, never a fabricated one
        logging.getLogger("hermes_state").debug("own-profile derivation failed", exc_info=True)
    return None


def _provider_for_home(home: Path) -> str:
    """The configured ``persistence.provider`` for ``home``: the process config for the current home, the target's own
    ``config.yaml`` for another one. An absent section or file means ``sqlite``."""
    from hermes_constants import get_hermes_home, hermes_home_key

    section: Any = None
    if hermes_home_key(home) == hermes_home_key(get_hermes_home()):
        from hermes_cli.config import load_config_readonly

        section = load_config_readonly().get("persistence")
    else:
        section = _foreign_persistence_section(home)
    provider = "sqlite"
    if isinstance(section, dict) and section.get("provider"):
        provider = str(section["provider"])
    if provider not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown persistence provider {provider!r} for {home} (known: {', '.join(_KNOWN_PROVIDERS)})"
        )
    return provider


def _foreign_persistence_section(home: Path) -> Any:
    """The ``persistence`` section of another home's own ``config.yaml``; None when it has none or cannot be read."""
    # No ``exists()`` pre-check: the read already raises ``FileNotFoundError`` into the ``except`` below,
    # which means the default provider — one stat instead of two per call on a ~590/min path.
    from utils import load_yaml_file_readonly

    try:
        # mtime-cached: the change watcher calls this several times a second across every served home,
        # and an unchanged profile must not re-parse its YAML each time (#159451).
        loaded = load_yaml_file_readonly(home / "config.yaml")
    except Exception:  # health: allow BLE001 -- an unreadable or missing foreign config means the default
        return None
    return loaded.get("persistence") if isinstance(loaded, dict) else None


def configured_provider(home: Path) -> str:
    """The provider ``home`` configures, for a question that opens no store. Unlike ``_provider_for_home`` it never
    loads the process config, which would create and secure the current home's folders, and it never raises for the
    setting: an unreadable or unknown one answers ``sqlite``."""
    from hermes_constants import get_hermes_home, hermes_home_key

    if hermes_home_key(home) == hermes_home_key(get_hermes_home()):
        from hermes_cli.config import read_raw_config_readonly
        from hermes_cli.config_backend import user_config_ignored
        from hermes_cli.config_env_refs import expand_config_refs
        from hermes_cli.managed_scope import apply_managed_overlay

        user = {} if user_config_ignored() else {"persistence": read_raw_config_readonly().get("persistence")}
        section = apply_managed_overlay(expand_config_refs(user)).get("persistence")
    else:
        section = _foreign_persistence_section(home)
    named = section.get("provider") if isinstance(section, dict) else None
    return str(named) if named in _KNOWN_PROVIDERS else "sqlite"


def _assemble(provider: str, stores: Mapping[str, Path], *, read_only: bool = False,
              read_patience_s: Optional[float] = None, check_drift: bool = False,
              record_init_error: bool = True) -> Any:
    """The one provider branch."""
    if provider == "sqlite":
        from persistence.sqlite import SQLiteBackend

        return SQLiteBackend(stores, read_only=read_only, read_patience_s=read_patience_s, check_drift=check_drift,
                             record_init_error=record_init_error)
    if provider == "sqlite-v2":
        from persistence.sqlite_v2 import SQLiteV2Backend
        from persistence.sqlite_v2.authority import runtime as v2_runtime
        from persistence.sqlite_v2.housekeeping import _portability as v2_portability

        _wire_sqlite_v2_hooks(v2_runtime, v2_portability)
        return SQLiteV2Backend(stores, read_only=read_only, read_patience_s=read_patience_s, check_drift=check_drift,
                               record_init_error=record_init_error)
    raise ValueError(f"unknown persistence provider {provider!r}")


def _wire_sqlite_v2_hooks(v2_runtime: Any, v2_portability: Any) -> None:
    """Install the app-layer profile-ownership and active-project checks on sqlite-v2 without importing app modules
    inside ``persistence.sqlite_v2``."""
    from persistence import AuthorityRefusal

    def _check_unowned(profile_dir: Path) -> None:
        from gateway.runtime_ownership import canonical_home, held_by_this_process, runtime_lock_held_elsewhere
        from gateway.status import _live_pid_from_record, _read_gateway_lock_record

        home = canonical_home(profile_dir)
        lock_path = home / "gateway.lock"
        if held_by_this_process(home) or not lock_path.exists() or not runtime_lock_held_elsewhere(home):
            return
        record = _read_gateway_lock_record(lock_path)
        owner = _live_pid_from_record(record) if record else None
        raise AuthorityRefusal(
            "ownership_conflict",
            field="runtime_epoch",
            detail=f"profile {home} is owned by {f'pid {owner}' if owner else 'another process'}",
        )

    def _check_active_project(profile_dir: Path, project_id: str) -> bool:
        from hermes_cli.projects_db import is_active_project_id

        return bool(is_active_project_id(profile_dir, project_id))

    v2_runtime.set_ownership_check(_check_unowned)
    v2_portability.set_project_check(_check_active_project)


def _state_db(scope: ProfileScope) -> Path:
    return Path(scope.hermes_home_key) / "state.db"


def _bind_shared(scope: ProfileScope, entry: list[Any]) -> Any:
    with _cache_lock:
        if entry[0] is None:
            entry[0] = _assemble(_provider_for_home(scope.profile_dir), {scope.hermes_home_key: _state_db(scope)})
        backend = entry[0]
    return backend.open(scope)


def _release_shared(key: str, entry: list[Any]) -> None:
    with _cache_lock:
        entry[1] -= 1
        if entry[1] > 0 or _shared.get(key) is not entry:
            return
        del _shared[key]
    if entry[0] is not None:
        entry[0].close()


def open_persistence(scope: ProfileScope, *, eager: bool = False) -> Persistence:
    """A handle on ``scope``'s process-shared store.

    Every handle on one profile shares one backend, whose store is the registry's single writer for that file. The
    first use of a handle reads the configured provider and assembles the profile's backend when no handle did yet,
    raising ``ValueError`` for an unknown provider. With ``eager`` that use and the store's open happen here, so an
    unopenable store raises its typed error at acquisition."""
    key = scope.hermes_home_key
    with _cache_lock:
        entry = _shared.setdefault(key, [None, 0])
        entry[1] += 1
    persistence = Persistence(scope, read_only=False, bind=lambda: _bind_shared(scope, entry),
                              release=lambda: _release_shared(key, entry))
    if eager:
        try:
            persistence.ready()
        except BaseException:
            persistence.close()
            raise
    return persistence


@contextmanager
def open_persistence_reader(target: str | Path, *, patience_s: Optional[float] = None,
                            check_drift: bool = False, record_init_error: bool = True) -> Iterator[Persistence]:
    """An owned, read-only handle over one target, closed on exit or by its ``close``.

    ``target`` is a profile name, a Hermes home directory, or a database file (a ``state.db`` path or any existing
    file). The store must exist: a reader never creates, migrates or repairs it. The handle's first use reads the
    configured provider and assembles its backend; closing the handle closes that backend. ``patience_s`` is how
    long the handle's open and its reads wait for a store another connection holds before raising
    ``StoreContention`` (a verb that sets its own wait reads with that one); None keeps the backend's read wait.
    With ``check_drift`` the handle's connection, when it opens (``ready()`` or the first repository read; fetching a
    repository such as ``reader.sessions`` opens nothing), also runs ``StoreAdmin.schema_drift_reason``'s probe and
    raises ``DeclarativeDrift`` with that reason, so a browse needs no second connection for it. Such a handle also
    reports every open failure to its caller only and leaves the process's last session-store init error alone;
    ``record_init_error=False`` does that alone, without the drift probe."""
    path = target if isinstance(target, Path) and (target.name == "state.db" or target.is_file()) else None
    if isinstance(target, Path):
        scope = profile_scope(home=path.parent if path is not None else target)
    else:
        scope = profile_scope(target)
    store = path.expanduser().resolve(strict=False) if path is not None else _state_db(scope)
    backends: list[Any] = []

    def bind() -> Any:
        backend = _assemble(_provider_for_home(scope.profile_dir), {scope.hermes_home_key: store}, read_only=True,
                            read_patience_s=patience_s, check_drift=check_drift,
                            record_init_error=record_init_error)
        backends.append(backend)
        return backend.open(scope)

    def release() -> None:
        for backend in backends:
            backend.close()

    with Persistence(scope, read_only=True, bind=bind, release=release) as handle:
        yield handle


@contextmanager
def open_long_read(db: Any, *, patience_s: Optional[float] = None) -> Iterator[Any]:
    """A handle for one long read of ``db``'s store that leaves the store's writer free: a side read-only handle on
    the store's file, or ``db`` itself when one is not safe or cannot open.

    ``db`` is yielded when it is not a writable ``Persistence``, its store has no file yet or is not a SQLite store, or
    the provider's ``long_read.side_reader`` (``persistence.sqlite`` or ``persistence.sqlite_v2``) yields no reader (not WAL, no free side-reader slot or descriptors,
    or the open failed). A closed ``db`` raises ``RuntimeError`` as its own reads do. A failed open is logged at debug
    and is never recorded as the store's init error. ``patience_s`` is the side reader's lock wait (see
    ``open_persistence_reader``). The side reader closes when the block exits."""
    path = store_location(db.scope) if isinstance(db, Persistence) and not db.read_only else None
    if path is not None:
        db.require_open()
    if path is None or not path.is_file():
        yield db
        return
    try:
        provider = _provider_for_home(db.scope.profile_dir)
    except (OSError, ValueError):
        yield db
        return
    if provider == "sqlite":
        from persistence.sqlite.long_read import side_reader
    elif provider == "sqlite-v2":
        from persistence.sqlite_v2.long_read import side_reader
    else:
        yield db
        return

    with side_reader(
        path,
        lambda: open_persistence_reader(path, patience_s=patience_s, record_init_error=False),
        lambda r: r._bound_store(),
    ) as reader:
        yield db if reader is None else reader


def _admin_door(provider: str, stores: Mapping[str, Path], read_only: bool, open_admin: Callable[[Any], Any]) -> Any:
    """``provider``'s admin handle through ``open_admin``, or ``AdminUnsupported`` without the capability."""
    backend = _assemble(provider, stores, read_only=read_only)
    if not backend.capabilities.physical_admin:
        backend.close()
        return AdminUnsupported(PHYSICAL_ADMIN, provider)
    return open_admin(backend)


def open_store_admin(target: ProfileScope | Path, *, read_only: bool = True,
                     provider: Optional[str] = None) -> StoreAdmin | AdminUnsupported:
    """An admin handle bound to ``target``, a profile's store or one database file with no live store behind it;
    ``AdminUnsupported`` when the backend has no physical admin capability. A profile's store uses that profile's
    configured provider. A file target reads no configuration of the folder it lies in: it uses ``provider`` when the
    caller passes one, else the provider configured for the current home; an unknown provider raises ``ValueError``."""
    if isinstance(target, ProfileScope):
        scope, path = target, _state_db(target)
        provider = _provider_for_home(scope.profile_dir)
    else:
        from hermes_constants import get_hermes_home

        path = Path(target).expanduser().resolve(strict=False)
        scope = profile_scope(home=path.parent)
        if provider is None:
            provider = _provider_for_home(get_hermes_home())
    return _admin_door(provider, {scope.hermes_home_key: path}, read_only,
                       lambda backend: backend.open_store_admin(target, read_only=read_only))


def open_profile_repair(scope: ProfileScope, *, read_only: bool) -> ProfileRepairAdmin | AdminUnsupported:
    """The crossed-profile repair handle bound to ``scope``'s store; ``AdminUnsupported`` when the configured backend
    has no physical admin capability."""
    return _admin_door(_provider_for_home(scope.profile_dir), {scope.hermes_home_key: _state_db(scope)}, read_only,
                       lambda backend: backend.open_profile_repair(scope, read_only=read_only))


def store_home_key(store: Any) -> Optional[str]:
    """Which profile's store *store* (a Persistence handle or SessionDB) writes, or None."""
    if isinstance(store, Persistence):
        return store.scope.hermes_home_key
    path = getattr(store, "db_path", None)
    if path is None:
        return None
    from hermes_constants import hermes_home_key

    return hermes_home_key(Path(path).parent)


def store_location(scope: ProfileScope) -> Optional[Path]:
    """The file that holds ``scope``'s store under the configured provider, or ``None`` for a provider without one."""
    return _state_db(scope)


def storage_health(scope: ProfileScope) -> StorageHealth:
    """The health latch and readiness probe of ``scope``'s store under its configured provider, answered without
    opening it or loading the process config. A provider that cannot be read (an unreadable or unknown setting)
    answers through the default one."""
    if configured_provider(scope.profile_dir) == "sqlite-v2":
        from persistence.sqlite_v2._registry import V2StorageHealth

        return V2StorageHealth(_state_db(scope))
    from persistence.sqlite.services import SQLiteStorageHealth

    return SQLiteStorageHealth(_state_db(scope))


def store_exists(scope: ProfileScope) -> bool:
    """Whether ``scope`` has a store yet, answered without opening, creating or migrating it. Background tickers ask
    this for every served profile, so it is not the readiness probe's read: one connection per question per profile."""
    return storage_health(scope).initialized()


@contextmanager
def live_stores() -> Iterator[list[Persistence]]:
    """A handle on every store this process holds open, for in-process maintenance such as the deferred search-index
    retry. Each store stays open for the block even when its last owner releases it meanwhile; a handle acts on the
    store as it is held and never opens it again. The handles close when the block exits."""
    from persistence.sqlite import SQLiteBackend, _registry

    v2_registry = sys.modules.get(_V2_REGISTRY)
    with _registry.borrow_live_shared_session_dbs() as holders, (
            v2_registry.borrow_live() if v2_registry is not None else _no_holders()) as v2_holders:
        handles = []
        lent: list[tuple[Any, Any]] = [(holder, SQLiteBackend) for holder in holders]
        if v2_holders:
            from persistence.sqlite_v2 import SQLiteV2Backend

            lent += [(holder, SQLiteV2Backend) for holder in v2_holders]
        for holder, backend_cls in lent:
            scope = profile_scope(home=Path(holder.db_path).parent)
            backend = backend_cls.lending(scope.hermes_home_key, holder)
            handles.append(Persistence(scope, read_only=False, bind=lambda backend=backend, scope=scope: backend.open(scope),
                                       release=backend.close))
        try:
            yield handles
        finally:
            for handle in handles:
                handle.close()


@contextmanager
def _no_holders() -> Iterator[list[Any]]:
    yield []


def close_stores_under(directory: str | Path) -> int:
    """Force-close every store this process holds under ``directory`` (profile delete); returns how many closed. A
    backend that held one acquires it again on its next touch."""
    from persistence.sqlite import _registry

    closed = _registry.close_all_under(directory)
    v2_registry = sys.modules.get(_V2_REGISTRY)
    if v2_registry is not None:
        closed += v2_registry.close_all_under(directory)
    return closed


def close_all_stores() -> int:
    """Close every store this process holds, regardless of references (gateway shutdown); returns how many closed."""
    from persistence.sqlite import _registry

    closed = _registry.close_all()
    v2_registry = sys.modules.get(_V2_REGISTRY)
    if v2_registry is not None:
        closed += v2_registry.close_all()
    return closed
