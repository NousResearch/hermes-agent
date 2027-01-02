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

A host that decides which store an activity uses installs its ``set_scope_resolver`` once, before anything names a store;
without one nothing here changes. ``profile_scope`` then answers with the resolver's scope, and every open, deferred
first use and later use of a handle, or of a repository, awaitable view or admin handle kept from one, asks it again and
raises ``StoreScopeRefused`` unless it still answers that handle's scope. A scope may have no home folder
(``ProfileScope.local`` is False): it has no file, no physical admin and no local fallback, and while one is current no
door reaches a local store by path. An activity with one opens by path only its own store: a path leading elsewhere, or
a store file that became a link, is refused, at the open and at every later use. One backend per process serves every folderless scope: the installed provider
(``persistence.core.providers``) that ``persistence.provider`` names in the ``config.yaml`` of the launch home the host
pinned (``hermes_constants.pin_process_hermes_home``) before it installed the resolver. The name is read at that moment
only, so no folder, environment variable or pin set later changes it, and it has no default. That provider also answers
health and existence for these scopes. Closing a handle and ``close_all_stores`` never ask, so the host can always release.
"""

from __future__ import annotations

import inspect
import logging
import os
import queue
import re
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

from persistence import CapabilityUnsupported, ProfileScope, StorageHealth, StoreScopeRefused
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported, ProfileRepairAdmin, StoreAdmin
from persistence.core.backend import PersistenceBackend, PersistenceStore
from persistence.core.context import _canonical_dir, canonical_home_key
from persistence.core.providers import BackendFactory, installed_factory
from persistence.core.use_guard import GuardedRepository, guarded_attribute

__all__ = [
    "Persistence",
    "close_all_stores",
    "close_stores_under",
    "close_when_collected",
    "ensure_collected_reaper",
    "live_stores",
    "open_long_read",
    "open_persistence",
    "open_persistence_reader",
    "open_profile_repair",
    "open_store_admin",
    "profile_scope",
    "set_scope_resolver",
    "storage_health",
    "store_exists",
    "store_home_key",
    "store_location",
    "store_owner_name",
    "store_schema_version",
    "transcript_write_patience_s",
]

_KNOWN_PROVIDERS = ("sqlite",)


def store_schema_version() -> int | None:
    """The integer schema version this build gives a ``state.db``; None for an activity without a home folder, whose
    store is an installed provider's and has no such version."""
    if not _resolution.activity_is_local():
        return None
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION

    return int(SCHEMA_VERSION)


def transcript_write_patience_s() -> float:
    """The store's own transcript-writer lock patience, in seconds: the longest legitimate
    server-side answer time for a persisted write.

    Application code issuing a request whose server-side handling includes such a write
    must derive its reply deadline from this value, never hardcode one, or the client
    deadline can silently fall below the store's own budget and book a successful commit
    as failed (the #145022 worker-persist signature; see
    ``agent.runtime_session_store._worker_rpc_patience_s``).

    This is the built-in store's patience. An installed provider declares none, so an activity
    without a home folder gets ``CapabilityUnsupported``, never a deadline too short for its store."""
    if not _resolution.activity_is_local():
        raise CapabilityUnsupported("transcript_write_patience")
    from persistence.sqlite._holder import StoreHolder
    return StoreHolder._TRANSCRIPT_WRITE_PATIENCE_S

# The names a handle forwards to its bound store: the storage interface's attributes and its ``ready``.
_FORWARDED = frozenset(inspect.get_annotations(PersistenceStore)) | {"ready"}

_cache_lock = threading.Lock()
# hermes_home_key -> [shared backend (None until a handle's first use), open handles]
_shared: dict[str, list[Any]] = {}


#: What ``AdminUnsupported.backend_kind`` names for a scope without a home folder, whatever provider serves it.
_FOLDERLESS = "folderless"

ScopeResolver = Callable[..., ProfileScope]


class _ScopeResolution:
    """Which store the current activity may use: the host's resolver, or None for the local lookup. Settled by its first
    use, so no scope or handle outlives the rule it was made under. ``provider`` is the installed provider's name the
    host chose as it installed the resolver, or why it chose none."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resolver: Optional[ScopeResolver] = None
        self._provider: str | ValueError = ValueError("no scope resolver is installed")
        self._used = False

    def install(self, resolver: ScopeResolver, provider: str | ValueError) -> None:
        if not callable(resolver):
            raise TypeError("the scope resolver must be callable")
        with self._lock:
            if self._resolver is not None:
                raise RuntimeError("a scope resolver is already installed")
            if self._used:
                raise RuntimeError("the scope resolver must be installed before any store is named or opened")
            self._resolver, self._provider = resolver, provider

    def provider(self) -> str:
        """The host's choice; ``ValueError`` when it made none."""
        if isinstance(self._provider, ValueError):
            raise ValueError(str(self._provider)) from self._provider
        return self._provider

    def activity_is_local(self) -> bool:
        """Whether the current activity's store is a file in a home folder, as it always is without a resolver. Asking
        names no store, so a host may still install its resolver afterwards."""
        if self._resolver is None:
            return True
        current = self.resolve()
        return current is None or current.local

    @property
    def resolver(self) -> Optional[ScopeResolver]:
        if not self._used:
            with self._lock:
                self._used = True
        return self._resolver

    def resolve(self, profile: Optional[str] = None, home: Optional[Path] = None) -> Optional[ProfileScope]:
        """The resolver's scope for what the caller named, by default the current activity's; None without a resolver.
        Whatever the resolver raises is the refusal and passes through."""
        resolver = self.resolver
        if resolver is None:
            return None
        scope = resolver(profile, home=home)
        if not isinstance(scope, ProfileScope):
            raise TypeError(f"the scope resolver must return a ProfileScope, not {type(scope).__name__}")
        return scope

    def require(self, scope: ProfileScope) -> None:
        """Refuse unless the current activity may use ``scope``'s store. Under a resolver a local store must also lie at
        its own path: a ``state.db`` that is, or has become, a link would serve another file under this scope's name."""
        current = self.resolve()
        if current is None:
            if not scope.local:
                raise StoreScopeRefused("a store without a home folder opens only under a scope resolver")
        elif current != scope:
            raise StoreScopeRefused("the current activity may not use this store")
        elif scope.local and not _is_store_file(_state_db(scope), scope):
            raise StoreScopeRefused("this profile's store file is a link to another file")

    def own_store(self, path: Path, scope: ProfileScope) -> bool:
        """Under a resolver, whether to open ``scope``'s store in place of the file ``path``: True once ``path`` proved to
        lead to it, refused when it does not. The caller then drops ``path``, so nothing follows it again. False
        without a resolver, where ``path`` is opened as it is."""
        if self.resolver is None:
            return False
        self.require(scope)
        if not (scope.local and _is_store_file(path, scope)):
            raise StoreScopeRefused("this file is not the current activity's store")
        return True

    def require_local_activity(self, what: str) -> None:
        """Refuse a door that takes a local path while the current activity has no home folder."""
        current = self.resolve()
        if current is not None and not current.local:
            raise StoreScopeRefused(f"an activity without a home folder cannot {what}")

    def guarded_admin(self, admin: Any, protocol: type, check: Callable[[], None]) -> Any:
        """``admin`` with ``check`` before each verb; itself without a resolver, or when it is the refusal answer."""
        if self.resolver is None or isinstance(admin, AdminUnsupported):
            return admin
        return GuardedRepository(_OwnFileAdmin(admin), check, protocol)


class _OwnFileAdmin:
    """An admin handle that acts on its own store only: a verb that is given a path (a file to inspect, recover, restore
    from or back up to) refuses, since no resolver was asked whose file that is. It has no verb that releases a lock:
    checked, it would keep the lock held once the activity changed, so the lock's own ``release`` is the only way."""

    __slots__ = ("__admin",)

    def __init__(self, admin: Any) -> None:
        self.__admin = admin

    def __getattr__(self, name: str) -> Any:
        if name == "release_auto_maintenance_lock":
            raise AttributeError(name)
        value = getattr(self.__admin, name)
        if not callable(value) or not any("Path" in str(part.annotation) for part in inspect.signature(value).parameters.values()):
            return value

        def refuse(*args: Any, **kwargs: Any) -> Any:
            raise StoreScopeRefused(f"{name} takes a file, and an activity's admin handle acts on its own store only")

        return refuse


_resolution = _ScopeResolution()


def set_scope_resolver(resolver: ScopeResolver) -> None:
    """Let the host decide every activity's store: ``resolver(profile=None, *, home=None)`` returns the ``ProfileScope``
    for what the caller named, and with neither named the one store the current activity may use. It raises to refuse
    (nothing bound, or a profile or home the activity may not name). Installed once, before any store is named or
    opened, else ``RuntimeError``. It runs before every use of a store, on whatever thread that use is, so it must be
    cheap and must not itself use this module.

    A host with activities that have no home folder first pins its launch home with
    ``hermes_constants.pin_process_hermes_home`` and names their provider in that home's ``config.yaml``: this call reads
    the name, once for the process. Without a pin or a usable name it still installs, and those activities' stores raise
    ``ValueError`` with the reason until the host is started again."""
    try:
        provider: str | ValueError = _host_provider()
    except ValueError as refusal:
        provider = refusal
    _resolution.install(resolver, provider)


class Persistence:
    """A caller's handle on one profile's store. ``scope`` and ``read_only`` (True for a reader's handle) are known at
    open; ``capabilities``, ``aio``, ``ready`` and every repository attribute are the bound store's, bound on the
    first access to any of them. ``close`` releases this handle's reference once; any of them read after it raises.
    A name ``PersistenceStore`` does not declare raises ``AttributeError``, open or closed.
    A repository, ``aio`` view or bound method taken before ``close`` belongs to the backend, not to this handle, and
    must not outlive it: the check runs on attribute lookup only. Once the backend's last handle closes, such a view
    refuses too. Under a scope resolver both the handle and anything taken from it check, at every use, that this handle
    is open and that the current activity still resolves to ``scope``."""

    def __init__(self, scope: ProfileScope, *, read_only: bool, bind: Callable[[], Any], release: Callable[[], None]) -> None:
        self.__scope = scope  # what every check asks about: the scope this handle was acquired for, never a later one
        self.read_only = read_only
        self._bind = bind
        self._release: Optional[Callable[[], None]] = release
        self._store: Any = None
        self._lock = threading.Lock()

    @property
    def scope(self) -> ProfileScope:
        """The scope this handle was acquired for."""
        return self.__scope

    def __getattr__(self, name: str) -> Any:
        if name not in _FORWARDED:
            raise AttributeError(name)
        value = getattr(self._bound_store(), name)
        return value if _resolution.resolver is None else guarded_attribute(name, value, self._require_usable)

    def _require_usable(self) -> None:
        self.require_open()
        _resolution.require(self.__scope)

    def require_open(self) -> None:
        """Raise ``RuntimeError`` once ``close`` has run, as every read through this handle does."""
        if self._release is None:
            raise RuntimeError("persistence handle used after close")

    def _bound_store(self) -> Any:
        """The bound store, bound now if this is the first use; raises after ``close``, or when the current activity may
        not use this handle's scope."""
        self._require_usable()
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
    ``default``. An installed scope resolver answers instead."""
    resolved = _resolution.resolve(profile, home)
    if resolved is not None:
        return resolved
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
        config_path = home / "config.yaml"
        # No ``exists()`` pre-check: the read already raises ``FileNotFoundError`` into the ``except`` below,
        # which means the default provider — one stat instead of two per call on a ~590/min path.
        from utils import load_yaml_file_readonly

        try:
            # mtime-cached: the change watcher calls this several times a second across every served home,
            # and an unchanged profile must not re-parse its YAML each time (#159451).
            loaded = load_yaml_file_readonly(config_path)
        except Exception:  # health: allow BLE001 -- an unreadable or missing foreign config means the default
            loaded = None
        if isinstance(loaded, dict):
            section = loaded.get("persistence")
    provider = "sqlite"
    if isinstance(section, dict) and section.get("provider"):
        provider = str(section["provider"])
    if provider not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown persistence provider {provider!r} for {home} (known: {', '.join(_KNOWN_PROVIDERS)})"
        )
    return provider


def _assemble(provider: str, stores: Mapping[str, Path], *, read_only: bool = False,
              read_patience_s: Optional[float] = None, check_drift: bool = False,
              record_init_error: bool = True) -> Any:
    """The one provider branch."""
    if provider == "sqlite":
        from persistence.sqlite import SQLiteBackend

        return SQLiteBackend(stores, read_only=read_only, read_patience_s=read_patience_s, check_drift=check_drift,
                             record_init_error=record_init_error)
    raise ValueError(f"unknown persistence provider {provider!r}")


def _state_db(scope: ProfileScope) -> Path:
    return Path(scope.hermes_home_key) / "state.db"


def _is_store_file(path: Path, scope: ProfileScope) -> bool:
    """Whether ``path``, every link followed, is ``scope``'s store file at its own place in the home folder."""
    return os.path.normcase(path.expanduser().resolve(strict=False)) == str(_state_db(scope))


def _host_provider() -> str:
    """The ``persistence.provider`` that serves scopes without a home folder: the one in the ``config.yaml`` of the
    launch home the host pinned. Nothing is defaulted: without a pin it raises ``ValueError``, because ``HERMES_HOME``
    alone may be a profile the host mirrors. So do a pin that is not an absolute path (``Path("")`` is the working
    directory), a file that cannot be read or names no provider, and a built-in provider, which keeps a file per home."""
    from hermes_constants import pinned_process_hermes_home
    from utils import load_yaml_file_readonly

    home = pinned_process_hermes_home()
    if home is None or not home.is_absolute():
        raise ValueError("a store without a home folder needs the host to pin the absolute path of its launch home "
                         "(hermes_constants.pin_process_hermes_home) before it installs the scope resolver")
    path = home / "config.yaml"
    try:
        loaded = load_yaml_file_readonly(path)
    except Exception as exc:  # health: allow BLE001 -- any unreadable host config refuses; none means a default here
        raise ValueError(f"cannot read persistence.provider from {path}: {type(exc).__name__}") from exc
    section = loaded.get("persistence") if isinstance(loaded, dict) else None
    provider = section.get("provider") if isinstance(section, dict) else None
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError(f"{path} names no persistence.provider, which a store without a home folder needs")
    if provider in _KNOWN_PROVIDERS:
        raise ValueError(f"persistence provider {provider!r} keeps a file per home folder and serves no store without one")
    return provider


class _FolderlessStores:
    """The installed provider that serves every scope without a home folder, and its one writable backend. The host
    chose the provider's name as it installed its resolver; the first use imports it. The backend outlives any handle,
    so a connection pool is not rebuilt per activity, and closes only with ``close_all_stores``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._factory: Optional[BackendFactory] = None
        self._backend: Optional[PersistenceBackend] = None

    def _provider(self) -> BackendFactory:
        if self._factory is None:
            factory = installed_factory(_resolution.provider())  # imports the package, so not under the lock
            with self._lock:
                if self._factory is None:
                    self._factory = factory
        return self._factory

    def assemble(self, *, read_only: bool, read_patience_s: Optional[float] = None) -> PersistenceBackend:
        return self._built(self._provider(), read_only, read_patience_s)

    @staticmethod
    def _built(factory: BackendFactory, read_only: bool, read_patience_s: Optional[float]) -> PersistenceBackend:
        backend = factory({}, read_only=read_only, read_patience_s=read_patience_s)
        if not isinstance(backend, PersistenceBackend):
            raise ValueError(f"the persistence provider returned {type(backend).__name__}, not a PersistenceBackend")
        return backend

    def open(self, scope: ProfileScope) -> Any:
        """``scope``'s store on the shared writable backend, assembled by the first caller."""
        factory = self._provider()
        with self._lock:
            if self._backend is None:
                self._backend = self._built(factory, False, None)
            backend = self._backend
        return _store_of(backend, scope)

    def close(self) -> int:
        """Close the shared backend, if any; the next open assembles a fresh one. Returns how many closed."""
        with self._lock:
            backend, self._backend = self._backend, None
        if backend is None:
            return 0
        backend.close()
        return 1


_folderless = _FolderlessStores()


def _store_of(backend: PersistenceBackend, scope: ProfileScope) -> Any:
    store = backend.open(scope)
    if store.scope != scope:
        raise StoreScopeRefused("the persistence provider opened another scope's store")
    if not callable(getattr(store, "ready", None)):  # or only the eager opens fail, once lazy ones have written
        raise ValueError(f"the persistence provider's store {type(store).__name__} has no ready()")
    return store


def _bind_shared(scope: ProfileScope, entry: list[Any]) -> Any:
    with _cache_lock:
        if entry[0] is None:
            entry[0] = _assemble(_provider_for_home(scope.home), {scope.hermes_home_key: _state_db(scope)})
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

    Every handle on one profile shares one backend (a scope without a home folder: one for all of them, that stays
    open until ``close_all_stores``), whose store is the registry's single writer for that file. The
    first use of a handle reads the configured provider and assembles the profile's backend when no handle did yet,
    raising ``ValueError`` for an unknown provider. With ``eager`` that use and the store's open happen here, so an
    unopenable store raises its typed error at acquisition."""
    _resolution.require(scope)
    if scope.local:
        key = scope.hermes_home_key
        with _cache_lock:
            entry = _shared.setdefault(key, [None, 0])
            entry[1] += 1
        persistence = Persistence(scope, read_only=False, bind=lambda: _bind_shared(scope, entry),
                                  release=lambda: _release_shared(key, entry))
    else:
        persistence = Persistence(scope, read_only=False, bind=lambda: _folderless.open(scope), release=lambda: None)
    if eager:
        try:
            persistence.ready()
        except BaseException:
            persistence.close()
            raise
    return persistence


@contextmanager
def open_persistence_reader(target: str | Path | None, *, patience_s: Optional[float] = None,
                            check_drift: bool = False, record_init_error: bool = True) -> Iterator[Persistence]:
    """An owned, read-only handle over one target, closed on exit or by its ``close``.

    ``target`` is a profile name, a Hermes home directory, a database file (a ``state.db`` path or any existing file),
    or None (as ``profile_scope().profile_dir`` is for a scope without a home folder) for the current scope. The store
    must exist: a reader never creates, migrates or repairs it. The handle's first use reads the configured provider
    and assembles its backend; closing the handle closes that backend. ``patience_s`` is how
    long the handle's open and its reads wait for a store another connection holds before raising
    ``StoreContention`` (a verb that sets its own wait reads with that one); None keeps the backend's read wait.
    Under a scope resolver a file target must be the current activity's own store and opens as that scope.
    With ``check_drift`` the handle's connection, when it opens (``ready()`` or the first repository read; fetching a
    repository such as ``reader.sessions`` opens nothing), also runs ``StoreAdmin.schema_drift_reason``'s probe and
    raises ``DeclarativeDrift`` with that reason, so a browse needs no second connection for it. Such a handle also
    reports every open failure to its caller only and leaves the process's last session-store init error alone;
    ``record_init_error=False`` does that alone, without the drift probe. Both are about SQLite files and mean nothing
    to a scope without a home folder."""
    path = target if isinstance(target, Path) and (target.name == "state.db" or target.is_file()) else None
    if isinstance(target, Path):
        scope = profile_scope(home=path.parent if path is not None else target)
    else:
        scope = profile_scope(target)
    if path is not None:
        _resolution.require_local_activity("read a store file")
    _resolution.require(scope)
    if path is not None and _resolution.own_store(path, scope):
        path = None
    # Fixed now, not at the first use: a link moved in between would lead this handle to another file.
    store = path.expanduser().resolve(strict=False) if path is not None else None
    backends: list[Any] = []

    def bind() -> Any:
        if not scope.local:
            backend = _folderless.assemble(read_only=True, read_patience_s=patience_s)
            backends.append(backend)
            return _store_of(backend, scope)
        backend = _assemble(_provider_for_home(scope.home), {scope.hermes_home_key: store or _state_db(scope)}, read_only=True,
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
    ``persistence.sqlite.long_read.side_reader`` yields no reader (not WAL, no free side-reader slot or descriptors,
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
        provider = _provider_for_home(db.scope.home)
    except (OSError, ValueError):
        yield db
        return
    if provider != "sqlite":
        yield db
        return
    from persistence.sqlite.long_read import side_reader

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
    caller passes one, else the provider configured for the current home; an unknown provider raises ``ValueError``.
    A scope without a home folder has no store file, so it answers ``AdminUnsupported`` whatever its provider. Under a
    scope resolver a file target must be the current activity's own store and opens as that scope: that profile's
    configured provider serves it, ``provider`` is ignored, and the handle's verbs that take a path refuse."""
    if isinstance(target, ProfileScope):
        _resolution.require(target)
        if not target.local:
            return AdminUnsupported(PHYSICAL_ADMIN, _FOLDERLESS)
        scope, path = target, _state_db(target)
        provider = _provider_for_home(scope.home)
    else:
        from hermes_constants import get_hermes_home

        _resolution.require_local_activity("open a store file")
        path = Path(target).expanduser().resolve(strict=False)
        scope = profile_scope(home=path.parent)
        if _resolution.own_store(path, scope):
            return open_store_admin(scope, read_only=read_only)
        if provider is None:
            provider = _provider_for_home(get_hermes_home())
    admin = _admin_door(provider, {scope.hermes_home_key: path}, read_only,
                        lambda backend: backend.open_store_admin(target, read_only=read_only))
    return _resolution.guarded_admin(admin, StoreAdmin, lambda: _resolution.require(scope))


def open_profile_repair(scope: ProfileScope, *, read_only: bool) -> ProfileRepairAdmin | AdminUnsupported:
    """The crossed-profile repair handle bound to ``scope``'s store; ``AdminUnsupported`` when the configured backend
    has no physical admin capability or ``scope`` has no home folder."""
    _resolution.require(scope)
    if not scope.local:
        return AdminUnsupported(PHYSICAL_ADMIN, _FOLDERLESS)
    admin = _admin_door(_provider_for_home(scope.home), {scope.hermes_home_key: _state_db(scope)}, read_only,
                        lambda backend: backend.open_profile_repair(scope, read_only=read_only))
    return _resolution.guarded_admin(admin, ProfileRepairAdmin, lambda: _resolution.require(scope))


def store_home_key(store: Any) -> Optional[str]:
    """Which profile home's store *store* (a Persistence handle or SessionDB) writes, or None: a store without a home
    folder has no home key."""
    if isinstance(store, Persistence):
        return store.scope.hermes_home_key if store.scope.local else None
    path = getattr(store, "db_path", None)
    if path is None:
        return None
    from hermes_constants import hermes_home_key

    return hermes_home_key(Path(path).parent)


def store_location(scope: ProfileScope) -> Optional[Path]:
    """The file that holds ``scope``'s store under the configured provider, or ``None`` for a provider without one and
    for a scope without a home folder."""
    _resolution.require(scope)
    return _state_db(scope) if scope.local else None


def storage_health(scope: ProfileScope) -> StorageHealth:
    """The health latch and readiness probe of ``scope``'s store, answered without opening it. A scope without a home
    folder has no file to look at, so the installed provider that serves it answers, and what that raises passes
    through."""
    _resolution.require(scope)
    if scope.local:
        from persistence.sqlite.services import SQLiteStorageHealth

        health: StorageHealth = SQLiteStorageHealth(_state_db(scope))
    else:
        health = _folderless.open(scope).health
    if _resolution.resolver is None:
        return health
    return guarded_attribute("health", health, lambda: _resolution.require(scope))


def store_exists(scope: ProfileScope) -> bool:
    """Whether ``scope`` has a store yet, answered without opening, creating or migrating it. For a scope without a home
    folder that is the installed provider's answer, which raises when it cannot tell, since callers take False to mean
    there is nothing to read. Background tickers ask this for every served profile, so it is not the readiness probe's
    read: one connection per question per profile."""
    return storage_health(scope).initialized()


@contextmanager
def live_stores() -> Iterator[list[Persistence]]:
    """A handle on every store this process holds open, for in-process maintenance such as the deferred search-index
    retry. Each store stays open for the block even when its last owner releases it meanwhile; a handle acts on the
    store as it is held and never opens it again. The handles close when the block exits. Under a scope resolver only
    the current activity's own store is lent, and none to an activity without a home folder."""
    from persistence.sqlite import SQLiteBackend, _registry

    current = _resolution.resolve()
    if current is not None and not current.local:
        yield []
        return
    with _registry.borrow_live_shared_session_dbs() as holders:
        handles = []
        for holder in holders:
            if current is None:
                scope = profile_scope(home=Path(holder.db_path).parent)
            elif canonical_home_key(Path(holder.db_path).parent) == current.store_key:
                scope = current
            else:
                continue
            backend = SQLiteBackend.lending(scope.hermes_home_key, holder)
            handles.append(Persistence(scope, read_only=False, bind=lambda backend=backend, scope=scope: backend.open(scope),
                                       release=backend.close))
        try:
            yield handles
        finally:
            for handle in handles:
                handle.close()


def close_stores_under(directory: str | Path) -> int:
    """Force-close every store this process holds under ``directory`` (profile delete); returns how many closed. A
    backend that held one acquires it again on its next touch. Under a scope resolver ``directory`` must be the
    current activity's own home, and only its store closes; a store file that became a link is refused, nothing closed."""
    _resolution.require_local_activity("close the stores under a folder")
    from persistence.sqlite import _registry

    current = _resolution.resolve()
    if current is not None:
        if canonical_home_key(Path(directory)) != current.store_key:
            raise StoreScopeRefused("this folder is not the current activity's home")
        _resolution.require(current)
        return _registry.close_path(_state_db(current))  # by its key: a link planted since the check is not followed
    return _registry.close_all_under(directory)


def close_all_stores() -> int:
    """Close every store this process holds, regardless of references (gateway shutdown); returns how many closed.
    The host's own call: it asks no scope resolver, so it works with no activity bound."""
    from persistence.sqlite import _registry

    try:
        remote = _folderless.close()
    finally:
        local = _registry.close_all()
    return remote + local
