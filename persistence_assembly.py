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
import re
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

from persistence import ProfileScope, StorageHealth
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported, ProfileRepairAdmin, StoreAdmin
from persistence.core.backend import PersistenceStore

__all__ = [
    "Persistence",
    "close_all_stores",
    "close_browse_readers",
    "close_browse_readers_for",
    "close_browse_readers_under",
    "close_stores_under",
    "consume_session_deltas",
    "declared_schema_drift_gaps",
    "deltas_gate_signature",
    "live_stores",
    "open_browse_reader",
    "open_persistence",
    "open_persistence_reader",
    "open_profile_repair",
    "open_store_admin",
    "profile_scope",
    "remove_session_deltas",
    "session_deltas_dirty",
    "storage_health",
    "store_exists",
    "store_location",
    "store_owner_name",
    "truncate_session_deltas",
]

_KNOWN_PROVIDERS = ("sqlite",)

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

    def _bound_store(self) -> Any:
        """The bound store, bound now if this is the first use; raises after ``close``."""
        with self._lock:
            if self._release is None:
                raise RuntimeError("persistence handle used after close")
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
    canonical = target.expanduser().resolve(strict=False)
    name = profile_name_for_home(canonical)
    if name is not None and name != "default" and (named_profile_home(canonical) or canonical) == canonical:
        return ProfileScope(profile_dir=canonical, name=name)
    return ProfileScope(profile_dir=canonical, name="default")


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
        if config_path.exists():
            from utils import fast_safe_load

            try:
                with open(config_path, encoding="utf-8") as fh:
                    loaded = fast_safe_load(fh)
            except Exception:  # health: allow BLE001 -- an unreadable foreign config means the default provider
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
              read_patience_s: Optional[float] = None, check_drift: bool = False) -> Any:
    """The one provider branch."""
    if provider == "sqlite":
        from persistence.sqlite import SQLiteBackend

        return SQLiteBackend(stores, read_only=read_only, read_patience_s=read_patience_s, check_drift=check_drift)
    raise ValueError(f"unknown persistence provider {provider!r}")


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
                            check_drift: bool = False) -> Iterator[Persistence]:
    """An owned, read-only handle over one target, closed on exit or by its ``close``.

    ``target`` is a profile name, a Hermes home directory, or a database file (a ``state.db`` path or any existing
    file). The store must exist: a reader never creates, migrates or repairs it. The handle's first use reads the
    configured provider and assembles its backend; closing the handle closes that backend. ``patience_s`` is how
    long the handle's open and its reads wait for a store another connection holds before raising
    ``StoreContention`` (a verb that sets its own wait reads with that one); None keeps the backend's read wait.
    With ``check_drift`` the handle's connection, when it opens (``ready()`` or the first repository read; fetching a
    repository such as ``reader.sessions`` opens nothing), also runs ``StoreAdmin.schema_drift_reason``'s probe and
    raises ``DeclarativeDrift`` with that reason, so a browse needs no second connection for it. Such a handle also
    reports every open failure to its caller only and leaves the process's last session-store init error alone."""
    path = target if isinstance(target, Path) and (target.name == "state.db" or target.is_file()) else None
    if isinstance(target, Path):
        scope = profile_scope(home=path.parent if path is not None else target)
    else:
        scope = profile_scope(target)
    store = path.expanduser().resolve(strict=False) if path is not None else _state_db(scope)
    backends: list[Any] = []

    def bind() -> Any:
        backend = _assemble(_provider_for_home(scope.profile_dir), {scope.hermes_home_key: store}, read_only=True,
                            read_patience_s=patience_s, check_drift=check_drift)
        backends.append(backend)
        return backend.open(scope)

    def release() -> None:
        for backend in backends:
            backend.close()

    with Persistence(scope, read_only=True, bind=bind, release=release) as handle:
        yield handle


# ── serve's browse pool: one read-only handle per store file, freshness fenced per request ──────
# serve's session browse routes opened a fresh read-only holder per request and re-ran the schema
# drift probe while it opened; a py-spy profile put 21% of the process's GIL time in
# web_server_sessions.py, most of it open/bind rather than the query. The probe only answers
# "does this store lack a table/column SCHEMA_SQL declares", which cannot change unless the file's
# schema does. So an open handle is reused while (a) the file is the same one — dev + inode, so a
# replaced or rotated state.db gets a fresh handle on the very next request, which is what the
# StoreReplaced contract asks for — and (b) PRAGMA schema_version is unmoved: every committed DDL
# bumps it and data-only commits do not. Both checks are one stat plus one pragma, so a browse
# keeps the freshness the per-request open guaranteed instead of paying for the open. Keyed by the
# resolved store, like ``_shared``; nothing reads the launch profile's globals (AGENTS.md).

BROWSE_READER_IDLE_TTL_S = 30.0
BROWSE_READER_POOL_MAX = 16


class _BrowseEntry:
    """One open read-only store the pool owns. The backend and the assembly handle never reach a
    caller; requests borrow ``store`` through their own ``Persistence`` and return it on close."""

    __slots__ = ("backend", "cookie", "handle", "identity", "in_use", "last_used",
                 "path", "retired", "store")

    def __init__(self, path: Path, identity: tuple[int, int], cookie: int,
                 backend: Any, handle: Persistence, store: Any) -> None:
        self.path = path
        self.identity = identity
        self.cookie = cookie
        self.backend = backend
        self.handle = handle
        self.store = store
        self.in_use = 0
        self.retired = False
        self.last_used = time.monotonic()


_browse: dict[str, _BrowseEntry] = {}
_browse_lock = threading.Lock()


def _file_identity(path: Path) -> tuple[int, int]:
    """ ``(st_dev, st_ino)`` of the store file: the pool's identity of "the same file" — a
    replacement or rotation lands on a new inode and gets its own handle."""
    st = path.stat()
    return (st.st_dev, st.st_ino)


def _browse_close(entry: _BrowseEntry) -> None:
    with suppress(Exception):  # health: teardown of a browse handle must not mask the caller's error
        entry.handle.close()


def _browse_evict_locked(now: float) -> None:
    """Drop idle and over-cap entries; an entry with a live borrow is never yanked, it closes when
    the borrow returns."""
    for key, entry in list(_browse.items()):
        if entry.in_use == 0 and (entry.retired or now - entry.last_used > BROWSE_READER_IDLE_TTL_S):
            del _browse[key]
            _browse_close(entry)
    while len(_browse) > BROWSE_READER_POOL_MAX:
        key, entry = min(_browse.items(), key=lambda kv: kv[1].last_used)
        if entry.in_use > 0:
            break  # every survivor is mid-request; the overflow closes as they return
        entry.retired = True
        del _browse[key]
        _browse_close(entry)


def _browse_retire_locked(key: str, entry: _BrowseEntry) -> None:
    """Stop handing this entry out; close it now unless a request still rides it (its release closes)."""
    entry.retired = True
    if _browse.get(key) is entry:
        del _browse[key]
    if entry.in_use == 0:
        _browse_close(entry)


def _browse_open_locked(scope: ProfileScope, key: str, store_path: Path,
                        patience_s: Optional[float]) -> _BrowseEntry:
    """Assemble, open (drift probe included) and publish a fresh pooled reader. Caller holds
    ``_browse_lock``, so simultaneous cold opens of one store build one handle. Typed open errors —
    contention, drift, replacement — propagate with nothing published."""
    backend = _assemble(_provider_for_home(scope.profile_dir), {key: store_path}, read_only=True,
                        read_patience_s=patience_s, check_drift=True)
    handle = Persistence(scope, read_only=True, bind=lambda: backend.open(scope), release=backend.close)
    try:
        handle.ready()
        entry = _BrowseEntry(store_path, _file_identity(store_path),
                             handle._store.holder(reacquire=False).schema_cookie(),
                             backend, handle, handle._store)
    except BaseException:
        with suppress(Exception):
            backend.close()
        raise
    entry.in_use = 1
    _browse[key] = entry
    return entry


def _browse_release(key: str, entry: _BrowseEntry) -> None:
    """Return one borrow; the last one on a retired entry closes it."""
    close_now = False
    with _browse_lock:
        entry.in_use = max(0, entry.in_use - 1)
        entry.last_used = time.monotonic()
        if entry.in_use == 0 and entry.retired:
            if _browse.get(key) is entry:
                del _browse[key]
            close_now = True
    if close_now:
        _browse_close(entry)


def _browse_acquire(scope: ProfileScope, key: str, store_path: Path,
                    patience_s: Optional[float]) -> _BrowseEntry:
    """An in-use pooled entry for this store, opened when none is fresh. Every successful return
    must be answered by exactly one ``_browse_release``."""
    try:
        identity = _file_identity(store_path)
    except OSError:
        identity = None  # the file is gone: no entry can be fresh; the open below raises its typed error
    while True:
        with _browse_lock:
            _browse_evict_locked(time.monotonic())
            entry = _browse.get(key)
            if entry is not None and (entry.retired or identity is None or entry.identity != identity):
                _browse_retire_locked(key, entry)
                entry = None
            if entry is None:
                return _browse_open_locked(scope, key, store_path, patience_s)
            entry.in_use += 1
            entry.last_used = time.monotonic()
        # The cookie read runs outside the pool lock: a read stalled on one profile's store must
        # not block browse acquires for every other profile.
        try:
            cookie = entry.store.holder(reacquire=False).schema_cookie()
        except Exception:  # health: allow BLE001 — an unreadable cookie means unknown, unknown means reopen
            cookie = None
        with _browse_lock:
            if (cookie is not None and cookie == entry.cookie and _browse.get(key) is entry
                    and not entry.retired and entry.identity == identity):
                entry.cookie = cookie
                return entry
            _browse_retire_locked(key, entry)
        _browse_release(key, entry)  # drop the borrow on the stale entry; the loop opens a fresh one


@contextmanager
def open_browse_reader(target: str | Path, *, patience_s: Optional[float] = None,
                       check_drift: bool = True) -> Iterator[Persistence]:
    """A read-only handle over one store, drawn from this module's browse pool.

    Same targets and same typed open errors as ``open_persistence_reader(..., check_drift=True)``,
    but the file is opened, and the drift probe run, only when no pooled handle is fresh for it:
    a borrow is reused while the store keeps its inode and its ``PRAGMA schema_version`` (see the
    pool notes), so a replaced or rotated file, a schema change and an idle-TTL expiry each cost
    exactly one new open. The returned handle is already bound and ready; ``ready()`` on it touches
    nothing. Its ``close`` returns the borrow — it never closes the pooled store, which the pool
    closes on idle TTL, replacement, schema change, pool overflow or process teardown. A borrow
    that outlives its entry's eviction keeps reading: an in-use entry is retired but never yanked,
    and closes when the last borrow returns. Use this for read-only browse surfaces that re-open
    the same store at request rate; anything that writes or administers keeps its own door.

    ``check_drift=False`` (for a caller that has already classified the store's drift) bypasses
    the pool entirely and returns a plain uncached ``open_persistence_reader`` borrow: a pooled
    handle is keyed to a schema-verified open and must never be shared with a drift-skipped
    read."""
    path = target if isinstance(target, Path) and (target.name == "state.db" or target.is_file()) else None
    if isinstance(target, Path):
        scope = profile_scope(home=path.parent if path is not None else target)
    else:
        scope = profile_scope(target)
    store_path = path.expanduser().resolve(strict=False) if path is not None else _state_db(scope)
    if not check_drift:
        with open_persistence_reader(store_path, patience_s=patience_s, check_drift=False) as handle:
            yield handle
        return
    key = scope.hermes_home_key
    _register_browse_evacuation()  # before any pooled connection can exist (outside the pool lock)
    entry = _browse_acquire(scope, key, store_path, patience_s)
    handle = Persistence(scope, read_only=True, bind=lambda: entry.store,
                         release=lambda: _browse_release(key, entry))
    try:
        yield handle
    finally:
        if handle._release is not None:
            handle.close()


def close_browse_readers() -> int:
    """Close every pooled browse reader this process holds (shutdown, tests); in-use borrows are
    retired now and close when they return. Returns how many closed immediately."""
    with _browse_lock:
        entries = list(_browse.values())
        _browse.clear()
    closed = 0
    for entry in entries:
        entry.retired = True
        if entry.in_use == 0:
            _browse_close(entry)
            closed += 1
    return closed


def close_browse_readers_under(directory: str | Path) -> int:
    """The pooled browse readers whose store lies under ``directory`` (profile delete); as
    :func:`close_browse_readers`."""
    root = Path(directory).expanduser().resolve(strict=False)
    with _browse_lock:
        keys = [key for key, entry in _browse.items() if root in entry.path.parents]
        entries = [_browse.pop(key) for key in keys]
    closed = 0
    for entry in entries:
        entry.retired = True
        if entry.in_use == 0:
            _browse_close(entry)
            closed += 1
    return closed


def close_browse_readers_for(path: str | Path, *, wait: bool = True) -> int:
    """The pooled browse readers of exactly this database; as :func:`close_browse_readers`. This
    is what the corruption guard asks for before a raw byte access: ``sqlite_safe_read``'s
    contract is that a process holds no live connection while it reads or writes the file bytes
    directly (a raw ``close()`` would cancel POSIX advisory locks), so the pool evacuates the
    store being byte-probed rather than turning every forensic backup into a
    :class:`~hermes_cli.sqlite_safe_read.LiveConnectionError`. A mid-request borrow is retired
    and the raw access still refuses until it returns — correct: that connection's locks are
    real. ``wait=False`` (used by the raw-access hook, which runs holding the guard's lock while
    a pooled open takes it the other way) declines instead of waiting on a concurrent open: the
    refusal stays conservative, the caller retries."""
    target = str(Path(path).expanduser().resolve(strict=False))
    if not _browse_lock.acquire(blocking=wait):
        return 0
    try:
        keys = [key for key, entry in _browse.items()
                if str(Path(entry.path).resolve(strict=False)) == target]
        entries = [_browse.pop(key) for key in keys]
    finally:
        _browse_lock.release()
    closed = 0
    for entry in entries:
        entry.retired = True
        if entry.in_use == 0:
            _browse_close(entry)
            closed += 1
    return closed


_evacuation_registered = False


def _register_browse_evacuation() -> None:
    """Tell the corruption guard the pool exists, once, before any pooled handle is published:
    a pool that parks connections must cooperate with raw-byte access (see
    :func:`close_browse_readers_for`) or serve loses its forensic backups. Lazy because
    ``hermes_cli`` imports this module; the pool only ever exists after this module runs."""
    global _evacuation_registered
    if _evacuation_registered:
        return
    from hermes_cli import sqlite_safe_read

    def _evacuate_browse_readers(canonical_key: str) -> None:
        close_browse_readers_for(canonical_key, wait=False)

    sqlite_safe_read.register_live_connection_evacuation(_evacuate_browse_readers)
    _evacuation_registered = True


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


def store_location(scope: ProfileScope) -> Optional[Path]:
    """The file that holds ``scope``'s store under the configured provider, or ``None`` for a provider without one."""
    return _state_db(scope)


def storage_health(scope: ProfileScope) -> StorageHealth:
    """The health latch and readiness probe of ``scope``'s store, answered without opening it."""
    from persistence.sqlite.services import SQLiteStorageHealth

    return SQLiteStorageHealth(_state_db(scope))


def store_exists(scope: ProfileScope) -> bool:
    """Whether ``scope`` has a store yet, answered by its readiness probe without opening, creating or migrating it."""
    return storage_health(scope).probe().detail != "not initialized"


def declared_schema_drift_gaps(target: str | Path) -> Optional[frozenset[str]]:
    """Every declared table the read probe says is missing from the store file at ``target``, or
    ``None`` when the store is current or the probe cannot classify it (a store with a real fault
    reports no gaps, so callers keep treating it as plain drift). A classification only: it opens
    its own read-only connection, takes no lock, writes nothing and initializes nothing, so a
    caller that must not repair a store can decide which drift it may serve. Reaches the probe
    through this door so callers never name the backend."""
    from persistence.sqlite._schema import declared_schema_drift_gaps as _probe

    return _probe(Path(target).expanduser().resolve(strict=False))


@contextmanager
def live_stores() -> Iterator[list[Persistence]]:
    """A handle on every store this process holds open, for in-process maintenance such as the deferred search-index
    retry. Each store stays open for the block even when its last owner releases it meanwhile; a handle acts on the
    store as it is held and never opens it again. The handles close when the block exits."""
    from persistence.sqlite import SQLiteBackend, _registry

    with _registry.borrow_live_shared_session_dbs() as holders:
        handles = []
        for holder in holders:
            scope = profile_scope(home=Path(holder.db_path).parent)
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
    backend that held one acquires it again on its next touch. Pooled browse readers under the directory drain too."""
    from persistence.sqlite import _registry

    return _registry.close_all_under(directory) + close_browse_readers_under(directory)


def close_all_stores() -> int:
    """Close every store this process holds, regardless of references (gateway shutdown); returns how many closed.
    Pooled browse readers drain too: idle ones close now, borrowed ones when the borrow returns."""
    from persistence.sqlite import _registry

    return _registry.close_all() + close_browse_readers()


# ---------------------------------------------------------------------------
# 8915 v3 session-deltas gate door. The session-list caches' invalidation gate
# is each profile's disposable tombstone DB (``session_deltas.db``): a cache
# signal beside ``state.db``, not storage. The gateway's poller observes it for
# EVERY profile — including ones it never opens a store for — so it cannot
# route through a store handle. These four functions are the sanctioned seam:
# the backend-imports guard names only this module and ``persistence/`` as
# allowed to reach ``persistence.sqlite``. Implementation:
# ``persistence/sqlite/deltas.py``. Never raise on a user path: every function
# here is signal-only and self-healing.
# ---------------------------------------------------------------------------


def deltas_gate_signature(state_db: str | Path) -> Optional[tuple]:
    """``(mtime_ns, size, inode)`` of the profile's deltas DB — the invalidation
    gate — or None when absent. ~0.02 ms; NEVER opens the DB."""
    from persistence.sqlite import deltas

    return deltas.gate_signature(state_db)


def consume_session_deltas(state_db: str | Path) -> tuple[Optional[list[str]], bool]:
    """Read AND clear the pending tombstones in ONE ``BEGIN IMMEDIATE``
    transaction. Returns ``(session_ids, healthy)``; ``ids is None`` means
    DEFERRED (locked: nothing consumed, retry next poll); ``healthy False``
    means the file was damaged and repaired — treat as a full rebuild."""
    from persistence.sqlite import deltas

    return deltas.consume_deltas(state_db)


def session_deltas_dirty(state_db: str | Path) -> Optional[bool]:
    """Cheap "does the table hold ANY tombstone?" probe (no delete): True/False,
    or None when unanswerable — callers must treat None as unknown."""
    from persistence.sqlite import deltas

    return deltas.deltas_dirty(state_db)


def truncate_session_deltas(state_db: str | Path) -> None:
    """Empty the deltas DB (creating it if absent). The gateway calls it per
    profile BEFORE the cold full scan (the STARTUP ORDERING RULE)."""
    from persistence.sqlite import deltas

    return deltas.truncate_deltas(state_db)


def remove_session_deltas(state_db: str | Path) -> None:
    """Delete a profile's deltas DB alongside its ``state.db`` (profile deletion).
    Also evicts this process's cached writer connection, so a profile recreated
    under the same name cannot be ghost-written by a handle pinned to the old
    (unlinked) inode."""
    from persistence.sqlite import deltas

    return deltas.remove_deltas(state_db)
