"""The routing index's in-memory state, and the one base ``SessionStore``'s mixins share.

``RoutingIndexState`` owns every field of the routing index (key -> ``SessionEntry``): the entries,
the rows held back until their platform registers, the load/reconcile flags, and the generation,
revision and fence counters that order its writers. Its ``*_locked`` methods change only that
state, under the ``lock`` the caller holds.

``SessionStoreHost`` is the base of every ``Session*Mixin``: ``store._<field>`` reads and writes
``store._state.<field>`` (the attribute names callers and suites already use), and the attributes
and methods one mixin uses from another are declared here once.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Generic, Optional, Protocol, TypeVar, overload

from persistence.core.io_guard import MemoryLock

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from datetime import datetime

    from gateway.config import GatewayConfig
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_db_recovery import RecoverableHandleCache

_T = TypeVar("_T")

# Spacing between retries of a whole-index save that reached sessions.json but not state.db.
ROUTING_DB_RETRY_INTERVAL_S = 5.0
_KEY_WRITE_STRIPES = 32


class RoutingLock(Protocol):
    """The routing index lock: a ``MemoryLock`` in production (suites swap in a plain lock)."""

    def acquire(self, blocking: bool = ..., timeout: float = ...) -> bool: ...
    def release(self) -> None: ...
    def __enter__(self) -> object: ...
    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None, /) -> object: ...


def _routing_lock() -> RoutingLock:
    return MemoryLock("session_store", threading.Lock())


def _key_write_stripes() -> tuple[threading.Lock, ...]:
    return tuple(threading.Lock() for _ in range(_KEY_WRITE_STRIPES))


@dataclass(eq=False)
class RoutingIndexState:
    """In-memory routing index. ``lock`` guards every field below it except the save bookkeeping,
    which ``save_lock`` guards. ``load_lock`` is taken before ``lock``, never inside it, and
    ``save_lock`` is never held with ``lock``."""

    lock: RoutingLock = field(default_factory=_routing_lock)
    load_lock: threading.Lock = field(default_factory=threading.Lock)
    save_lock: threading.Lock = field(default_factory=threading.Lock)
    entry_write_stripes: tuple[threading.Lock, ...] = field(default_factory=_key_write_stripes)
    entries: dict[str, SessionEntry] = field(default_factory=dict)
    # Rows whose platform plugin is not registered yet, kept so a full save writes them back.
    unparsed_routes: dict[str, dict[str, Any]] = field(default_factory=dict)
    loaded: bool = False
    # A fallback-only load (state.db unreadable) keeps its baseline until state.db is reconciled.
    routing_db_loaded: bool = False
    routing_fallback_baseline: Optional[dict[str, Any]] = None
    reconcile_in_progress: bool = False
    # Session ids retired while a load or reconcile pass read rows off-lock.
    retired_during_load: set[str] = field(default_factory=set)
    # Ids a route names before their state.db row is live (published under lock, inserted after).
    rows_pending: set[str] = field(default_factory=set)
    # session_id -> owning key for ids proven but not yet published in ``entries``.
    session_owner_hints: dict[str, str] = field(default_factory=dict)
    # Fast (single-entry) and full saves allocate from one counter, so they are totally ordered.
    routing_generation: int = 0
    last_full_snapshot_generation: int = 0
    db_replace_floor: int = 0
    key_revisions: dict[str, int] = field(default_factory=dict)
    # key -> (revision, entry_json) of routes published by a commit elsewhere.
    key_persistence_fences: dict[str, tuple[int, str]] = field(default_factory=dict)
    # Save bookkeeping (``save_lock``): key -> (revision, entry_json) upserted since the last rewrite.
    persisted_routing_generation: int = 0
    fast_persisted_entries: dict[str, tuple[int, str]] = field(default_factory=dict)
    routing_db_sync_pending: bool = False
    routing_db_retry_at: float = 0.0

    @property
    def awaits_db_reconcile(self) -> bool:
        """A fallback-only load whose routes state.db has not been merged into yet."""
        return not self.routing_db_loaded and self.routing_fallback_baseline is not None

    def route_keys_for_sessions_locked(self, session_ids: Collection[str]) -> list[str]:
        """Every key routing to one of *session_ids*, live or held, once each. Lock held."""
        live = [key for key, entry in self.entries.items() if entry.session_id in session_ids]
        held = [key for key, data in self.unparsed_routes.items() if data["session_id"] in session_ids]
        return list(dict.fromkeys(live + held))

    def drop_routes_locked(self, keys: Iterable[str]) -> None:
        """Drop *keys* from the live index AND the held rows: a held copy left behind is written back by
        the next full save, so the route outlives its removal. Lock held."""
        for key in keys:
            self.entries.pop(key, None)
            self.unparsed_routes.pop(key, None)
            self.key_revisions.pop(key, None)
            self.key_persistence_fences.pop(key, None)

    def next_generation_locked(self) -> int:
        """Bump and return the shared routing counter (lock held). Full snapshots AND single-entry
        fast saves MUST allocate from this one counter: the stale-write protection is a total order
        over serialization times and silently breaks otherwise."""
        self.routing_generation += 1
        return self.routing_generation

    def next_full_snapshot_generation_locked(self) -> int:
        """Allocate the generation for a whole-index snapshot taken now (lock held) and record it, so a
        candidate write numbered below it knows the snapshot may lack the candidate and retries."""
        self.last_full_snapshot_generation = self.next_generation_locked()
        return self.last_full_snapshot_generation

    def bump_key_revision_locked(self, session_key: str) -> int:
        """Allocate the next generation as *session_key*'s current revision. Lock held."""
        revision = self.key_revisions[session_key] = self.next_generation_locked()
        return revision

    def fence_route_locked(self, session_key: str, entry_json: str) -> int:
        """Fence *session_key*'s persistence at a new revision carrying *entry_json*, dropping fences a
        full save has already covered. Lock held."""
        revision = self.bump_key_revision_locked(session_key)
        fences = self.key_persistence_fences
        for stale in [k for k, (rev, _) in fences.items() if rev <= self.persisted_routing_generation]:
            del fences[stale]
        fences[session_key] = (revision, entry_json)
        return revision

    def key_write_lock(self, session_key: str) -> threading.Lock:
        """Striped lock serializing durable-before-publish candidate writes for *session_key*."""
        return self.entry_write_stripes[hash(session_key) % len(self.entry_write_stripes)]

    def mark_db_sync(self, *, failed: bool) -> None:
        """Record whether the latest whole-index save owed to state.db left it behind (``save_lock`` held)."""
        self.routing_db_sync_pending = failed
        if failed:
            self.routing_db_retry_at = time.monotonic() + ROUTING_DB_RETRY_INTERVAL_S

    def db_retry_due(self) -> bool:
        """A save that reached only sessions.json is owed to state.db and its retry spacing has passed."""
        return self.routing_db_sync_pending and time.monotonic() >= self.routing_db_retry_at

    def db_index_replace_allowed(self, generation: int) -> bool:
        """Whether a whole-index snapshot at *generation* may replace state.db's routing index. Not while a
        fallback-only load awaits reconciliation, nor for a snapshot taken before reconciliation merged the
        durable rows: either holds only the fallback map and would delete every DB-only route."""
        if self.routing_db_loaded:
            return generation > self.db_replace_floor
        return self.routing_fallback_baseline is None


_STATE_FIELDS = frozenset(f.name for f in fields(RoutingIndexState))


class _StateField(Generic[_T]):
    """``host._<name>`` read and written through to ``host._state.<name>``."""

    __slots__ = ("name",)

    def __set_name__(self, owner: type, attr: str) -> None:
        name = attr.removeprefix("_")
        if name not in _STATE_FIELDS:
            raise TypeError(f"{owner.__name__}.{attr} names no RoutingIndexState field")
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type) -> _StateField[_T]: ...
    @overload
    def __get__(self, obj: SessionStoreHost, owner: type) -> _T: ...
    def __get__(self, obj: SessionStoreHost | None, owner: type) -> _StateField[_T] | _T:
        return self if obj is None else getattr(obj._state, self.name)

    def __set__(self, obj: SessionStoreHost, value: _T) -> None:
        setattr(obj._state, self.name, value)


class SessionStoreHost:
    """Base of ``SessionStore`` and each of its mixins."""

    sessions_dir: Path
    config: GatewayConfig
    route_named: Optional[Callable[..., Any]]
    _has_active_processes_fn: Optional[Callable[[str], Any]]
    _write_sessions_json: bool
    _db_pinned: object
    _db_handle_cache: RecoverableHandleCache
    _profile_home_cache: dict[str, Optional[Path]]
    _routing_home: Optional[Path]
    _transcript_retry_lock: threading.Lock
    _dirty_transcripts: dict[str, list[dict[str, Any]]]
    _transcript_append_failures: dict[str, int]
    _transcript_reroutes: dict[str, str]
    _fts_rebuild_last_attempt_at: Optional[float]

    _lock = _StateField[RoutingLock]()
    _load_lock = _StateField[threading.Lock]()
    _save_lock = _StateField[threading.Lock]()
    _entry_write_stripes = _StateField[tuple[threading.Lock, ...]]()
    _entries = _StateField[dict[str, "SessionEntry"]]()
    _unparsed_routes = _StateField[dict[str, dict[str, Any]]]()
    _loaded = _StateField[bool]()
    _routing_db_loaded = _StateField[bool]()
    _routing_fallback_baseline = _StateField[Optional[dict[str, Any]]]()
    _reconcile_in_progress = _StateField[bool]()
    _retired_during_load = _StateField[set[str]]()
    _rows_pending = _StateField[set[str]]()
    _session_owner_hints = _StateField[dict[str, str]]()
    _routing_generation = _StateField[int]()
    _last_full_snapshot_generation = _StateField[int]()
    _db_replace_floor = _StateField[int]()
    _key_revisions = _StateField[dict[str, int]]()
    _key_persistence_fences = _StateField[dict[str, tuple[int, str]]]()
    _persisted_routing_generation = _StateField[int]()
    _fast_persisted_entries = _StateField[dict[str, tuple[int, str]]]()
    _routing_db_sync_pending = _StateField[bool]()
    _routing_db_retry_at = _StateField[float]()

    @property
    def _state(self) -> RoutingIndexState:
        """The routing index state; a store built with ``object.__new__`` gets a fresh one on first use."""
        state = self.__dict__.get("_routing_state")
        if state is None:
            state = self.__dict__.setdefault("_routing_state", RoutingIndexState())
        return state

    def _lazy(self, name: str, factory: Callable[[], _T]) -> _T:
        """``self.<name>``, created via *factory* when missing/None (suites build bare stores via
        ``object.__new__`` without ``__init__``; optional locks/maps are read through this)."""
        value = getattr(self, name, None)
        if value is None:
            value = factory()
            setattr(self, name, value)
        return value

    if TYPE_CHECKING:
        # Defined by one mixin, called from another.
        def _ensure_loaded(self) -> None: ...
        def _scoped_persistence(self) -> Any: ...
        def _persistence_for_key(self, session_key: Optional[str]) -> Any: ...
        def _persistence_for_session_id(self, session_id: Optional[str]) -> Any: ...
        def _owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]: ...
        def _routing_data_locked(self) -> dict[str, Any]: ...
        def _routing_save_locked(self, *replaced: str) -> tuple[dict[str, Any], int]: ...
        def _persist_routing_data(self, data: dict[str, Any], generation: int) -> bool: ...
        def _save_entry(self, session_key: str, *, entry_data: Optional[dict[str, Any]] = None,
                        lock_held: bool = False, revision: Optional[int] = None) -> bool: ...
        def _persist_entry_candidate(self, session_key: str, prepare_locked: Any, publish_locked: Any) -> bool: ...
        def _generate_session_key(self, source: SessionSource, key_source: Optional[SessionSource] = None) -> str: ...
        def _poisoned_route_owner(self, session_key: str, session_id: str) -> Optional[str]: ...
        def _recover_session_from_db(self, *, session_key: str, source: SessionSource, now: datetime,
                                     raise_on_lookup_error: bool = False) -> Optional[SessionEntry]: ...
        @staticmethod
        def _owner_route_entry(entry: Any, owner: str) -> Any: ...
        @staticmethod
        def _profile_from_session_key(session_key: Optional[str]) -> Optional[str]: ...
        def _local_receipt_target(self, entry: Optional[SessionEntry]) -> Optional[str]: ...
        def _route_reset_reason(self, entry: SessionEntry) -> Optional[str]: ...
        def _compression_tip_for_session_id(self, session_id: Optional[str], *,
                                            session_key: Optional[str] = None) -> Optional[str]: ...
        def _has_active_processes_safe(self, session_key: str, *, context: str) -> bool: ...
        def peek_session_id(self, session_key: str) -> Optional[str]: ...
