"""The routing index's typed state, and ``SessionStoreHost``: the base every ``Session*Mixin`` shares."""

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


class RoutingLock(Protocol):
    def acquire(self, blocking: bool = ..., timeout: float = ...) -> bool: ...
    def release(self) -> None: ...
    def __enter__(self) -> object: ...
    def __exit__(self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None, /) -> object: ...


@dataclass(eq=False)
class RoutingIndexState:
    """``lock`` guards every field but the save bookkeeping (``save_lock``, never held with ``lock``).
    ``load_lock`` is taken before ``lock``, never inside it."""

    lock: RoutingLock = field(default_factory=lambda: MemoryLock("session_store", threading.Lock()))
    load_lock: threading.Lock = field(default_factory=threading.Lock)
    save_lock: threading.Lock = field(default_factory=threading.Lock)
    entry_write_stripes: tuple[threading.Lock, ...] = field(
        default_factory=lambda: tuple(threading.Lock() for _ in range(32)))
    entries: dict[str, SessionEntry] = field(default_factory=dict)
    # A transport can hydrate a thread before its first inbound message creates the route.
    pending_watermarks: dict[str, tuple[str, str]] = field(default_factory=dict)
    unparsed_routes: dict[str, dict[str, Any]] = field(default_factory=dict)  # platform not registered yet
    loaded: bool = False
    routing_db_loaded: bool = False
    routing_fallback_baseline: Optional[dict[str, Any]] = None  # a fallback-only load, until reconciled
    reconcile_in_progress: bool = False
    retired_during_load: set[str] = field(default_factory=set)
    rows_pending: set[str] = field(default_factory=set)  # routed ids whose state.db row is not live yet
    session_owner_hints: dict[str, str] = field(default_factory=dict)  # proven ids not yet in ``entries``
    routing_generation: int = 0  # one counter for fast AND full saves: they are totally ordered
    last_full_snapshot_generation: int = 0
    db_replace_floor: int = 0
    key_revisions: dict[str, int] = field(default_factory=dict)
    key_persistence_fences: dict[str, tuple[int, str]] = field(default_factory=dict)
    fences_pruned_generation: int = 0  # the full save the fences were last pruned against
    persisted_routing_generation: int = 0  # ``save_lock`` from here down
    fast_persisted_entries: dict[str, tuple[int, str]] = field(default_factory=dict)
    routing_db_sync_pending: bool = False
    routing_db_retry_at: float = 0.0

    @property
    def awaits_db_reconcile(self) -> bool:
        return not self.routing_db_loaded and self.routing_fallback_baseline is not None

    def apply_watermark_locked(self, session_key: str, entry: SessionEntry) -> None:
        if pending := self.pending_watermarks.pop(session_key, None):
            key, value = pending
            entry.metadata[key] = max(value, entry.metadata.get(key, ""))

    def route_keys_for_sessions_locked(self, session_ids: Collection[str]) -> list[str]:
        live = [key for key, entry in self.entries.items() if entry.session_id in session_ids]
        held = [key for key, data in self.unparsed_routes.items() if data["session_id"] in session_ids]
        return list(dict.fromkeys(live + held))

    def drop_routes_locked(self, keys: Iterable[str]) -> None:
        """Held rows too: a held copy left behind would be written back by the next full save."""
        for key in keys:
            for index in (self.entries, self.unparsed_routes, self.key_revisions, self.key_persistence_fences):
                index.pop(key, None)

    def next_generation_locked(self) -> int:
        self.routing_generation += 1
        return self.routing_generation

    def next_full_snapshot_generation_locked(self) -> int:
        """Recorded so a candidate write numbered below it retries (the snapshot may lack it)."""
        self.last_full_snapshot_generation = self.next_generation_locked()
        return self.last_full_snapshot_generation

    def bump_key_revision_locked(self, session_key: str) -> int:
        self.key_revisions[session_key] = revision = self.next_generation_locked()
        return revision

    def fence_route_locked(self, session_key: str, entry_json: str) -> int:
        """Fence *session_key* at a new revision, dropping fences a full save has covered. Revisions only
        grow, so nothing new is covered until another full save lands: walking the fences once per save,
        not per route, keeps a boot that publishes every session under ``lock`` linear."""
        revision = self.bump_key_revision_locked(session_key)
        fences, covered = self.key_persistence_fences, self.persisted_routing_generation
        if covered > self.fences_pruned_generation:
            for stale in [k for k, (rev, _) in fences.items() if rev <= covered]:
                del fences[stale]
            self.fences_pruned_generation = covered
        fences[session_key] = (revision, entry_json)
        return revision

    def key_write_lock(self, session_key: str) -> threading.Lock:
        return self.entry_write_stripes[hash(session_key) % len(self.entry_write_stripes)]

    def mark_db_sync(self, *, failed: bool) -> None:
        self.routing_db_sync_pending = failed
        if failed:
            self.routing_db_retry_at = time.monotonic() + ROUTING_DB_RETRY_INTERVAL_S

    def db_retry_due(self) -> bool:
        return self.routing_db_sync_pending and time.monotonic() >= self.routing_db_retry_at

    def db_index_replace_allowed(self, generation: int) -> bool:
        """A snapshot holding only the fallback map would delete every DB-only route."""
        if self.routing_db_loaded:
            return generation > self.db_replace_floor
        return self.routing_fallback_baseline is None


_STATE_FIELDS = frozenset(f.name for f in fields(RoutingIndexState))


class _StateField(Generic[_T]):
    """``host._<name>`` reads and writes ``host._state.<name>``."""

    __slots__ = ("name",)

    def __set_name__(self, owner: type, attr: str) -> None:
        self.name = attr.removeprefix("_")
        if self.name not in _STATE_FIELDS:
            raise TypeError(f"{owner.__name__}.{attr} names no RoutingIndexState field")

    @overload
    def __get__(self, obj: None, owner: type) -> _StateField[_T]: ...
    @overload
    def __get__(self, obj: SessionStoreHost, owner: type) -> _T: ...
    def __get__(self, obj: SessionStoreHost | None, owner: type) -> _StateField[_T] | _T:
        return self if obj is None else getattr(obj._state, self.name)

    def __set__(self, obj: SessionStoreHost, value: _T) -> None:
        setattr(obj._state, self.name, value)


class SessionStoreHost:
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
    _entries = _StateField[dict[str, "SessionEntry"]]()
    _unparsed_routes = _StateField[dict[str, dict[str, Any]]]()
    _loaded = _StateField[bool]()
    _routing_db_loaded = _StateField[bool]()
    _rows_pending = _StateField[set[str]]()
    _session_owner_hints = _StateField[dict[str, str]]()

    @property
    def _state(self) -> RoutingIndexState:
        """Created on first use, so a bare ``object.__new__`` store works too."""
        state = self.__dict__.get("_routing_state")
        return state if state is not None else self.__dict__.setdefault("_routing_state", RoutingIndexState())

    def _lazy(self, name: str, factory: Callable[[], _T]) -> _T:
        """``self.<name>``, created via *factory* when missing or None (bare ``object.__new__`` stores)."""
        if (value := getattr(self, name, None)) is None:
            setattr(self, name, value := factory())
        return value

    if TYPE_CHECKING:  # defined by one mixin, called from another
        def _ensure_loaded(self) -> None: ...
        def _scoped_persistence(self) -> Any: ...
        def _persistence_for_key(self, session_key: Optional[str]) -> Any: ...
        def _persistence_for_session_id(self, session_id: Optional[str]) -> Any: ...
        def _owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]: ...
        def _transcript_queue_id(self, session_id: str, owner_key: Optional[str]) -> str: ...
        @staticmethod
        def _profile_queue_id(session_id: str, profile: Optional[str]) -> str: ...
        @staticmethod
        def _split_queue_id(queue_id: str) -> tuple[str, str]: ...
        def _home_unresolved(self, session_key: Optional[str]) -> bool: ...
        def _owner_home_scope(self, owner_key: Optional[str]) -> Any: ...
        def _routing_data_locked(self) -> dict[str, Any]: ...
        def _routing_save_locked(self, *replaced: str) -> tuple[dict[str, Any], int]: ...
        def _persist_routing_data(self, data: dict[str, Any], generation: int) -> bool: ...
        def _save_entry(self, session_key: str, *, entry_data: Optional[dict[str, Any]] = None, lock_held: bool = False, revision: Optional[int] = None) -> bool: ...
        def _persist_entry_candidate(self, session_key: str, prepare_locked: Any, publish_locked: Any) -> bool: ...
        def _generate_session_key(self, source: SessionSource, key_source: Optional[SessionSource] = None) -> str: ...
        def _poisoned_route_owner(self, session_key: str, session_id: str) -> Optional[str]: ...
        def _recover_session_from_db(self, *, session_key: str, source: SessionSource, now: datetime, raise_on_lookup_error: bool = False) -> Optional[SessionEntry]: ...
        @staticmethod
        def _owner_route_entry(entry: Any, owner: str) -> Any: ...
        @staticmethod
        def _profile_from_session_key(session_key: Optional[str]) -> Optional[str]: ...
        def _local_receipt_target(self, entry: Optional[SessionEntry]) -> Optional[str]: ...
        def _route_reset_reason(self, entry: SessionEntry) -> Optional[str]: ...
        def _compression_tip_for_session_id(self, session_id: Optional[str], *, session_key: Optional[str] = None) -> Optional[str]: ...
        def _has_active_processes_safe(self, session_key: str, *, context: str) -> bool: ...
        def peek_session_id(self, session_key: str) -> Optional[str]: ...
