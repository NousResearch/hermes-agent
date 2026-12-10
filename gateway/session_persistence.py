"""SessionStore storage plumbing: per-profile storage interface handle resolution and the routing-index
load/save paths (state.db gateway_routing primary, sessions.json legacy mirror). Mixin split out of
``gateway/session.py``; bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import contextlib
import functools
import logging
import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from utils import atomic_json_write

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")

# "Nothing pinned" sentinel: lets the resolvers tell "resolve from the active scope" from a deliberate
# ``store._db = x`` (a store handle the readers use as is, or None for the JSONL fallback).
_DB_UNPINNED = object()

# Turn state a delegate route drops when it is handed back to its chat session (``_owner_route_entry``),
# and every field that hand-back rewrites.
OWNER_HAND_BACK_RESET: dict[str, Any] = dict(
    active_turn_token=None, active_turn_started_at=None, resume_pending=False, resume_reason=None,
    last_resume_marked_at=None, suspended=False)
_HAND_BACK_FIELDS = ("session_id", *OWNER_HAND_BACK_RESET)

# Minimum spacing between retries of a routing save that reached sessions.json but not state.db.
_ROUTING_DB_RETRY_INTERVAL_S = 5.0

# Self-documenting sentinel written first into sessions.json; "_" keys are skipped on load.
_SESSIONS_JSON_README = (
    "LEGACY MIRROR of the gateway routing index (the primary copy lives in the gateway_routing "
    "table in ~/.hermes/state.db). Maps messaging session keys (agent:main:<platform>:...) to "
    "active session IDs. This is NOT the session list. ALL sessions (CLI, TUI, and gateway) live "
    "in ~/.hermes/state.db and are shown by `hermes sessions list` and `/sessions`. Disable this "
    "file with `gateway.write_sessions_json: false` in config.yaml."
)


def authority_persistence(authority):
    """*authority*'s storage interface handle, the one it was built with."""
    return authority.persistence


def owner_rule():
    """The host data the store's owner rule reads (``OwnerRule``): this machine's owner subject, the dashboard
    sign-in providers whose stamps name that owner (a plugin-registered provider counts too), and every shipped
    messaging platform's label."""
    from gateway.owner_identity import _BUNDLED_LOGINS, host_owner_subject
    from hermes_cli.dashboard_auth.registry import list_session_providers
    from persistence.authority.vocabulary import OwnerRule
    return OwnerRule(host_subject=host_owner_subject(),
                     login_providers=_BUNDLED_LOGINS | {provider.name for provider in list_session_providers()},
                     messaging_labels=_messaging_labels())


@functools.lru_cache(maxsize=1)
def _messaging_labels():
    """Every platform Hermes ships: the enum and the bundled platform plugins. A runtime-registered catalog plugin
    (hermes-mobile's ``mobile``) is not in it: its rows are routed, which excludes them."""
    from gateway.config import Platform
    bundled, aliases = Platform._scan_bundled_plugin_platforms()
    return frozenset({platform.value for platform in Platform} | set(bundled) | set(aliases))


def _is_live_system_guard(exc: BaseException) -> bool:
    """Test-isolation guard: must stay a loud failure and is never cached."""
    return isinstance(exc, RuntimeError) and "live-system guard" in str(exc)


def _fails_only_on_platform(data: dict) -> bool:
    """*data* names a platform ``Platform()`` cannot resolve yet and parses once that name is a known one."""
    from gateway.config import Platform
    from gateway.session import SessionEntry
    origin = data.get("origin")
    name = origin.get("platform") if isinstance(origin, dict) else None
    try:
        Platform(name)
        return False  # resolvable (or missing): the row is broken some other way
    except (ValueError, TypeError):
        pass
    try:
        SessionEntry.from_dict(_with_platform(data, "local"))
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _with_platform(data: dict, name: str) -> dict:
    """*data* (a routing row) with its platform fields set to *name*."""
    return {**data, "platform": name, "origin": {**data["origin"], "platform": name}}


def _held_row_entry(data: dict):
    """A held row as a ``SessionEntry`` under a stand-in platform, for platform-independent checks."""
    from gateway.session import SessionEntry
    return SessionEntry.from_dict(_with_platform(data, "local"))


def _apply_to_held_row(data: dict, mutate) -> Optional[dict]:
    """Run a platform-independent whole-index verdict (turn-marker recovery or discard) on a held row now,
    through a stand-in platform, so it reaches the row on disk even if the process exits before the
    plugin registers. The new row, or None when *mutate* left it unchanged."""
    entry = _held_row_entry(data)
    if not mutate(entry):
        return None
    return _with_platform({**data, **entry.to_dict()}, data["origin"]["platform"])


@dataclass
class _WebhookRouteProjection:
    origin_key: str
    session_id: str
    destination_json: str
    # Until the cache publishes the move, every captured snapshot needs this projection.
    revision: int | None = None

    def follows(self, generation: int) -> bool:
        return self.revision is None or generation < self.revision


class SessionPersistenceMixin:
    """SessionStore storage plumbing: storage interface handle resolution and routing-index load/save."""

    if TYPE_CHECKING:
        sessions_dir: Path
        _lock: Any
        _entries: dict[str, Any]
        _loaded: bool
        _routing_db_loaded: bool
        _routing_fallback_baseline: Optional[dict[str, Any]]
        _session_owner_hints: dict[str, Any]
        def _lazy(self, name: str, factory: Any) -> Any: ...

    def retire_runtime_sessions(self, session_ids):
        """Publish committed retirement; durable fences reject delayed saves."""
        with self._lock:
            targets = set(session_ids)
            # Only a load or reconciliation pass reading rows off-lock can bring a retired route
            # back; a read that starts after this call sees the committed delete.
            if not self._loaded or getattr(self, "_reconcile_in_progress", False):
                self._lazy("_retired_during_load", set).update(targets)
            self._drop_routes_locked(self._route_keys_for_sessions_locked(targets))
            for sid in targets:
                self._session_owner_hints.pop(sid, None)

    def _route_keys_for_sessions_locked(self, session_ids) -> list[str]:
        """Every key routing to one of *session_ids*, live or held (platform not registered yet), once
        each. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        live = [key for key, entry in self._entries.items() if entry.session_id in session_ids]
        return list(dict.fromkeys(live + [key for key, data in held.items() if data["session_id"] in session_ids]))

    def _drop_routes_locked(self, keys) -> None:
        """Drop *keys* from the live index AND the held rows: a held copy left behind is written back by
        the next full save, so the route outlives its removal. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        key_revs = getattr(self, "_key_revisions", None)
        fences = getattr(self, "_key_persistence_fences", None)
        for key in keys:
            self._entries.pop(key, None)
            held.pop(key, None)
            if key_revs is not None:
                key_revs.pop(key, None)
            if fences is not None:
                fences.pop(key, None)

    def fence_retired_routes(self, session_ids, *, namespace, expiring=()) -> None:
        """Durably retire *session_ids* in the routing index's own database (fences + route
        drop in one transaction). A delete committed in another profile's store fences only that
        store; the shared index lives in the launch home, so its saves need the fence here too,
        keyed by the deleting profile's routing *namespace* (``retire_gateway_routes``).
        Raises when the routing store cannot take the fence: the delete must not report success."""
        store = self._routing_persistence
        if store is None:
            raise RuntimeError("routing store unavailable for deletion fence")
        store.routing.fence_retired_routes(session_ids, namespace=namespace, expiring=expiring)

    def strip_retired_mirror_routes(self, session_ids=None) -> None:
        """Drop from an existing sessions.json every route a routing save now skips as retired
        (``route_retired``, the check ``replace_gateway_routing_entries`` applies), only those naming
        *session_ids* when given. Runs whatever ``write_sessions_json`` says and never creates the
        file: the mirror is derived, and a retired route left in it would come back through the
        next start's legacy import once a prune's fence ages out."""
        store = self._routing_persistence
        sessions_file = self.sessions_dir / "sessions.json"
        if store is None or not sessions_file.exists():
            return
        targets = None if session_ids is None else set(session_ids)
        with self._lazy("_save_lock", threading.Lock):  # never interleaves with a full save's write
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            kept = {}
            for key, entry in data.items():
                sid = entry.get("session_id") if isinstance(entry, dict) else None
                if (key.startswith("_") or not isinstance(sid, str) or (targets is not None and sid not in targets)
                        or not store.routing.route_retired(key, json.dumps({"session_id": sid}))):
                    kept[key] = entry
            if len(kept) < len(data):
                atomic_json_write(sessions_file, kept, mode=0o600)

    def _open_persistence_for_active_scope(self, home: Optional[Path] = None):
        """Storage interface handle for the active profile scope's store. ``home`` pins the profile;
        otherwise the scope follows the context-local HERMES_HOME (resolved per call so multiplexed
        profiles reach their own store). Handles are cached per profile folder; failed opens enter
        a bounded backoff during which callers get None and keep using the JSONL fallback.

        Resolving here rather than once in ``__init__`` is the whole fix for #88532: it lets the scoping
        that the multiplexed inbound path already performs actually reach session storage.
        """
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence, profile_scope

        scope = profile_scope(home=Path(home) if home is not None else Path(get_hermes_home()))

        def _open():
            try:
                return open_persistence(scope, eager=True)
            except Exception as e:
                if not _is_live_system_guard(e):
                    print(f"[gateway] Warning: SQLite session store unavailable, falling back to JSONL: {e}")
                raise

        return self._db_handle_cache.get(scope.profile_dir, _open, non_cacheable=_is_live_system_guard)

    def _pinned_db(self):
        """Return the explicitly pinned DB (``store._db = x``), else ``_DB_UNPINNED``."""
        return getattr(self, "_db_pinned", _DB_UNPINNED)

    @property
    def _db(self):
        """The store pinned with ``store._db = x``, else None. A pin holds for every later read (tests install
        one, or disable storage with ``store._db = None``): the readers use a pinned store handle as is, and any
        other pin gives them no handle; unpinned it is None, and readers resolve the scope's handle per call so a
        multiplexed profile's writes reach its own store."""
        pinned = self._pinned_db()
        return None if pinned is _DB_UNPINNED else pinned

    @_db.setter
    def _db(self, value) -> None:
        self._db_pinned = value

    def _scoped_persistence(self):
        """The storage interface handle for the active scope: a pinned store's own, else the cached handle on
        the scope's ``state.db`` (None while its open fails)."""
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        return self._open_persistence_for_active_scope()

    @property
    def _routing_persistence(self):
        """The storage interface handle on the one store that owns the routing index, whatever scope is
        active. ``_entries`` is one flat dict holding every profile's keys, so it must persist to ONE file
        (``_routing_home``), not whichever profile is scoped — otherwise a mid-turn rewrite and the unscoped
        startup load see different copies and crash markers under a secondary profile go unrecovered. A
        pinned store still wins; bare test instances lacking the handle cache report none.

        Resolving it from the active scope made that file whichever profile happened to be scoped at the
        time: a whole-index rewrite during one profile's turn copied every other profile's routing rows into
        that profile's store, and startup — which runs unscoped — then loaded a different copy than the one
        the last writer produced. See #66887.
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        home = getattr(self, "_routing_home", None)
        try:
            if home is None:
                return self._open_persistence_for_active_scope()
            return self._open_persistence_for_active_scope(home=home)
        except (AttributeError, RuntimeError):  # a bare instance without the cache, or the live-system guard
            return None

    def _named_profile_for_key(self, session_key: Optional[str]) -> Optional[str]:
        """The non-default profile that owns *session_key*, or None (ambient store is authoritative:
        multiplexing off, or legacy ``agent:main``). Deliberately does NOT cover "that profile has
        no directory" — ownership and resolvability are separate questions for ``_persistence_for_key``."""
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        profile = self._profile_from_session_key(session_key)
        return None if not profile or profile == "default" else profile

    def _profile_home_for_key(self, session_key: Optional[str]) -> Optional[Path]:
        """HERMES_HOME of the profile owning *session_key*, or None (no named owner or
        unresolvable)."""
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            return None
        cache = self._profile_home_cache
        if profile in cache:
            return cache[profile]
        home: Optional[Path] = None
        try:
            from hermes_cli.profiles import get_profile_dir, profile_exists
            if profile_exists(profile):
                home = Path(get_profile_dir(profile))
        except Exception as exc:
            logger.debug("Could not resolve profile home for %r: %s", session_key, exc)
            home = None
        # Only hits are memoized: a profile directory can be provisioned *after* startup (enrollment
        # bridge), and a cached miss would pin that profile's rows to the ambient store for life.
        if home is not None:
            cache[profile] = home
        return home

    def _persistence_for_key(self, session_key: Optional[str]):
        """The storage interface handle on the store holding *session_key*'s rows, whatever scope is
        active (the owning profile is encoded in the key). The active scope follows the ambient
        HERMES_HOME that only the inbound message path installs; unscoped background work (expiry
        watcher) would otherwise write profile rows into the ROOT store until the stale-route self-heal
        drops a live conversation.

        Background work runs unscoped while operating on every profile's keys out of the single process-wide
        ``_entries`` dict — ``_session_housekeeping_watcher`` is the clearest case — so it reads and writes the
        ROOT store for rows that actually live under ``profiles/<name>/state.db``. The two writers then
        drift apart on the same logical session until the routing index disagrees with the row and the
        #54878 self-heal drops a live conversation (#66887).
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            # Default-profile (``agent:main``) rows belong to the launch home, not to whichever
            # profile's scope happens to be active: a scoped drain tick or cron mirror touching a
            # default chat used to write its rows into the secondary's store (#102157's picture).
            routing_home = getattr(self, "_routing_home", None)
            if routing_home is None or not getattr(self.config, "multiplex_profiles", False):
                return self._open_persistence_for_active_scope()
            try:
                return self._open_persistence_for_active_scope(home=routing_home)
            except (AttributeError, RuntimeError):
                return None
        home = self._profile_home_for_key(session_key)
        if home is None:
            # Falling back to the ambient store would split ONE session identity across two
            # physical stores — fail closed; callers already handle a missing store.
            logger.warning(
                "gateway.session: profile %r has no resolvable home (key %r); refusing to fall "
                "back to the ambient store", profile, session_key)
            return None
        try:
            return self._open_persistence_for_active_scope(home=home)
        except (AttributeError, RuntimeError):
            return None  # degrades to the JSONL fallback, as a failed open does

    def _owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]:
        """The routing key that owns *session_id*, or None. The published index is authoritative;
        ``_session_owner_hints`` covers the window where ownership is proven but routing not yet
        published. Deliberately lock-free: several callers already hold ``_lock``."""
        if not session_id:
            return None
        try:
            for entry in list(self._entries.values()):
                if entry.session_id == session_id:
                    return entry.session_key
        except Exception:
            pass  # bare stores / foreign entry objects in suites
        return (getattr(self, "_session_owner_hints", None) or {}).get(session_id)

    def _persistence_for_session_id(self, session_id: Optional[str]):
        """The storage interface handle on the store holding *session_id*'s row (owner from the index or a
        pre-published hint; unknown ids fall back to the ambient store)."""
        if not session_id:
            return self._scoped_persistence()
        return self._persistence_for_key(self._owner_key_for_session_id(session_id))

    @property
    def persistence(self):
        """The storage interface handle for the active profile scope, one per profile, opened on first
        use and closed by ``close_all_db_handles``; None while ``_db`` is pinned or while the handle cannot open
        (the cache's backoff decides when the next read tries again)."""
        if self._pinned_db() is not _DB_UNPINNED:
            return None
        return self._open_persistence_for_active_scope()

    def _persistence_beside(self, db):
        """The storage interface handle of *db* (a pinned store): *db* itself when it is one, else None."""
        from persistence_assembly import Persistence
        return db if isinstance(db, Persistence) else None

    def close_all_db_handles(self) -> None:
        """Close every storage interface handle this store opened (one per profile). Closing only the active scope's
        would strand secondary profiles' stores with their WAL lock held ('database is locked' on restart). A pinned
        store is the pinner's."""

        def _close(handle) -> None:
            try:
                handle.close()
            except Exception as exc:
                logger.debug("Storage handle close error during handle sweep: %s", exc)

        self._db_handle_cache.close_all(_close)

    def _ensure_loaded(self) -> None:
        """Load sessions index (and reconcile fallback loads) without holding ``_lock`` across I/O."""
        with self._lock:
            if self._loaded and (getattr(self, "_routing_db_loaded", False)
                                 or getattr(self, "_routing_fallback_baseline", None) is None):
                self._promote_held_routes_locked()
                if not self._routing_db_retry_due():
                    return
        with self._lazy("_load_lock", threading.Lock):
            with self._lock:
                loaded = self._loaded
                db_loaded = getattr(self, "_routing_db_loaded", False)
                baseline = getattr(self, "_routing_fallback_baseline", None)
                settled = loaded and (db_loaded or baseline is None)
                if settled:
                    self._promote_held_routes_locked()
                    if not self._routing_db_retry_due():
                        return
            if not loaded:
                self._cold_load_unlocked()
            elif not settled:
                self._reconcile_recovered_routing_unlocked()
            else:
                self._retry_routing_db_sync_unlocked()

    def _retry_routing_db_sync_unlocked(self) -> None:
        """Write the index to state.db again after a save that reached only sessions.json (a failed
        replace or fence write-back, or a reconciled /stop). Caller holds ``_load_lock``."""
        if self._routing_persistence is None:
            return
        with self._lock:
            data, generation = self._snapshot_routing_locked()
        try:
            self._persist_routing_data(data, generation)
        except Exception as exc:
            logger.warning("gateway.session: routing retry to state.db failed: %s", exc, exc_info=True)

    def _cold_load_unlocked(self) -> None:
        """Perform initial routing load, legacy mirror import, origin healing, and stale pruning
        outside ``_lock``, then publish atomically under ``_lock``. Caller holds ``_load_lock``."""
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        loaded_entries: dict[str, Any] = {}
        loaded_held: dict[str, Any] = {}
        db_load_succeeded = self._load_routing_rows_into(loaded_entries, loaded_held)
        db_had_entries = db_load_succeeded and bool(loaded_entries)
        mirror_retired = self._import_legacy_sessions_json_into(loaded_entries, loaded_held, db_had_entries)
        self._heal_missing_origins(loaded_entries.values())
        # Capture fallback baseline BEFORE stale pruning/recovery so pruned or repointed fallback
        # routes still read as local edits if state.db recovers later (#162131).
        pre_prune_baseline = (
            None
            if db_load_succeeded
            else {**loaded_held, **{key: entry.to_dict() for key, entry in loaded_entries.items()}}
        )
        with self._lock:
            if self._loaded:
                self._promote_held_routes_locked()
                return
        deferred_reopens: list[tuple[str, str]] = []
        pre_prune_entries = dict(loaded_entries)
        stale_keys, recovered_keys = self._prune_stale_entries_dict(
            loaded_entries, loaded_held, defer_reopens=deferred_reopens)
        needs_save = bool((mirror_retired and db_load_succeeded) or stale_keys or recovered_keys)
        save_data = None
        save_gen = 0
        reopens_to_run: list[tuple[str, str]] = []
        with self._lock:
            if self._loaded:
                self._promote_held_routes_locked()
                return
            retired_ids = getattr(self, "_retired_during_load", None) or set()
            moved_routes = getattr(self, "_moved_during_load", None) or set()
            binding = getattr(self, "_binding_webhook_routes", ())
            held = self._lazy("_unparsed_routes", dict)
            for key, entry in loaded_entries.items():
                if (entry.session_id not in retired_ids
                        and (key, entry.session_id) not in moved_routes
                        and key not in binding):
                    self._entries.setdefault(key, entry)
            for key, data in loaded_held.items():
                sid = data.get("session_id")
                if (sid not in retired_ids and (key, sid) not in moved_routes
                        and key not in binding and key not in self._entries):
                    held.setdefault(key, data)
            reopens_to_run = [
                (k, owner) for k, owner in deferred_reopens
                if owner not in retired_ids and self._entries.get(k) is loaded_entries.get(k)
            ]
            # The routes already name their owners; until each reopen lands, the owner's row still
            # reads as ended, so routing must not self-heal the route away from it.
            self._lazy("_rows_pending", set).update(owner for _, owner in reopens_to_run)
            handed_back = {k: (loaded_entries[k], {f: getattr(loaded_entries[k], f) for f in _HAND_BACK_FIELDS})
                           for k, _ in reopens_to_run}
            retired_ids.clear()  # this pass has filtered its rows; later reads see the deletes
            moved_routes.clear()
            self._loaded = True
            self._routing_db_loaded = db_load_succeeded
            self._routing_fallback_baseline = pre_prune_baseline
            self._promote_held_routes_locked()
            if needs_save:
                save_data = self._routing_data_locked()
                save_gen = self._next_full_snapshot_generation_locked()
        if self._reopen_handed_back_owners_unlocked(reopens_to_run, handed_back, pre_prune_entries) and save_data is not None:
            with self._lock:
                save_data = self._routing_data_locked()
                save_gen = self._next_full_snapshot_generation_locked()
        if needs_save and save_data is not None:
            self._persist_routing_data(save_data, save_gen)
        if mirror_retired and db_load_succeeded and not getattr(self, "_write_sessions_json", True):
            try:
                self.strip_retired_mirror_routes()
            except Exception:
                logger.warning("gateway.session: could not strip retired routes from sessions.json", exc_info=True)

    def _reopen_handed_back_owners_unlocked(self, reopens, handed_back, delegate_entries) -> bool:
        """Reopen each owner row a cold load handed a delegate route back to (*reopens*: key, owner),
        off ``_lock``. A failed reopen puts the route back on its delegate child, as state.db has it, so
        the next message retries the hand-back instead of forking a new chat. True when one failed."""
        failed = []
        for key, owner in reopens:
            store = self._persistence_for_key(key)
            try:
                if store is not None:
                    store.sessions.reopen(owner)
            except Exception as exc:
                logger.warning("gateway.session: could not reopen %s to hand route %r back; keeping its "
                               "delegate route for a retry: %s", owner, key, exc, exc_info=True)
                failed.append(key)
        if not reopens:
            return False
        with self._lock:
            for key in failed:
                published, handed = handed_back[key]
                if self._entries.get(key) is not published:
                    continue
                # Undo only the hand-back on the published entry: a setting changed on it while the
                # reopen ran (model, /yolo, a /stop) is newer than either copy and stays.
                for field, value in handed.items():
                    if getattr(published, field) == value:
                        setattr(published, field, getattr(delegate_entries[key], field))
            pending = self._lazy("_rows_pending", set)
            for _, owner in reopens:
                pending.discard(owner)
        return bool(failed)

    def _reconcile_recovered_routing_unlocked(self) -> None:
        """Reconcile a fallback-only startup load against a recovered state.db outside ``_lock``.
        Caller holds ``_load_lock``."""
        store = self._routing_persistence
        if store is None:
            return
        with self._lock:
            self._reconcile_in_progress = True
        try:
            self._reconcile_durable_rows_unlocked(store)
        finally:
            with self._lock:
                self._reconcile_in_progress = False
                retired = getattr(self, "_retired_during_load", None)
                if retired:
                    retired.clear()
                moved = getattr(self, "_moved_during_load", None)
                if moved:
                    moved.clear()

    def _reconcile_durable_rows_unlocked(self, store) -> None:
        """Read *store*'s routing rows and merge them over the fallback baseline. Caller holds
        ``_load_lock`` and has marked the reconciliation pass in progress."""
        try:
            durable = store.routing.load_routing_entries(routing_scope=self._routing_scope())
        except Exception as exc:
            logger.warning("gateway.session: recovered state.db routing load failed: %s", exc, exc_info=True)
            return
        parsed: list[tuple[str, Any, str]] = []
        parsed_entries = []
        for key, entry_json in durable.items():
            durable_entry = self._routing_entry_from_json(key, entry_json)
            parsed.append((key, durable_entry, entry_json))
            if durable_entry is not None:
                parsed_entries.append(durable_entry)
        self._heal_missing_origins(parsed_entries)
        durable_rows = self._parsed_routing_rows(durable)
        with self._lock:
            missing_entries = [(k, e.session_id, e) for k, e in self._entries.items() if e.origin is None]
        healed_fallback: dict[str, tuple[str, Any]] = {}
        for key, sid, entry in missing_entries:
            origin = self._stored_origin(entry)
            if origin is not None:
                healed_fallback[key] = (sid, origin)
        save = None
        with self._lock:
            merged = self._merge_recovered_routing_locked(parsed)
            if merged:
                for key, (sid, origin) in healed_fallback.items():
                    live = self._entries.get(key)
                    if live is not None and live.session_id == sid and live.origin is None:
                        live.origin = origin
            self._promote_held_routes_locked()
            if merged and self._routing_data_locked() != durable_rows:
                save = self._routing_data_locked(), self._next_full_snapshot_generation_locked()
        if save is not None:
            # Local changes kept over the recovered rows (a /stop during the outage) reached only the
            # mirror: write them to state.db, or the next start loads the older rows back. A failed
            # write leaves ``_routing_db_sync_pending`` set, so a later ``_ensure_loaded`` retries it.
            try:
                saved = self._persist_routing_data(*save)
            except Exception as exc:
                saved = False
                logger.warning("gateway.session: could not persist routing reconciled after state.db "
                               "recovery: %s", exc, exc_info=True)
            if not saved:
                with self._lazy("_save_lock", threading.Lock):
                    self._mark_routing_db_sync(failed=True)

    @staticmethod
    def _parsed_routing_rows(rows: dict[str, str]) -> dict[str, Any]:
        """*rows* (gateway_routing JSON by key) decoded; an undecodable row maps to None."""
        parsed: dict[str, Any] = {}
        for key, entry_json in rows.items():
            try:
                parsed[key] = json.loads(entry_json)
            except ValueError:
                parsed[key] = None
        return parsed

    def _merge_recovered_routing_locked(self, parsed: list[tuple[str, Any, str]]) -> bool:
        """Apply already-parsed durable rows against the fallback baseline. Lock held. Returns
        True when reconciliation ran."""
        baseline = getattr(self, "_routing_fallback_baseline", None)
        if getattr(self, "_routing_db_loaded", False) or baseline is None:
            return False
        retired_ids = getattr(self, "_retired_during_load", None) or set()
        moved_routes = getattr(self, "_moved_during_load", None) or set()
        binding = getattr(self, "_binding_webhook_routes", ())
        current = self._routing_data_locked()
        held = self._lazy("_unparsed_routes", dict)
        for key, durable_entry, entry_json in parsed:
            if key in binding:
                continue
            if durable_entry is None:
                if retired_ids or moved_routes:
                    with contextlib.suppress(ValueError):
                        raw = json.loads(entry_json)
                        sid = raw.get("session_id") if isinstance(raw, dict) else None
                        if sid in retired_ids or (key, sid) in moved_routes:
                            continue
                if key not in self._entries and (
                        key not in baseline or (key in held and held[key] == baseline[key])):
                    self._keep_unparsed_route(key, entry_json, held=held)
                continue
            if durable_entry.session_id in retired_ids or (key, durable_entry.session_id) in moved_routes:
                continue
            if key not in baseline:
                self._entries.setdefault(key, durable_entry)
            elif key not in current:
                continue
            elif current[key] == baseline[key]:
                self._entries[key] = durable_entry
                held.pop(key, None)
        if retired_ids:
            retired_ids.clear()
        if moved_routes:
            moved_routes.clear()
        self._routing_db_loaded = True
        self._routing_fallback_baseline = None
        # Snapshots numbered up to here were taken before these rows were merged in.
        self._db_replace_floor = getattr(self, "_routing_generation", 0)
        return True

    def _entry_locked(self, session_key: str) -> Optional[SessionEntry]:
        """Load the index and return the entry for *session_key*. Lock held."""
        self._ensure_loaded_locked()
        if session_key in getattr(self, "_binding_webhook_routes", ()):
            return None
        return self._entries.get(session_key)

    def _routing_scope(self) -> str:
        """Namespace for this store's gateway_routing rows: the resolved sessions_dir, so stores
        with different dirs never share entries."""
        try:
            return str(Path(self.sessions_dir).resolve())
        except Exception:
            return str(self.sessions_dir)

    @staticmethod
    def _chat_labels_meta_key(platform, scope_id, chat_id) -> str:
        return f"gateway_chat_labels:{getattr(platform, 'value', platform)}:{scope_id or ''}:{chat_id}"

    def record_chat_labels(self, source: SessionSource) -> bool:
        """Persist *source*'s ``chat_name`` / ``chat_topic`` as the chat's current labels, at the
        moment they are observed; True once written. A session origin cannot answer "what is this
        chat called now": it is written when its session is created, which can be after a newer
        observation (a delayed first turn), and a reset inherits it under a fresh ``created_at``.

        False when there is no database handle right now (open failed, backoff, JSONL fallback):
        nothing was written, so the caller must not treat these labels as recorded."""
        store = self._routing_persistence
        if store is None:
            return False
        store.state_meta.set(self._chat_labels_meta_key(source.platform, source.scope_id, source.chat_id),
                             json.dumps([source.chat_name, source.chat_topic]))
        return True

    def chat_labels(self, platform, scope_id, chat_id) -> Optional[tuple]:
        """The ``(chat_name, chat_topic)`` last recorded for a chat, or None when none was. Raises
        when the store cannot be read, including when there is no database handle right now:
        "unreadable now" is not "never labelled"."""
        store = self._routing_persistence
        if store is None:
            raise LookupError("session database unavailable")
        raw = store.state_meta.get(self._chat_labels_meta_key(platform, scope_id, chat_id))
        if not raw:
            return None
        chat_name, chat_topic = json.loads(raw)
        return chat_name, chat_topic

    def _load_routing_rows_into(self, entries: dict[str, Any], held: dict[str, Any]) -> bool:
        """Load state.db routing entries into *entries*/*held*; False when unavailable or failed."""
        store = self._routing_persistence
        if store is None:
            return False
        try:
            for key, entry_json in store.routing.load_routing_entries(routing_scope=self._routing_scope()).items():
                entry = self._routing_entry_from_json(key, entry_json)
                if entry is not None:
                    entries[key] = entry
                else:
                    self._keep_unparsed_route(key, entry_json, held=held)
            return True
        except Exception as e:
            logger.warning("gateway.session: state.db routing load failed: %s", e, exc_info=True)
            return False

    def _load_routing_rows_locked(self) -> bool:
        """Load state.db routing entries into ``_entries``; False when there is no loader or the
        load failed (warned). Lock held."""
        return self._load_routing_rows_into(self._entries, self._lazy("_unparsed_routes", dict))

    def _keep_unparsed_route(self, key: str, entry_json: str, *, held: Optional[dict[str, Any]] = None) -> None:
        """Hold a row that fails to parse ONLY because its platform's plugin is not registered (installed
        after boot, a secondary profile's, not installed yet), so the next full save writes it back instead
        of deleting it and a later start that has the plugin loads it. A row broken any other way is not
        held: it stays skipped and a valid sessions.json copy can still replace it."""
        with contextlib.suppress(ValueError):
            data = json.loads(entry_json)
            if isinstance(data, dict) and data.get("session_id") and _fails_only_on_platform(data):
                target = held if held is not None else self._lazy("_unparsed_routes", dict)
                target[key] = data

    def _promote_held_routes_locked(self) -> None:
        """Move a held row into the live index once its platform resolves (a multiplexed profile's plugin
        registers after the index loaded), so its own state (/stop's ``suspended``, ``resume_pending``) applies
        on the next lookup instead of a recovered entry replacing it; drop a held copy whose key the live
        index already owns, so a later prune or delete of that entry cannot restore it. A promoted row already
        carries every whole-index verdict given while it was held (``_update_all_entries_locked``). Lock held."""
        from gateway.config import Platform
        held = getattr(self, "_unparsed_routes", None) or {}
        for key, data in list(held.items()):
            if key not in self._entries:
                if data["origin"].get("platform") not in Platform._value2member_map_:
                    continue  # still unregistered: no registry lookup per call
                entry = self._routing_entry_from_json(key, json.dumps(data))
                if entry is None:
                    continue
                self._entries[key] = entry
            del held[key]

    @staticmethod
    def _routing_entry_from_json(key: str, entry_json: str) -> Optional[SessionEntry]:
        """Parse one gateway_routing row; None (with a warning) when invalid."""
        from gateway.session import SessionEntry
        try:
            entry_data = json.loads(entry_json)
            if isinstance(entry_data, dict):
                return SessionEntry.from_dict(entry_data)
        except (ValueError, KeyError, TypeError) as e:
            logger.warning("Skipping invalid routing entry %r: %s", key, e)
        return None

    def _ensure_loaded_locked(self) -> None:
        """Load the routing index (lock held). state.db ``gateway_routing`` is primary;
        sessions.json is the legacy import for keys the DB lacks (persisted on the next _save).

        Read order (#9006 follow-up): the ``gateway_routing`` table in state.db is the primary source;
        sessions.json is the legacy import path for pre-migration installs (its entries are folded in for
        keys the DB doesn't have, then persisted to the DB on the next _save).
        """
        if self._loaded:
            owes_save = self._reconcile_recovered_routing_locked()
            self._promote_held_routes_locked()
            # A failed write leaves ``_routing_db_sync_pending`` set for a later call to retry.
            if owes_save:
                self._save()
            elif self._routing_db_retry_due() and self._routing_persistence is not None:
                try:
                    self._save()
                except Exception as exc:
                    logger.warning("gateway.session: routing retry to state.db failed: %s", exc, exc_info=True)
            return
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        db_load_succeeded = self._load_routing_rows_locked()
        db_had_entries = db_load_succeeded and bool(self._entries)
        mirror_retired = self._import_legacy_sessions_json(db_had_entries)
        self._loaded = True
        self._routing_db_loaded = db_load_succeeded
        # Heal before the fallback baseline: a heal after it reads as a caller edit, and recovery
        # would then keep the stale mirror entry over the newer DB row.
        self._heal_missing_origins(self._entries.values())
        self._routing_fallback_baseline = None if db_load_succeeded else self._routing_data_locked()
        if mirror_retired and db_load_succeeded:
            # Rewrite the mirror while the fences that kept those routes out still hold: a prune's
            # ages out, and the import would then restore the retired route.
            self._save()
            if not getattr(self, "_write_sessions_json", True):
                # That save left an existing mirror as it was: strip the routes from it directly,
                # or every later start imports them again.
                try:
                    self.strip_retired_mirror_routes()
                except Exception:
                    logger.warning("gateway.session: could not strip retired routes from sessions.json", exc_info=True)
        # A hard crash skips graceful shutdown and leaves sessions.json pointing at ended sessions.
        self._prune_stale_sessions_locked()

    def _heal_missing_origins(self, entries) -> None:
        for entry in entries:
            if entry.origin is None:
                entry.origin = self._stored_origin(entry)

    def _stored_origin(self, entry: SessionEntry) -> Optional[SessionSource]:
        """*entry*'s messaging source rebuilt from its conversation row, if it still routes to the
        entry's key. A routing entry persisted without an origin (#146696) otherwise leaves restart
        resume, route recovery and wakes nothing to route by until the chat speaks again. Local and
        API routes are left alone: their receipts, not the row, name their owner."""
        import sqlite3

        from gateway.session_route_recovery import _messaging_platform, _row_source
        from persistence.core.errors import STORE_FAILURES
        store = self._persistence_for_key(entry.session_key)
        try:
            row = store.sessions.get(entry.session_id) if store is not None else None
        except (sqlite3.Error, *STORE_FAILURES):
            return None
        platform = row and _messaging_platform(entry.platform.value if entry.platform else row.source)
        source = _row_source(row, platform, self._named_profile_for_key(entry.session_key)) if platform else None
        if source is None or source.platform != platform:
            return None
        return source if self._generate_session_key(source) == entry.session_key else None

    def _import_legacy_sessions_json_into(
        self, entries: dict[str, Any], held: dict[str, Any], db_had_entries: bool,
    ) -> int:
        """Legacy import: sessions.json fills only keys *entries*/*held* lack. Returns how many
        mirror entries it skipped as retired routes."""
        from gateway.session import SessionEntry
        sessions_file = self.sessions_dir / "sessions.json"
        retired = 0
        if not sessions_file.exists():
            return retired
        try:
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            imported = 0
            for key, entry_data in data.items():
                # "_"-prefixed keys are sentinels (e.g. "_README"), not entries.
                # A held unparsed DB row is the newer copy too (state.db first).
                if key.startswith("_") or key in entries or key in held:
                    continue
                if not isinstance(entry_data, dict):  # corrupt file must not abort the whole load
                    logger.warning(
                        "Skipping invalid session entry %r: expected dict, got %s", key,
                        type(entry_data).__name__)
                    continue
                try:
                    store = self._routing_persistence
                    if store is not None and store.routing.route_retired(key, json.dumps(
                            {'session_id': entry_data['session_id']})):
                        retired += 1
                        continue
                    entries[key] = SessionEntry.from_dict(entry_data)
                    imported += 1
                except (ValueError, KeyError, TypeError) as e:
                    logger.warning("Skipping invalid session entry %r: %s", key, e)
                    self._keep_unparsed_route(key, json.dumps(entry_data), held=held)
            if imported and db_had_entries:
                logger.info(
                    "gateway.session: imported %d legacy sessions.json entr%s missing from "
                    "state.db routing table", imported, "y" if imported == 1 else "ies")
        except Exception as e:
            logger.warning("gateway.session: failed to load legacy sessions.json: %s", e, exc_info=True)
        return retired

    def _import_legacy_sessions_json(self, db_had_entries: bool) -> int:
        """Legacy import: sessions.json fills only keys the DB lacks. Lock held."""
        return self._import_legacy_sessions_json_into(
            self._entries, self._lazy("_unparsed_routes", dict), db_had_entries)

    def _prune_stale_entries_dict(
        self, entries: dict[str, Any], held: dict[str, Any],
        *, defer_reopens: Optional[list[tuple[str, str]]] = None,
    ) -> tuple[list[str], int]:
        """Evaluate stale routing entries in *entries* against state.db; returns ``(stale_keys, recovered_keys)``."""
        if not entries:
            return [], 0
        stale_keys: list[str] = []
        recovered_keys = 0
        try:
            for key, entry in list(entries.items()):
                # Ask the store that owns the key, not the ambient handle, or a live
                # secondary-profile session gets pruned on the root copy.
                store = self._persistence_for_key(key)
                if store is None:
                    continue
                row = store.sessions.get(entry.session_id)
                if row is None or row.end_reason is None:
                    continue
                verdict = self._stale_entry_verdict(key, entry, row, defer_reopens=defer_reopens)
                if verdict == "prune":
                    stale_keys.append(key)
                elif verdict is not None:
                    entries[key] = verdict
                    recovered_keys += 1
        except Exception as exc:
            logger.warning("gateway.session: stale-entry pruning skipped due to DB error: %s", exc, exc_info=True)
            return [], 0
        for key in stale_keys:
            entries.pop(key, None)
            held.pop(key, None)
        return stale_keys, recovered_keys

    def _prune_stale_sessions_locked(self) -> None:
        """Remove routing entries whose session has ended in state.db (startup, lock held). Stale ==
        ``end_reason IS NOT NULL``; rows absent from the DB are kept; a ``None`` DB handle is a
        no-op; DB errors are non-fatal."""
        stale_keys, recovered_keys = self._prune_stale_entries_dict(
            self._entries, self._lazy("_unparsed_routes", dict))
        if stale_keys or recovered_keys:
            self._save()

    def _stale_entry_verdict(self, key: str, entry, row, *, defer_reopens: Optional[list[tuple[str, str]]] = None):
        """For a routing entry whose row has ended: ``"prune"``, a replacement entry (repoint), or
        None (keep as-is)."""
        from gateway.session_lifecycle import _now
        local_target = self._local_receipt_target(entry)
        if local_target is not None:
            # The authority's receipt names the route's target (a compression child after a
            # split); its first admitted turn reopens a stamped row. A peer-row recovery here
            # adopted an empty, never-admitted replacement instead (#140642).
            if local_target == entry.session_id:
                return None
            import copy
            repointed = copy.copy(entry)
            repointed.session_id = local_target
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to its local receipt target %s", key, entry.session_id,
                row.end_reason, local_target)
            return repointed
        recovered_entry = None
        from gateway.session_lifecycle import is_delegate_child_row
        if (entry.origin is not None and is_delegate_child_row(row.as_session_row())
                and not self._route_reset_reason(entry)):
            # A route a finished delegate child took over goes back to the chat it was taken from, as
            # the same entry retargeted. A failed proof read or reopen raises into the caller, which
            # keeps every route this boot.
            owner = self._poisoned_route_owner(key, entry.session_id)
            if owner is not None:
                if defer_reopens is not None:
                    defer_reopens.append((key, owner))
                else:
                    self._persistence_for_key(key).sessions.reopen(owner)
                restored = self._owner_route_entry(entry, owner)
                logger.warning("gateway.session: route %r was taken over by delegate session %s; handed "
                               "back to its chat session %s", key, entry.session_id, owner)
                return restored
        if entry.origin is not None:
            try:
                recovered_entry = self._recover_session_from_db(
                    session_key=key, source=entry.origin, now=_now(), raise_on_lookup_error=True)
            except Exception as exc:
                # Indeterminate: keep the only routing handle.
                logger.debug(
                    "gateway.session: recovery lookup failed for stale sessions.json entry %r -> "
                    "%s: %s", key, entry.session_id, exc)
                return None
        # Compression-ended parent with a newer live child for the same peer: repoint instead of
        # dropping, or queued/resume-pending work vanishes until the next message.
        if recovered_entry is not None and recovered_entry.session_id != entry.session_id:
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to recovered %s", key, entry.session_id, row.end_reason,
                recovered_entry.session_id)
            if entry.prompt_pin and (
                self._compression_tip_for_session_id(entry.session_id, session_key=key) == recovered_entry.session_id
            ):
                # The compression child continues this conversation: its internal turns keep the
                # pinned system bytes (the rebuilt entry is minimal and would drop them).
                recovered_entry.prompt_pin = entry.prompt_pin
            return recovered_entry
        # Same-id recovery == successful resume: keep the ORIGINAL entry object (the recovered one
        # is rebuilt minimal and would drop counters, model_override, resume markers, metadata).
        # A non-None recovery with the SAME session id is a successful resume (all recovery gates passed,
        # row reopened): keep the routing entry — it is proven valid, not a dead route (#95957). Nothing in
        # sessions.json changes, so no save is needed for this branch.
        if recovered_entry is not None:
            logger.info(
                "gateway.session: reopened ended session %s for sessions.json entry %r "
                "(end_reason=%r); keeping route", entry.session_id, key, row.end_reason)
            return None
        logger.warning(
            "gateway.session: pruning stale sessions.json entry %r -> %s (end_reason=%r); left by "
            "a crashed gateway", key, entry.session_id, row.end_reason)
        return "prune"

    def _entries_as_dicts(self) -> dict[str, Any]:
        """Serializable snapshot of ``_entries``. Lock held."""
        return {key: entry.to_dict() for key, entry in self._entries.items()}

    def move_webhook_route(self, persistence, claim, source, destination_key, transport_profile):
        """Reserve both lanes against get-or-create without waiting under a memory lock."""
        keys = (claim["origin_key"], destination_key)
        inflight_lock = self._lazy("_inflight_lock", threading.Lock)
        flights = self._lazy("_inflight_sessions", dict)
        with inflight_lock:
            if any(key in flights for key in keys):
                return False
            flights.update(dict.fromkeys(keys))
        try:
            return self._bind_webhook_routes(persistence, claim, source, destination_key, transport_profile)
        finally:
            with inflight_lock:
                for key in keys:
                    del flights[key]

    def _bind_webhook_routes(self, persistence, claim, source, destination_key, transport_profile):
        origin_key, session_id = claim["origin_key"], claim["session_id"]
        with self._lock:
            entry = self._entries.get(origin_key)
            if (entry is None or entry.session_id != session_id or entry.active_turn_token
                    or destination_key in self._entries
                    or destination_key in getattr(self, "_unparsed_routes", ())):
                return False
            moved = replace(entry, session_key=destination_key, origin=source, chat_type=source.chat_type,
                            platform=source.platform, transport_profile=transport_profile,
                            display_name=source.chat_name, prompt_pin=None)
            projection = _WebhookRouteProjection(origin_key, session_id, json.dumps(moved.to_dict()))
            binding = self._lazy("_binding_webhook_routes", set)
            binding.update((origin_key, destination_key))
        try:
            with self._lazy("_save_lock", threading.Lock):
                if not persistence.routing.move_settled_webhook_route(
                    **claim, destination_key=destination_key, destination_json=projection.destination_json,
                ):
                    return False
                self._lazy("_webhook_route_projections", dict)[destination_key] = projection
                self._lazy("_fast_persisted_entries", dict).pop(origin_key, None)
            with self._lock:
                if not self._loaded or getattr(self, "_reconcile_in_progress", False):
                    self._lazy("_moved_during_load", set).add((origin_key, session_id))
                self._drop_routes_locked((origin_key,))
                projection.revision = self._publish_route_locked(moved, projection.destination_json)
            return True
        finally:
            with self._lock:
                binding.difference_update((origin_key, destination_key))

    def _superseded_by_webhook_projection(self, session_key: str, entry_json: str, revision: int) -> bool:
        """True when a committed webhook route move supersedes writing *session_key* at *revision*.
        Caller holds ``_save_lock``."""
        projections = getattr(self, "_webhook_route_projections", None)
        if not projections:
            return False
        session_id = None
        for dest_key, move in projections.items():
            if not move.follows(revision):
                continue
            if dest_key == session_key:
                return True
            if move.origin_key == session_key:
                if session_id is None:
                    with contextlib.suppress(ValueError, TypeError):
                        raw = json.loads(entry_json)
                        session_id = raw.get("session_id") if isinstance(raw, dict) else None
                if session_id == move.session_id:
                    return True
        return False

    def _save(self) -> None:
        """Persist the routing index while the caller holds ``_lock``."""
        self._persist_routing_data(*self._snapshot_routing_locked())

    def _next_routing_generation_locked(self) -> int:
        """Bump and return the shared routing counter (lock held). Full snapshots AND single-entry
        fast saves MUST allocate from this one counter: the stale-write protection is a total order
        over serialization times and silently breaks otherwise."""
        self._routing_generation = getattr(self, "_routing_generation", 0) + 1
        return self._routing_generation

    def _next_full_snapshot_generation_locked(self) -> int:
        """Allocate the generation for a whole-index snapshot taken now (lock held) and record it, so a
        candidate write numbered below it knows the snapshot may lack the candidate and retries."""
        generation = self._next_routing_generation_locked()
        self._last_full_snapshot_generation = generation
        return generation

    def _reconcile_recovered_routing_locked(self) -> bool:
        """Merge authoritative rows after a fallback-only startup load. True when the merged index
        differs from those rows: a full save owes state.db the local changes kept over them."""
        baseline = getattr(self, "_routing_fallback_baseline", None)
        if getattr(self, "_routing_db_loaded", False) or baseline is None:
            return False
        store = self._routing_persistence
        if store is None:
            return False
        try:
            durable = store.routing.load_routing_entries(routing_scope=self._routing_scope())
        except Exception as exc:
            logger.warning("gateway.session: recovered state.db routing load failed: %s", exc, exc_info=True)
            return False
        parsed = [(key, self._routing_entry_from_json(key, entry_json), entry_json) for key, entry_json in durable.items()]
        if not self._merge_recovered_routing_locked(parsed):
            return False
        self._heal_missing_origins(self._entries.values())
        return self._routing_data_locked() != self._parsed_routing_rows(durable)

    def _snapshot_routing_locked(self) -> tuple[dict[str, Any], int]:
        """Capture immutable routing data and a monotonic generation."""
        self._reconcile_recovered_routing_locked()
        return self._routing_data_locked(), self._next_full_snapshot_generation_locked()

    def _routing_data_locked(self) -> dict[str, Any]:
        """Every row a full write persists: held unparsed rows, then live entries (a live entry under the
        same key wins). Lock held."""
        return {**(getattr(self, "_unparsed_routes", None) or {}), **self._entries_as_dicts()}

    def _apply_webhook_projections(self, data: dict[str, Any], generation: int) -> dict[str, _WebhookRouteProjection]:
        """Apply committed webhook route moves numbered above *generation* into *data* (``_save_lock`` held)."""
        projections = getattr(self, "_webhook_route_projections", None)
        if not projections:
            return {}
        for key, move in projections.items():
            if move.follows(generation):
                if data.get(move.origin_key, {}).get("session_id") == move.session_id:
                    del data[move.origin_key]
                data[key] = json.loads(move.destination_json)
        return projections

    def _prune_webhook_projections(
        self, projections: dict[str, _WebhookRouteProjection], generation: int,
    ) -> None:
        """Drop webhook route projections already covered by a full save at *generation* (``_save_lock`` held)."""
        for key in [key for key, move in projections.items() if not move.follows(generation)]:
            del projections[key]

    def _persist_routing_data(self, data: dict[str, Any], generation: int) -> bool:
        """Serialize all whole-index writers through one durable write lock. False when state.db
        was due this snapshot (and every route fenced while it ran) and did not take all of it: the
        store then owes a retry (``_routing_db_sync_pending``), which ``_ensure_loaded`` runs."""
        with self._lazy("_save_lock", threading.Lock):
            if generation <= getattr(self, "_persisted_routing_generation", 0):
                return True  # a newer save landed: its outcome owns the retry flag
            projections = self._apply_webhook_projections(data, generation)
            # Fold in fast upserts and externally committed routes numbered above this snapshot:
            # they were serialized after us and a delayed full rewrite must not regress them.
            fast_persisted = getattr(self, "_fast_persisted_entries", None)
            newer: dict[str, tuple[int, str]] = {}
            for source in (fast_persisted or {}, getattr(self, "_key_persistence_fences", None) or {}):
                for key, (revision, entry_json) in list(source.items()):
                    if (revision > generation and revision > newer.get(key, (0, ""))[0]
                            and not self._superseded_by_webhook_projection(key, entry_json, revision)):
                        newer[key] = (revision, entry_json)
            for key, (_, entry_json) in newer.items():
                data[key] = json.loads(entry_json)
            applied = {key: revision for key, (revision, _) in newer.items()}
            db_saved = False
            db_due = self._db_index_replace_allowed(generation)
            store = self._routing_persistence if db_due else None
            if store is not None:
                try:
                    retired = store.routing.replace_routing_entries(
                        {k: json.dumps(v) for k, v in data.items()}, routing_scope=self._routing_scope())
                    db_saved = True
                    # A retired route the save skipped stays out of the mirror too: its fence may
                    # age out (a prune's), and the next start's legacy import would restore it.
                    if retired:
                        data = {k: v for k, v in data.items() if k not in retired}
                except Exception as exc:
                    logger.warning("gateway.session: state.db routing save failed: %s", exc)
            db_failed = db_due and not db_saved
            mirrored: dict[str, int] = {}
            mirror_written = False
            while True:
                write_mirror = getattr(self, "_write_sessions_json", True) or not db_saved
                # A route published while the replace or the mirror write ran is newer than both:
                # write it back over them, as ``_save_entry`` does after its UPSERT.
                late = {key: fence for key, fence in list((getattr(self, "_key_persistence_fences", None) or {}).items())
                        if fence[0] > max(applied.get(key, generation), mirrored.get(key, generation))
                        and not self._superseded_by_webhook_projection(key, fence[1], fence[0])}
                if not late and (mirror_written or not write_mirror):
                    break
                for key, (revision, entry_json) in late.items():
                    if db_saved and store is not None:
                        try:
                            store.routing.upsert_routing_entry(key, entry_json, routing_scope=self._routing_scope())
                            self._lazy("_fast_persisted_entries", dict)[key] = (revision, entry_json)
                            applied[key] = revision
                        except Exception as exc:
                            # state.db lacks this route: its fence stays for the next save, the
                            # mirror carries it meanwhile, and the store owes state.db a retry.
                            logger.warning("gateway.session: routing write-back of %r failed: %s", key, exc, exc_info=True)
                            db_saved, db_failed, mirror_written = False, True, False
                    data[key] = json.loads(entry_json)
                    mirrored[key] = revision
                    mirror_written = False  # the mirror already written lacks this route: rewrite it
                if write_mirror and not mirror_written:
                    if db_failed:
                        self._mark_routing_db_sync(failed=True)  # before a mirror failure can raise
                    self._write_routing_mirror(data, db_saved)
                    mirror_written = True
            if db_due:
                self._mark_routing_db_sync(failed=db_failed)
            self._persisted_routing_generation = generation
            self._prune_webhook_projections(projections, generation)
            # This rewrite supersedes fast records at or below its generation; newer ones stay for
            # the next delayed full writer.
            if fast_persisted:
                for key in [k for k, (rev, _) in fast_persisted.items() if rev <= generation]:
                    del fast_persisted[key]
            return not db_failed

    def _mark_routing_db_sync(self, *, failed: bool) -> None:
        """Record whether the latest whole-index save owed to state.db left it behind (``_save_lock`` held)."""
        from time import monotonic
        if failed:
            self._routing_db_sync_pending = True
            self._routing_db_retry_at = monotonic() + _ROUTING_DB_RETRY_INTERVAL_S
        else:
            self._routing_db_sync_pending = False

    def _routing_db_retry_due(self) -> bool:
        """A save that reached only sessions.json is owed to state.db and its retry spacing has passed."""
        from time import monotonic
        return bool(getattr(self, "_routing_db_sync_pending", False)) and (
            monotonic() >= getattr(self, "_routing_db_retry_at", 0.0))

    def _write_routing_mirror(self, data: dict[str, Any], db_saved: bool) -> None:
        """Write the sessions.json mirror of a full save; a failure raises only when state.db was not written."""
        try:
            self._save_sessions_json(data)
        except Exception as exc:
            if not db_saved:
                raise
            # state.db is authoritative: a failed legacy mirror must not report the
            # already-committed primary write as failed.
            logger.warning(
                "gateway.session: sessions.json mirror save failed after state.db commit: "
                "%s", exc)

    def _db_index_replace_allowed(self, generation: int) -> bool:
        """Whether a whole-index snapshot at *generation* may replace state.db's routing index. Not while a
        fallback-only load awaits reconciliation, nor for a snapshot taken before reconciliation merged the
        durable rows: either holds only the fallback map and would delete every DB-only route. Such a save
        writes the sessions.json mirror alone."""
        if getattr(self, "_routing_db_loaded", False):
            return generation > getattr(self, "_db_replace_floor", 0)
        return getattr(self, "_routing_fallback_baseline", None) is None

    def _save_sessions_json(self, data: dict[str, Any]) -> None:
        """Write the legacy sessions.json mirror of the routing index (atomic + fsync)."""
        atomic_json_write(self.sessions_dir / "sessions.json", {"_README": _SESSIONS_JSON_README, **data}, mode=0o600)

    def _save_entries(self) -> None:
        """Snapshot latest state under ``_lock`` and persist after releasing it."""
        with self._lock:
            data, generation = self._snapshot_routing_locked()
        self._persist_routing_data(data, generation)

    def _save_entry(
        self, session_key: str, *, entry_data: Optional[dict[str, Any]] = None,
        lock_held: bool = False, revision: Optional[int] = None) -> bool:
        """Persist ONE routing entry via UPSERT — the per-turn fast path (a full rewrite fsyncs a
        multi-MB sessions.json). The key -> session_id mapping never changes here: structural
        transitions use the full rewrite (which also refreshes the sessions.json mirror; it may lag
        in metadata only). The revision comes from the shared routing generation counter; under
        ``_save_lock`` the upsert is skipped if a full snapshot or a newer fast save of this key
        already persisted (the reverse case lives in ``_persist_routing_data``). No DB or a failed
        upsert falls back to the full rewrite. ``entry_data`` persists a candidate BEFORE it is
        published to the live entry (failure-atomic transitions); the fallback carries it too."""
        guard = contextlib.nullcontext() if lock_held else self._lock
        if revision is not None and entry_data is not None:
            entry_json = json.dumps(dict(entry_data))
        else:
            with guard:
                entry = self._entries.get(session_key)
                if entry is None or session_key in getattr(self, "_binding_webhook_routes", ()):
                    return False
                serialized = dict(entry_data) if entry_data is not None else entry.to_dict()
                # The O(n) full snapshot is deferred to the fallback branch.
                entry_json, revision = json.dumps(serialized), self._bump_key_revision_locked(session_key)
        store = self._routing_persistence
        if store is not None:
            with guard:
                if (session_key in getattr(self, "_binding_webhook_routes", ())
                        or (getattr(self, "_key_revisions", None) or {}).get(session_key) != revision):
                    return False  # superseded (a newer write or published route) or dropped
            fences = self._lazy("_key_persistence_fences", dict)
            try:
                with self._lazy("_save_lock", threading.Lock):
                    if getattr(self, "_persisted_routing_generation", 0) >= revision:
                        return False
                    if self._superseded_by_webhook_projection(session_key, entry_json, revision):
                        return False
                    fast_persisted = self._lazy("_fast_persisted_entries", dict)
                    persisted = fast_persisted.get(session_key)
                    if persisted is not None and persisted[0] >= revision:
                        return False
                    fence = fences.get(session_key)
                    if fence is not None and fence[0] > revision:
                        return False
                    scope = self._routing_scope()
                    store.routing.upsert_routing_entry(session_key, entry_json, routing_scope=scope)
                    fast_persisted[session_key] = (revision, entry_json)
                    written_rev = revision
                    repaired = False
                    while True:
                        fence = fences.get(session_key)
                        if fence is None or fence[0] <= written_rev:
                            break
                        store.routing.upsert_routing_entry(session_key, fence[1], routing_scope=scope)
                        fast_persisted[session_key] = fence
                        written_rev = fence[0]
                        repaired = True
                    if repaired:
                        return False
                return True
            except Exception as exc:
                logger.warning(
                    "gateway.session: single-entry routing save failed for %r (%s); falling back "
                    "to full index rewrite", session_key, exc)
        if entry_data is not None:
            # Full-snapshot fallback carrying the candidate transition (fenced by per-key revision).
            with guard:
                if session_key in getattr(self, "_binding_webhook_routes", ()):
                    return False
                key_revs = getattr(self, "_key_revisions", None) or {}
                if key_revs.get(session_key, revision) != revision:
                    return False
                fallback_data = self._routing_data_locked()
                self._last_full_snapshot_generation = max(
                    getattr(self, "_last_full_snapshot_generation", 0), revision)
            fallback_data[session_key] = dict(entry_data)
            self._persist_routing_data(fallback_data, revision)
            return True
        self._save_entries()
        return True

    def _key_write_lock(self, session_key: str) -> threading.Lock:
        """Fixed-size striped lock (32 stripes) serializing durable-before-publish candidate writes
        for *session_key* without unbounded per-key lock growth or blocking unrelated sessions."""
        stripes = getattr(self, "_entry_write_stripes", None)
        if stripes is None:
            with self._lock:
                stripes = self._lazy("_entry_write_stripes", lambda: tuple(threading.Lock() for _ in range(32)))
        return stripes[hash(session_key) % len(stripes)]

    def _bump_key_revision_locked(self, session_key: str) -> int:
        """Allocate the next routing generation and record it as *session_key*'s current revision. Lock held."""
        rev = self._next_routing_generation_locked()
        self._lazy("_key_revisions", dict)[session_key] = rev
        return rev

    def _publish_route_locked(self, entry: SessionEntry, entry_json: str) -> int:
        """Publish *entry* (its committed row serialized as *entry_json*) and fence its key's persistence
        at a new revision. Lock held; takes no other lock, so the owner event loop may call it. Workers
        read the fence under ``_save_lock``: an older candidate skips its UPSERT (or writes this row back
        if its UPSERT was already running) and a delayed full save folds this row in."""
        key = entry.session_key
        self._entries[key] = entry
        revision = self._bump_key_revision_locked(key)
        fences = self._lazy("_key_persistence_fences", dict)
        persisted = getattr(self, "_persisted_routing_generation", 0)
        for stale in [k for k, (rev, _) in fences.items() if rev <= persisted]:
            del fences[stale]  # a full save at or above it has landed: nothing left to fence
        fences[key] = (revision, entry_json)
        return revision

    def publish_external_route(self, entry: SessionEntry) -> None:
        """Publish an independently committed route (reset/compress) into memory. Takes only ``_lock``,
        never a key write stripe or ``_save_lock``, so it does not wait on a worker's SQLite or file I/O.
        It does not write the row itself (its commit did): a candidate save still running for the old
        route restores the committed row from the fence on its worker thread (``_save_entry``)."""
        entry_json = json.dumps(entry.to_dict())
        with self._lock:
            self._publish_route_locked(entry, entry_json)

    def _persist_entry_candidate(self, session_key: str, prepare_locked, publish_locked) -> bool:
        """Shared durable-before-publish protocol for per-entry candidate writes (turn markers,
        prompt pins) without holding ``_lock`` across SQLite I/O.

        ``prepare_locked(entry)`` runs under ``_lock`` and returns:
        - ``("abort", None, None)`` -> return False without writing
        - ``("noop", None, None)`` -> already matches; return True without writing
        - ``("write", candidate_dict, token_state)`` -> persist candidate off-lock, then call
          ``publish_locked(current_entry, token_state)`` under ``_lock`` if the entry is unchanged.
        """
        with self._key_write_lock(session_key):
            self._ensure_loaded()
            while True:
                with self._lock:
                    if session_key in getattr(self, "_binding_webhook_routes", ()):
                        return False
                    entry = self._entries.get(session_key)
                    if entry is None:
                        return False
                    action, candidate, state = prepare_locked(entry)
                    if action == "abort":
                        return False
                    if action == "noop":
                        return True
                    observed = entry
                    revision = self._bump_key_revision_locked(session_key)
                saved = self._save_entry(session_key, entry_data=candidate, revision=revision)
                with self._lock:
                    if session_key in getattr(self, "_binding_webhook_routes", ()):
                        return False
                    current = self._entries.get(session_key)
                    if current is not observed:
                        return False
                    key_rev = (getattr(self, "_key_revisions", None) or {}).get(session_key)
                    if (
                        saved is False
                        or key_rev != revision
                        or getattr(self, "_last_full_snapshot_generation", 0) > revision
                        or getattr(self, "_persisted_routing_generation", 0) > revision
                    ):
                        # A concurrent write on THIS key, or a whole-index snapshot taken since the
                        # revision (it may lack the candidate and land after it): retry above it.
                        continue
                    return bool(publish_locked(current, state))
