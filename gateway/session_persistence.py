"""SessionStore storage plumbing: per-profile storage interface handle resolution and the routing-index
load/save paths (state.db gateway_routing primary, sessions.json legacy mirror). Mixin split out of
``gateway/session.py``; bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import contextlib
import functools
import logging
import json
import re
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from persistence.authority.vocabulary import RETRY_HORIZON_S
from utils import atomic_json_write

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")

# "Nothing pinned" sentinel: lets the resolvers tell "resolve from the active scope" from a deliberate
# ``store._db = x`` (a store handle the readers use as is, or None for the JSONL fallback).
_DB_UNPINNED = object()

# Floor between snapshot rewrites driven by failed fast-path saves. The rewrite is a diff (changed
# rows only, per-key deletes — no full-table DELETE), but it is still one serialized writer-mutex
# transaction: under contention a per-turn fallback convoy on it is exactly what starved
# ``session.create`` outright for an hour on the 2026-11-28 production store — multi-second holds,
# the slowest past the holder's write patience. This note is the convoy's provenance anchor: the
# measured figures and the command that re-derives them ride the PR's wave-3 receipt, not the
# tree. A second fallback inside the window marks the index dirty instead; the next successful
# fast-path save replays it. Tests monkeypatch this constant.
_ROUTING_FALLBACK_MIN_INTERVAL_S = 30.0

# Same shape as the profile-dir gate in the conversation store's profile-name check: only profile
# dirs that name a profile are probed for route liveness.
_PROFILE_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _profile_namespace_slot(profile_dir_name: str) -> str:
    """The routing-key ``<ns>`` slot a profile folder's routes live under — the vocabulary the
    orphan GC's keep arm matches. The translation is the retire path's own expression (the
    ``_session_key_namespace`` prefix, everything after ``agent:``): the default folder names
    ``main`` and a folder literally named ``main`` the marked ``main~``, so the directory name
    is not the namespace, and adding it to a skip list silently protects nothing.
    Function-local import: ``gateway/session.py`` imports this module at module top."""
    from gateway.session import _session_key_namespace

    return _session_key_namespace(profile_dir_name).split(":", 1)[1]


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


class SessionPersistenceMixin:
    """SessionStore storage plumbing: storage interface handle resolution and routing-index load/save."""

    def retire_runtime_sessions(self, session_ids):
        """Publish committed retirement; durable fences reject delayed saves."""
        with self._lock:
            targets = set(session_ids)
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
        for key in keys:
            self._entries.pop(key, None)
            held.pop(key, None)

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

    def gc_orphan_routes(self, *, horizon_s: float = RETRY_HORIZON_S, batch_rows: int = 500) -> int:
        """Drop ``gateway_routing`` rows that route nothing (the orphan GC pass).

        ``SQLiteRoutingRepository.gc_orphan_routing_entries`` owns the keep/drop rule; this
        wrapper decides only what that store cannot see. The routing index is shared by every
        profile this gateway serves while each profile keeps its own session rows, so a pass
        decides only THIS store's routing scope — a foreign scope's orphan is that scope's
        owner's to drop — and a row this store has no session for is dead only once it is also
        absent from every sibling profile store under the launch root. A profile store that
        cannot be opened or read contributes its namespace to the skip list instead of a verdict
        — an unresolvable sibling never marks another profile's live routes dead — and a profile
        tree that cannot be listed at all skips the pass: a GC that could not look deletes
        nothing, and the next interval retries. *horizon_s* defaults to
        ``RETRY_HORIZON_S``, the routing family's one expiry horizon: route fences and retired
        tombstones age at the same constant, so no second copy of the week decides anything.
        Candidates older than *horizon_s* (and every row under a route fence, which proves the
        retirement and whose id is never reused) drop in delete transactions of at most
        *batch_rows* pairs, each far below the writer-mutex patience. Each of those transactions
        marks the pairs it deletes and matches the scanned session id, so the marker — not this
        pass's ordering — is what keeps a dropped route out of the next snapshot rewrite or legacy
        import: the in-memory eviction and mirror strip below fire only for keys the deletes
        actually affected and no writer has re-routed since, and a pass interrupted between chunks
        re-mints nothing. Returns the rows deleted."""
        store = self._routing_persistence
        if store is None:
            return 0
        from hermes_constants import get_default_hermes_root
        profiles_root = Path(get_default_hermes_root()) / "profiles"
        try:
            siblings = sorted(home for home in profiles_root.iterdir()
                              if home.is_dir() and _PROFILE_NAME_RE.fullmatch(home.name))
        except FileNotFoundError:  # no profile tree at all: this store alone answers for every route
            siblings = []
        except OSError as exc:
            # The keep verdict needs the whole tree; proceeding with an unseen half of it dooms
            # every cross-profile live route the blip hid. Skipping the pass costs one interval.
            logger.debug("routing orphan GC: profile tree unreadable, skipping pass: %s", exc)
            return 0

        def probe(candidate_ids):
            # The pair the Protocol documents: ids live in sibling stores, and the namespace
            # slots of the stores this pass could not read — translated at the add site, in
            # the vocabulary the keep arm matches (the directory name is not the slot).
            live: set = set()
            unresolved: set = set()
            for home in siblings:
                try:
                    handle = self._open_persistence_for_active_scope(home=home)
                except Exception as exc:  # health: allow BLE001 -- unreadable sibling keeps its namespace
                    logger.debug("routing orphan GC: cannot open profile store %s: %s", home, exc)
                    unresolved.add(_profile_namespace_slot(home.name))
                    continue
                if handle is None:
                    unresolved.add(_profile_namespace_slot(home.name))
                    continue
                try:
                    live |= handle.sessions.existing_session_ids(candidate_ids)
                except Exception as exc:  # health: allow BLE001 -- unreadable sibling keeps its namespace
                    logger.debug("routing orphan GC: liveness probe failed for %s: %s", home, exc)
                    unresolved.add(_profile_namespace_slot(home.name))
            return live, unresolved

        outcome = store.routing.gc_orphan_routing_entries(
            horizon_s=horizon_s, live_session_ids=probe,
            batch_rows=batch_rows, routing_scope=self._routing_scope())
        if outcome.scanned:
            # One outcome INFO per pass that looked at anything, with the receipt counters:
            # "scanned N, dropped 0" and "raised" must never read the same, and a pass over an
            # empty scan says nothing at all.
            logger.info(
                "gateway.session: routing orphan GC dropped %d dead route(s) of %d candidates "
                "(kept: %d live elsewhere, %d young, %d unresolved-namespace; %d delete chunk(s), "
                "slowest %.3fs)", outcome.deleted, outcome.scanned, outcome.kept_live,
                outcome.kept_recent, outcome.kept_namespace, outcome.chunks, outcome.slowest_chunk_s)
        if not outcome.deleted:
            return 0
        with self._lock:
            # Eviction follows the scanned identity, not the bare key: a fast-path upsert between
            # the chunk delete and this pop re-mints a LIVE route under the key, and only the
            # durable row's absence proves the pass's own delete still stands. (The store read
            # under ``_lock`` is the load path's own order — _ensure_loaded_locked.)
            left = store.routing.load_routing_entries(routing_scope=self._routing_scope())
            for _scope, key in outcome.deleted_routes:
                if key not in left:
                    self._entries.pop(key, None)
        self.strip_retired_mirror_routes()
        return outcome.deleted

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
        """Load sessions index from disk if not already loaded."""
        with self._lock:
            self._ensure_loaded_locked()

    def _entry_locked(self, session_key: str) -> Optional[SessionEntry]:
        """Load the index and return the entry for *session_key*. Lock held."""
        self._ensure_loaded_locked()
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

    def _load_routing_rows_locked(self) -> bool:
        """Load state.db routing entries into ``_entries``; False when there is no loader or the
        load failed (warned). Lock held."""
        store = self._routing_persistence
        if store is None:
            return False
        try:
            for key, entry_json in store.routing.load_routing_entries(routing_scope=self._routing_scope()).items():
                entry = self._routing_entry_from_json(key, entry_json)
                if entry is not None:
                    self._entries[key] = entry
                else:
                    self._keep_unparsed_route(key, entry_json)
            return True
        except Exception as e:
            logger.warning("gateway.session: state.db routing load failed: %s", e)
            return False

    def _keep_unparsed_route(self, key: str, entry_json: str) -> None:
        """Hold a row that fails to parse ONLY because its platform's plugin is not registered (installed
        after boot, a secondary profile's, not installed yet), so the next full save writes it back instead
        of deleting it and a later start that has the plugin loads it. A row broken any other way is not
        held: it stays skipped and a valid sessions.json copy can still replace it. Lock held."""
        with contextlib.suppress(ValueError):
            data = json.loads(entry_json)
            if isinstance(data, dict) and data.get("session_id") and _fails_only_on_platform(data):
                self._lazy("_unparsed_routes", dict)[key] = data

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
            self._reconcile_recovered_routing_locked()
            self._promote_held_routes_locked()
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

    def _import_legacy_sessions_json(self, db_had_entries: bool) -> int:
        """Legacy import: sessions.json fills only keys the DB lacks. Lock held. Returns how many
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
                if key.startswith("_") or key in self._entries or key in (getattr(self, "_unparsed_routes", None) or {}):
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
                    self._entries[key] = SessionEntry.from_dict(entry_data)
                    imported += 1
                except (ValueError, KeyError, TypeError) as e:
                    logger.warning("Skipping invalid session entry %r: %s", key, e)
                    self._keep_unparsed_route(key, json.dumps(entry_data))
            if imported and db_had_entries:
                logger.info(
                    "gateway.session: imported %d legacy sessions.json entr%s missing from "
                    "state.db routing table", imported, "y" if imported == 1 else "ies")
        except Exception as e:
            print(f"[gateway] Warning: Failed to load sessions: {e}")
        return retired

    def _prune_stale_sessions_locked(self) -> None:
        """Remove routing entries whose session has ended in state.db (startup, lock held). Stale ==
        ``end_reason IS NOT NULL``; rows absent from the DB are kept; a ``None`` DB handle is a
        no-op; DB errors are non-fatal."""
        if not self._entries:
            return
        stale_keys: list = []
        recovered_keys = 0
        try:
            for key, entry in self._entries.items():
                # Ask the store that owns the key, not the ambient handle, or a live
                # secondary-profile session gets pruned on the root copy.
                store = self._persistence_for_key(key)
                if store is None:
                    continue
                row = store.sessions.get(entry.session_id)
                if row is None or row.end_reason is None:
                    continue
                verdict = self._stale_entry_verdict(key, entry, row)
                if verdict == "prune":
                    stale_keys.append(key)
                elif verdict is not None:
                    self._entries[key] = verdict
                    recovered_keys += 1
        except Exception as exc:
            logger.warning("gateway.session: stale-entry pruning skipped due to DB error: %s", exc)
            return
        self._drop_routes_locked(stale_keys)
        if stale_keys or recovered_keys:
            self._save()

    def _stale_entry_verdict(self, key: str, entry, row):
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
                self._compression_tip_for_session_id(entry.session_id) == recovered_entry.session_id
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

    def _save(self) -> None:
        """Persist the routing index while the caller holds ``_lock``."""
        self._persist_routing_data(*self._snapshot_routing_locked())

    def _next_routing_generation_locked(self) -> int:
        """Bump and return the shared routing counter (lock held). Full snapshots AND single-entry
        fast saves MUST allocate from this one counter: the stale-write protection is a total order
        over serialization times and silently breaks otherwise."""
        self._routing_generation = getattr(self, "_routing_generation", 0) + 1
        return self._routing_generation

    def _reconcile_recovered_routing_locked(self) -> None:
        """Merge authoritative rows after a fallback-only startup load."""
        baseline = getattr(self, "_routing_fallback_baseline", None)
        if getattr(self, "_routing_db_loaded", False) or baseline is None:
            return
        store = self._routing_persistence
        if store is None:
            return
        try:
            durable = store.routing.load_routing_entries(routing_scope=self._routing_scope())
        except Exception as exc:
            logger.warning("gateway.session: recovered state.db routing load failed: %s", exc)
            return
        current = self._routing_data_locked()  # a held row counts as loaded too (its plugin may register meanwhile)
        held = self._lazy("_unparsed_routes", dict)
        for key, entry_json in durable.items():
            durable_entry = self._routing_entry_from_json(key, entry_json)
            if durable_entry is None:
                if key not in self._entries and (
                        key not in baseline or (key in held and held[key] == baseline[key])):
                    # A DB-only row is held; an unchanged held mirror copy yields to the DB copy, a changed
                    # one (a boot marker verdict) or a removed one stays as it is.
                    self._keep_unparsed_route(key, entry_json)
                continue
            if key not in baseline:
                # A key created while on fallback wins over a DB-only key; otherwise restore the
                # authoritative row that fallback never saw.
                self._entries.setdefault(key, durable_entry)
            elif key not in current:
                continue  # loaded from fallback and deliberately removed
            elif current[key] == baseline[key]:
                self._entries[key] = durable_entry  # unchanged fallback data yields to the DB copy
                held.pop(key, None)
        self._heal_missing_origins(self._entries.values())
        self._routing_db_loaded = True
        self._routing_fallback_baseline = None

    def _snapshot_routing_locked(self) -> tuple[dict[str, Any], int]:
        """Capture immutable routing data and a monotonic generation."""
        self._reconcile_recovered_routing_locked()
        return self._routing_data_locked(), self._next_routing_generation_locked()

    def _routing_data_locked(self) -> dict[str, Any]:
        """Every row a full write persists: held unparsed rows, then live entries (a live entry under the
        same key wins). Lock held."""
        return {**(getattr(self, "_unparsed_routes", None) or {}), **self._entries_as_dicts()}

    def _persist_routing_data(self, data: dict[str, Any], generation: int) -> None:
        """Serialize all whole-index writers through one durable write lock."""
        with self._lazy("_save_lock", threading.Lock):
            if generation <= getattr(self, "_persisted_routing_generation", 0):
                return
            # Fold in fast upserts numbered above this snapshot: they were serialized after us and
            # a delayed full rewrite must not regress them.
            fast_persisted = getattr(self, "_fast_persisted_entries", None)
            if fast_persisted:
                for key, (revision, entry_json) in fast_persisted.items():
                    if revision > generation:
                        data[key] = json.loads(entry_json)
            db_saved = False
            store = self._routing_persistence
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
            if getattr(self, "_write_sessions_json", True) or not db_saved:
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
            self._persisted_routing_generation = generation
            # This rewrite supersedes fast records at or below its generation; newer ones stay for
            # the next delayed full writer.
            if fast_persisted:
                for key in [k for k, (rev, _) in fast_persisted.items() if rev <= generation]:
                    del fast_persisted[key]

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
        lock_held: bool = False) -> None:
        """Persist ONE routing entry via UPSERT — the per-turn fast path (a full rewrite fsyncs a
        multi-MB sessions.json). The key -> session_id mapping never changes here: structural
        transitions use the full rewrite (which also refreshes the sessions.json mirror; it may lag
        in metadata only). The revision comes from the shared routing generation counter; under
        ``_save_lock`` the upsert is skipped if a full snapshot or a newer fast save of this key
        already persisted (the reverse case lives in ``_persist_routing_data``). No DB or a failed
        upsert falls back to the full rewrite. ``entry_data`` persists a candidate BEFORE it is
        published to the live entry (failure-atomic transitions); the fallback carries it too. The
        fallback drives the full snapshot through the store's diff rewrite, rate-limited — see
        ``_routing_fallback_save``."""
        guard = contextlib.nullcontext() if lock_held else self._lock
        with guard:
            entry = self._entries.get(session_key)
            if entry is None:
                return
            serialized = dict(entry_data) if entry_data is not None else entry.to_dict()
            # The O(n) full snapshot is deferred to the fallback branch.
            entry_json, revision = json.dumps(serialized), self._next_routing_generation_locked()
        store = self._routing_persistence
        if store is not None:
            try:
                deferred = False
                with self._lazy("_save_lock", threading.Lock):
                    if getattr(self, "_persisted_routing_generation", 0) >= revision:
                        return
                    fast_persisted = self._lazy("_fast_persisted_entries", dict)
                    persisted = fast_persisted.get(session_key)
                    if persisted is not None and persisted[0] >= revision:
                        return
                    store.routing.upsert_routing_entry(session_key, entry_json, routing_scope=self._routing_scope())
                    fast_persisted[session_key] = (revision, entry_json)
                    deferred = bool(getattr(self, "_routing_fallback_dirty", False))
                if deferred:
                    # This success proves the writer lane is open again: replay the snapshot write a
                    # rate-limited fallback deferred (outside _save_lock — it takes its own).
                    self._routing_fallback_catchup()
                return
            except Exception as exc:
                logger.warning(
                    "gateway.session: single-entry routing save failed for %r (%s); falling back "
                    "to the snapshot index rewrite", session_key, exc)
        self._routing_fallback_save(session_key, entry_data, revision, db_available=store is not None,
                                    lock=guard)

    def _routing_fallback_save(self, session_key, entry_data, revision, *, db_available=True,
                               lock=None):
        """The ``_save_entry`` fallback: persist the full snapshot through the store's DIFF
        rewrite (changed rows upserted, gone keys deleted per ``(scope, session_key)`` — never a
        full-table DELETE). The snapshot is what stays correct under a structural transition the
        fast path cannot express; the rate limit is what keeps a CONTENDED fallback from becoming
        the convoy itself (see ``_ROUTING_FALLBACK_MIN_INTERVAL_S``): a fallback landing inside the
        window marks the index dirty and returns, and the next successful fast-path save replays
        it via ``_routing_fallback_catchup``. A snapshot generation that already covers this
        revision makes the whole fallback redundant. Without a DB handle there is no writer mutex
        to protect and the JSONL mirror is the only durable store: nothing is rate-limited there,
        and a failed snapshot still raises as before (crash-consistency of the mirror)."""
        null_ctx = contextlib.nullcontext() if lock is None else lock
        if entry_data is not None:
            # Full-snapshot fallback carrying the candidate transition. The snapshot covers held
            # (unparsed) rows too, not just live entries: a fallback rewrite that persisted only
            # the live index would DELETE the route of a platform whose plugin has not registered
            # yet, and the held copy would resurrect it on the next save.
            with null_ctx:
                fallback_data = self._routing_data_locked()
            fallback_data[session_key] = dict(entry_data)
            fallback_revision = revision
        else:
            with null_ctx:
                fallback_data, fallback_revision = self._snapshot_routing_locked()
        # The gate and the write cannot share ``_save_lock``: ``_persist_routing_data`` takes it
        # itself, so the rate-limit claim happens in a short critical section and the snapshot
        # write runs after release. A fallback that lost the claim race persists a snapshot its
        # own generation guard already covers -- redundant, never wrong.
        if db_available:
            with self._lazy("_save_lock", threading.Lock):
                if getattr(self, "_persisted_routing_generation", 0) >= fallback_revision:
                    return
                last = getattr(self, "_routing_fallback_last_ts", None)
                if last is not None and time.monotonic() - last < _ROUTING_FALLBACK_MIN_INTERVAL_S:
                    self._routing_fallback_dirty = True
                    logger.warning(
                        "gateway.session: routing snapshot rewrite for %r deferred (another fallback "
                        "completed %.1fs ago); the next successful fast-path save will catch up",
                        session_key, time.monotonic() - last)
                    return
                self._routing_fallback_last_ts = time.monotonic()
                self._routing_fallback_dirty = True  # until the write lands
        try:
            self._persist_routing_data(fallback_data, fallback_revision)
        except Exception:
            if db_available:  # the claim already marked dirty: the next fast-path success retries
                logger.warning("gateway.session: routing snapshot fallback failed; index stays dirty",
                               exc_info=True)
            raise
        self._routing_fallback_dirty = False

    def _routing_fallback_catchup(self) -> None:
        """Replay the snapshot rewrite a rate-limited fallback deferred. Best-effort: a failure
        re-marks the index dirty for the next save, it never surfaces to the turn."""
        self._routing_fallback_dirty = False
        try:
            self._save_entries()
        except Exception as exc:
            self._routing_fallback_dirty = True
            logger.warning("gateway.session: deferred routing snapshot catch-up failed: %s", exc)
