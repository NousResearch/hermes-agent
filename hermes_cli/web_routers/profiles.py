"""Profiles dashboard routes.

Two routers because route order matters: ``sessions_router`` (/api/profiles/sessions*,
projects/tree, pull-requests) was registered long before the generic
``/api/profiles/{name}`` routes on ``router``; the original global registration order is
preserved rather than relying on Starlette's literal-before-param matching.

Shared helpers are reached via the late-binding seam in :mod:`hermes_cli.web_deps`
so a test's ``monkeypatch.setattr(<owning module>, "_helper", ...)`` keeps working.
"""

import asyncio
import contextlib
import contextvars
import copy
import functools
from hermes_cli.web_read_coalescing import coalesced_read
import inspect
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import anyio
from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse

from hermes_cli.session_listing import hide_internal_sources, subagent_listing_scope
from hermes_cli.web_deps import late
from hermes_cli.web_routers import market_setup
from hermes_cli.config import get_process_hermes_home
from hermes_cli.isolated_scope import isolated_launch_profile, scope_to_launch_profile
from hermes_cli.managed_scope import get_managed_dir
from hermes_cli.profiles import ProfileIdentitySettlementPending
from hermes_cli.profiles_run_elsewhere import ProfileRunsElsewhere
from hermes_cli.web_server_gateway import _strip_session_list_rows
from hermes_cli.web_server_profiles import (
    _fallback_profile_dicts, _hub_action_name,
)
from hermes_cli.web_server_sessions import (
    _open_session_db_at_path, _session_count, _session_rows, drop_dead_turn_clock)
from gateway.session_persistence import owner_rule
from persistence import AuthorityRefusal, DeclarativeDrift, SessionId, StorageState
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import open_persistence_reader, profile_scope, storage_health, store_location
from starlette.concurrency import run_in_threadpool
from hermes_cli.web_models import (
    ProfileCreate, ProfileCatalogInstall, ProfileActiveUpdate, ProfileExport, ProfileImport, ProfileRename,
    ProfileSoulUpdate, ProfileDescriptionUpdate, ProfileModelUpdate, ProfileDescribeAuto,
    SessionLocateBody, SessionPrScanBody)
from hermes_cli.web_server_profiles import _hermes_home_scope
from hermes_cli.profile_provision import write_profile_model as _write_profile_model

# Same logger the handlers used before extraction (identical logger object).
_log = logging.getLogger("hermes_cli.web_server")

# A per-profile read failure is not an empty session list. The sidebar slice for
# that profile is a failed load (``failed`` + ``retry``) so Desktop can offer Retry
# instead of "No sessions yet". A successful read of zero rows still returns
# ``sessions: []``. Warn once per (profile, message) per process so a persistent
# failure is loud in errors.log without turning every sidebar poll into spam.
_profile_read_warned: set = set()


def _warn_profile_read_error(profile: str, exc: Exception) -> None:
    key = (profile, str(exc))
    if key in _profile_read_warned:
        return
    _profile_read_warned.add(key)
    _log.warning("profile session read failed for %r (reported only in the response "
                 "errors array): %s", profile, exc)

sessions_router = APIRouter()
router = APIRouter()

# Late-bound web_server helpers (resolved at call time; cycle-safe, monkeypatch-transparent).
_cron_profile_home = late("_cron_profile_home", "hermes_cli.web_server_cron")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")

# ---------------------------------------------------------------------------
# Profile management endpoints (minimal — list/create/rename/delete + SOUL.md)
# ---------------------------------------------------------------------------


def _profile_to_dict(info) -> dict[str, Any]:
    attr = functools.partial(getattr, info)
    return {
        "name": attr("name", ""), "path": str(attr("path", "")),
        "is_default": bool(attr("is_default", False)),
        "model": attr("model", None), "provider": attr("provider", None),
        "has_env": bool(attr("has_env", False)),
        "skill_count": int(attr("skill_count", 0) or 0),
        "gateway_running": bool(attr("gateway_running", False)),
        "description": attr("description", "") or "",
        "description_auto": bool(attr("description_auto", False)),
        "display_name": attr("display_name", "") or "",
        "bot_title": attr("bot_title", "") or "",
        # The Desktop's roster of a SECONDARY connection takes Bot Mode sections from here.
        "ui_meta": attr("ui_meta", {}) or {},
        "distribution_name": attr("distribution_name", None),
        "distribution_version": attr("distribution_version", None),
        "distribution_source": attr("distribution_source", None),
        "has_alias": attr("alias_path", None) is not None}


def _profile_setup_command(name: str) -> str:
    """Return the shell command used to configure a profile in the CLI."""
    _resolve_profile_dir(name)
    # The name runs in a shell (open-terminal); validated ids pass through shlex.quote unchanged.
    return "hermes setup" if name == "default" else f"{shlex.quote(name)} setup"


# Returned by the offloaded file readers below to mean "the file is not there", which a plain
# ``None`` cannot express: ``desktop.json`` may legitimately hold the document ``null``.
_MISSING = object()


@contextlib.contextmanager
def _profile_errors(log_msg: str, *args, not_found=(FileNotFoundError,),
                    bad_request=(ValueError,)):
    """Map hermes_cli.profiles exceptions to HTTP: a profile a plugin runs elsewhere -> 409,
    ``not_found`` -> 404, ``bad_request`` -> 400 (in that order), anything else is logged with
    ``log_msg`` -> 500. HTTPException passes, and so does ``ProfileIdentitySettlementPending`` — a
    typed partial success the calling endpoint (the delete route) owns; it must not flatten into
    the generic 500."""
    try:
        yield
    except HTTPException:
        raise
    except ProfileRunsElsewhere as e:
        raise HTTPException(status_code=409, detail=str(e))
    except not_found as e:
        raise HTTPException(status_code=404, detail=str(e))
    except bad_request as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ProfileIdentitySettlementPending:
        raise
    except Exception as e:
        _log.exception(log_msg, *args)
        raise HTTPException(status_code=500, detail=str(e))


async def _read_off_loop(read, label: str, errors):
    """``read()`` on a worker thread; ``errors`` become ``500 "Could not read <label>: e"``."""
    try:
        return await run_in_threadpool(read)
    except errors as e:
        raise HTTPException(status_code=500, detail=f"Could not read {label}: {e}")


def _best_effort(log_msg: str, *args, fn, default=None):
    """Run ``fn()``; on failure log ``log_msg`` with traceback and return ``default`` (the
    parent operation already succeeded, so never 500)."""
    try:
        return fn()
    except Exception:
        _log.exception(log_msg, *args)
        return default


def _profile_targets(log_label: str) -> list[tuple[str, Path]]:
    """(name, home) for every profile, falling back to ``default`` alone. Uses
    ``profiles_to_serve`` (pure directory read) instead of ``list_profiles``, which parses
    config/meta and probes gateways per profile — every caller here is a polled sidebar
    fan-out that only needs name/path (#114041)."""
    from hermes_cli import profiles as profiles_mod
    try:
        targets = list(profiles_mod.profiles_to_serve(multiplex=True, include_standalone=True, include_parked=True))
    except Exception:
        _log.exception("%s: profile enumeration failed", log_label)
        targets = []
    if not targets:
        targets.append(("default", profiles_mod.get_profile_dir("default")))
    return scope_to_launch_profile(targets, lambda target: target[0])


def _scoped_profile_targets(log_label: str, profile: Optional[str]) -> list[tuple[str, Path]]:
    """Every profile, or only ``profile``: a native grant may read just the profile it names,
    so the Desktop assembles the all-profiles view from one scoped read per profile."""
    scope = (profile or "all").strip() or "all"
    targets = _profile_targets(log_label)
    return targets if scope == "all" else [(name, home) for name, home in targets if name == scope]


def _tag_rows(rows: list[dict[str, Any]], name: str, now: float) -> list[dict[str, Any]]:
    """Stamp session rows with their owning profile and the 300s active heuristic; SQLite
    stores flags as 0/1 and the sidebar needs booleans."""
    for s in rows:
        s["profile"] = name
        s["is_default_profile"] = name == "default"
        s["is_active"] = (
            s.get("ended_at") is None and (now - s.get("last_active", s.get("started_at", 0))) < 300
        )
        drop_dead_turn_clock(s)
        s["archived"] = bool(s.get("archived"))
        s["pinned"] = bool(s.get("pinned"))
    return rows


def _pinned_window(rows: list[dict[str, Any]], offset: int, cap: int) -> list[dict[str, Any]]:
    """``rows[offset:offset+cap]`` plus every pinned row past it: the per-profile queries
    back-fill pinned rows past their LIMIT, so truncating on recency alone would drop them."""
    window = rows[offset:offset + cap]
    if len(rows) > offset + cap:
        seen = {id(s) for s in window}
        window.extend(s for s in rows[offset + cap:] if s.get("pinned") and id(s) not in seen)
    return window


def _recency(s: dict[str, Any]) -> Any:
    return s.get("last_active") or s.get("started_at") or 0


def _read_profile_db(name: str, home, errors: Optional[list[dict[str, str]]],
                     fn: Callable[[Any], Any]) -> Any:
    """``fn(store)`` against a storage interface reader on the profile's state.db; None when the file is
    missing, the open fails or ``fn`` raises (warned once, recorded in ``errors`` when given).

    Read-only on the healthy path: this runs on every sidebar refresh, so it must not
    routinely DDL/write-lock another profile's live DB. A store that predates a schema addition
    gets the missing declared tables/columns ONCE from the open helper, and only while no gateway
    owns it; an owned store is reported in ``errors`` with the restart remedy (#140315)."""
    db_path = _profile_state_db(home)
    if db_path is None:
        _no_store_file(name, errors)
        return None
    if not db_path.exists():
        return None
    store = None
    try:
        store = _open_session_db_at_path(db_path, read_only=True)
        return fn(store)
    except Exception as exc:
        _warn_profile_read_error(name, exc)
        if errors is not None:
            message = "Could not read the session store. Check the server logs for details."
            # The store opener wraps schema drift in a 503. Keep the remedy, not the diagnostic.
            if isinstance(exc.__cause__, DeclarativeDrift):
                message = "Session store is behind this Hermes version. "
                message += ("Restart the owning gateway." if exc.__cause__.owned
                            else "Check the server logs for recovery instructions.")
            errors.append({"profile": name, "error": message})
        return None
    finally:
        if store is not None:
            store.close()


def _corrupt_profile_stores(targets) -> dict[str, str]:
    """``{profile: "corrupt"}`` for every scanned profile whose state.db this process has latched
    as structurally corrupt (the store's health latch). Lets Desktop tell an empty or partial list
    from a damaged store, including when some reads still succeed (#72046)."""
    return {name: StorageState.CORRUPT.value for name, home in targets
            if storage_health(profile_scope(home=Path(home))).storage_state() is StorageState.CORRUPT}


# Sidebar scan cache TTL: short enough that the UI never shows meaningfully stale data, long
# enough to coalesce the desktop's reconnect/focus/change poll bursts into one scan.
_SIDEBAR_CACHE_TTL_SECONDS = 5.0
_SIDEBAR_CACHE_MAX_ENTRIES = 32
_SIDEBAR_PROFILE_CACHE_MAX_ENTRIES = 512
_SIDEBAR_PROFILE_CACHE = OrderedDict()
_SIDEBAR_PROFILE_CACHE_LOCK = threading.Lock()
_SIDEBAR_SLICE_EXPIRIES: contextvars.ContextVar[Optional[list[float]]] = contextvars.ContextVar(
    "sidebar_slice_expiries", default=None
)


def _stat_fingerprint(path: Path):
    """Return identity + mutation metadata without opening the file."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _sidebar_db_fingerprint(db_path: Path):
    """Track SQLite content changes through the main DB and its WAL."""
    # SQLite creates a 0-byte -wal on read-only open when no writer is active; empty WAL carries zero frames.
    real = os.path.realpath(db_path) if os.path.islink(db_path) else db_path  # SQLite keeps the WAL beside it
    wal_fp = _stat_fingerprint(Path(f"{real}-wal"))
    if wal_fp is not None and wal_fp[2] == 0:
        wal_fp = None
    return (_stat_fingerprint(db_path), wal_fp)


def _managed_config_fingerprint():
    managed_dir = get_managed_dir()
    if managed_dir is None:
        return None
    return (str(managed_dir), _stat_fingerprint(managed_dir / "config.yaml"))


def _profile_entry_fingerprint(
    name: str,
    home: Any,
    *,
    projects_db_path: Optional[Callable[[Path], Path]] = None,
    include_storage_state: bool = False,
) -> tuple[Optional[Path], tuple[Any, ...]]:
    home_path = Path(home)
    scope = profile_scope(home=home_path)
    db_path = store_location(scope)
    db_fp = (str(db_path), _sidebar_db_fingerprint(db_path)) if db_path is not None else None
    projects_fp = None
    if projects_db_path:
        shared_projects = projects_db_path(home_path)
        legacy_projects = home_path / "projects.db"
        projects_paths = [shared_projects]
        if legacy_projects != shared_projects:
            projects_paths.append(legacy_projects)
        projects_fp = tuple(
            (str(path), _sidebar_db_fingerprint(path)) for path in projects_paths
        )
    storage_fp = storage_health(scope).storage_state().value if include_storage_state else None
    return db_path, (
        name, str(home_path), db_fp,
        _stat_fingerprint(home_path / "config.yaml"),
        _stat_fingerprint(home_path / "profile.yaml"),
        projects_fp, storage_fp,
    )


def _targets_fingerprint(
    targets,
    *,
    include_projects_db: bool = False,
    include_storage_state: bool = False,
) -> tuple[Any, ...]:
    projects_db_path = None
    if include_projects_db:
        from hermes_cli import projects_db
        projects_db_path = projects_db.projects_db_path
    entries = [
        _profile_entry_fingerprint(
            name, home, projects_db_path=projects_db_path,
            include_storage_state=include_storage_state,
        )[1]
        for name, home in targets
    ]
    return (_managed_config_fingerprint(), tuple(entries))


def _sidebar_targets_fingerprint(
    log_label: str,
    profile: Optional[str],
    *,
    include_projects_db: bool = False,
    include_storage_state: bool = False,
) -> tuple[Any, ...]:
    return _targets_fingerprint(
        _scoped_profile_targets(log_label, profile),
        include_projects_db=include_projects_db,
        include_storage_state=include_storage_state,
    )


def _profiles_sessions_fingerprint(arguments: dict[str, Any]) -> tuple[Any, ...]:
    profile = arguments.get("profile")
    targets = ([_cron_profile_home(profile)] if profile and profile != "all"
               else _profile_targets("GET /api/profiles/sessions"))
    owner = owner_rule() if arguments.get("exclude_pinned") else None
    return (_targets_fingerprint(targets, include_storage_state=True), owner)


def _sidebar_sessions_fingerprint(arguments: dict[str, Any]) -> tuple[Any, ...]:
    return _sidebar_targets_fingerprint(
        "GET /api/profiles/sessions/sidebar",
        arguments.get("recents_profile"),
        include_storage_state=True,
    )


def _sidebar_projects_tree_fingerprint(arguments: dict[str, Any]) -> tuple[Any, ...]:
    return _sidebar_targets_fingerprint(
        "GET /api/profiles/projects/tree",
        arguments.get("profile"),
        include_projects_db=True,
    )


def _sidebar_profile_cache_get(key):
    now = time.monotonic()
    with _SIDEBAR_PROFILE_CACHE_LOCK:
        item = _SIDEBAR_PROFILE_CACHE.get(key)
        if item is None:
            return None
        expires_at, value = item
        if expires_at is not None and now >= expires_at:
            _SIDEBAR_PROFILE_CACHE.pop(key, None)
            return None
        _SIDEBAR_PROFILE_CACHE.move_to_end(key)
        expiries = _SIDEBAR_SLICE_EXPIRIES.get()
        if expires_at is not None and expiries is not None:
            expiries.append(expires_at)
        return copy.deepcopy(value)


def _sidebar_profile_cache_put(key, value, *, ttl: Optional[float] = None):
    db_path, fingerprint = key[:2]
    snapshot = copy.deepcopy(value)
    expires_at = time.monotonic() + ttl if ttl is not None else None
    with _SIDEBAR_PROFILE_CACHE_LOCK:
        # A changed DB/WAL obsoletes every older parameter variant for that profile; drop
        # them eagerly rather than waiting for LRU pressure.
        for existing in [k for k in _SIDEBAR_PROFILE_CACHE
                         if k[0] == db_path and k[1] != fingerprint]:
            _SIDEBAR_PROFILE_CACHE.pop(existing, None)
        _SIDEBAR_PROFILE_CACHE[key] = (expires_at, snapshot)
        _SIDEBAR_PROFILE_CACHE.move_to_end(key)
        while len(_SIDEBAR_PROFILE_CACHE) > _SIDEBAR_PROFILE_CACHE_MAX_ENTRIES:
            _SIDEBAR_PROFILE_CACHE.popitem(last=False)


def _sidebar_profile_cache_clear():
    with _SIDEBAR_PROFILE_CACHE_LOCK:
        _SIDEBAR_PROFILE_CACHE.clear()


def _profile_state_db(home) -> Optional[Path]:
    return store_location(profile_scope(home=Path(home)))


def _no_store_file(name: str, errors: Optional[list[dict[str, str]]]) -> None:
    if errors is not None:
        errors.append({"profile": name, "error": "the sidebar reads a profile's session store file, and this "
                                                 "profile's store has no file"})


def _slice_has_rows(slices: dict[str, Any]) -> bool:
    return any(slices.get(key) for key in ("recents", "cron", "messaging"))


def _retryable_profile_errors(errors: list[dict[str, str]], scanned) -> list[dict[str, str]]:
    """Scan failures Retry can re-attempt. A latched corrupt store has its own notice."""
    corrupt = set(_corrupt_profile_stores(scanned))
    return [dict(err) for err in errors if err.get("profile") not in corrupt]


def _failed_load_slice(errors: list[dict[str, str]], **extra) -> dict[str, Any]:
    """Failed load: no ``sessions`` key. An empty list would read as data loss."""
    return {"failed": True, "retry": True, "errors": [dict(err) for err in errors], **extra}


def _profiles_failed(errors: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    return {
        err["profile"]: {"failed": True, "retry": True, "error": err.get("error", "")}
        for err in errors if err.get("profile")
    }


@dataclass
class _SingleflightCacheEntry:
    expires_at: float
    payload: Any
    fingerprint: Any
    encoded: Optional[tuple[bytes, str]] = None


def _sidebar_singleflight_cache(
    func: Optional[Callable[..., Any]] = None,
    *,
    fingerprint: Optional[Callable[[dict[str, Any]], Any]] = None,
):
    """Coalesce concurrent sidebar scans and reuse their response while target DBs are unchanged.

    Every uncached refresh opens every profile database; desktop poll bursts overlap identical
    scans in AnyIO worker threads, starving the uvicorn loop for the GIL. The TTL bounds UI
    staleness; ``fingerprint`` invalidates immediately when any target database, config, or
    served profile set changes; the single-flight lock guarantees one expensive scan at a time.
    Cached values are copied on dict store/hit so serialization or a caller cannot mutate shared
    state; HTTP callers reuse the pre-encoded ``(bytes, sha256)`` tuple.
    """
    if func is None:
        return functools.partial(_sidebar_singleflight_cache, fingerprint=fingerprint)

    signature = inspect.signature(func)
    cache: OrderedDict[Any, _SingleflightCacheEntry] = OrderedDict()
    cache_lock = threading.Lock()
    refresh_locks: dict[Any, tuple[threading.Lock, list[int]]] = {}

    @contextlib.contextmanager
    def _refresh(key):
        # Refcounted per-key plain Lock: distinct cache keys build concurrently while
        # contenders for the same key sleep in AnyIO worker threads without holding the GIL.
        with cache_lock:
            slot = refresh_locks.get(key)
            if slot is None:
                slot = (threading.Lock(), [0])
                refresh_locks[key] = slot
            slot[1][0] += 1
        try:
            with slot[0]:
                yield
        finally:
            with cache_lock:
                slot[1][0] -= 1
                if slot[1][0] == 0 and refresh_locks.get(key) is slot:
                    refresh_locks.pop(key, None)

    def _lookup_entry(key, current_fp, *, evict_mismatch: bool = False) -> Optional[_SingleflightCacheEntry]:
        now = time.monotonic()
        with cache_lock:
            item = cache.get(key)
            if item is None:
                return None
            if now >= item.expires_at:
                cache.pop(key, None)
                return None
            if item.fingerprint != current_fp:
                if evict_mismatch:
                    cache.pop(key, None)
                return None
            cache.move_to_end(key)
            return item

    def _store_entry(key, entry: _SingleflightCacheEntry) -> None:
        with cache_lock:
            cache[key] = entry
            cache.move_to_end(key)
            while len(cache) > _SIDEBAR_CACHE_MAX_ENTRIES:
                cache.popitem(last=False)

    def _encoded(entry: _SingleflightCacheEntry, encode_fn) -> tuple[bytes, str]:
        if entry.encoded is None:
            entry.encoded = encode_fn(entry.payload)
        return entry.encoded

    def _resolve(args, kwargs, *, encode_fn=None) -> tuple[Any, Optional[tuple[bytes, str]], bool]:
        """Return ``(payload, encoded, from_cache)`` via one shared lookup/lock/build/store path."""
        ttl = _SIDEBAR_CACHE_TTL_SECONDS
        if ttl <= 0:
            return func(*args, **kwargs), None, False

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple(bound.arguments.items())
        current_fp = fingerprint(bound.arguments) if fingerprint is not None else None
        entry = _lookup_entry(key, current_fp)
        if entry is not None:
            return entry.payload, (_encoded(entry, encode_fn) if encode_fn else None), True

        with _refresh(key):
            current_fp = fingerprint(bound.arguments) if fingerprint is not None else None
            entry = _lookup_entry(key, current_fp, evict_mismatch=True)
            if entry is not None:
                return entry.payload, (_encoded(entry, encode_fn) if encode_fn else None), True
            slice_expiries: list[float] = []
            expiry_token = _SIDEBAR_SLICE_EXPIRIES.set(slice_expiries)
            try:
                result = func(*args, **kwargs)
            finally:
                _SIDEBAR_SLICE_EXPIRIES.reset(expiry_token)
            # A 200 carrying errors[] is a FAILED profile scan, not a successful empty page.
            # Caching it would hold the empty recents in front of a store that has already
            # recovered, for the whole TTL.
            if isinstance(result, dict) and result.get("errors"):
                return result, None, False
            now = time.monotonic()
            # Cap the aggregate entry's lifetime at the earliest reused per-profile slice expiry
            # so a staggered all-profiles request cannot outlive a slice cached earlier.
            expires_at = min([now + ttl, *slice_expiries])
            if encode_fn is not None:
                encoded_ref = encode_fn(result)
                # ``result`` is never returned directly from ``response()``; ``wrapped()`` copies on hit.
                if expires_at > now:
                    _store_entry(key, _SingleflightCacheEntry(expires_at, result, current_fp, encoded_ref))
                return result, encoded_ref, False
            try:
                snapshot = copy.deepcopy(result)
            except Exception:  # health: allow BLE001 -- moved from wrapped(): log and return uncached on deepcopy error
                _log.exception("sidebar response could not be cached")
                return result, None, False
            if expires_at > now:
                _store_entry(key, _SingleflightCacheEntry(expires_at, snapshot, current_fp))
            return result, None, False

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        payload, _encoded_ref, from_cache = _resolve(args, kwargs)
        return copy.deepcopy(payload) if from_cache else payload

    def response(request: Request, *args, **kwargs):
        """Serve a cached conditional HTTP response, answering 304 without copying or re-encoding."""
        from hermes_cli.web_routers.sessions import (
            _conditional_list_response,
            _conditional_response_from_encoded,
            _encode_conditional_list,
        )

        payload, encoded_ref, _from_cache = _resolve(args, kwargs, encode_fn=_encode_conditional_list)
        if encoded_ref is None:
            return _conditional_list_response(request, payload)
        return _conditional_response_from_encoded(request, encoded_ref[0], encoded_ref[1])

    wrapped.response = response  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    return wrapped


def _csv_list(value: Optional[str]) -> list[str]:
    return [s.strip() for s in (value or "").split(",") if s.strip()]


def _fold_case(text: str) -> str:
    """Case-fold that matches whatever a client locale lowers to: Turkish dotted/dotless I fold to ``i``, so
    the server's matches are a superset of the client's own locale-aware filter, which still runs."""
    return text.casefold().replace("\u0307", "").replace("\u0131", "i")


class _PinnedReach:
    """Whether a listed row's delete would remove a pinned record, by the writer's own target walk
    (``delete_footprint``: every segment of the conversation, a sibling continuation, a delegate subtree),
    so no unlisted record escapes the check. A walk the store refuses counts as pinned: a clean-up must not
    offer what it cannot vouch for.

    The walk scans the store, so it runs only for rows that share a family with a pinned record. Every edge
    the walk follows (a continuation, a reset segment, a delegate child) is a parent link or a
    ``_delegate_from`` marker, so one read of those links per profile tells which rows can reach a pin."""

    def __init__(self, store, owner) -> None:
        self._store, self._owner = store, owner
        self._hot: Optional[set[str]] = None

    def _families_with_a_pin(self) -> set[str]:
        entries = self._store.sessions.list_sessions(
            SessionQuery(include_children=True, include_subagents=True, include_archived=True, include_hidden=True,
                         include_pinned=True, project_compression_tips=False),
            SessionWindow(limit=None), compact_rows=True, include_preview=False)
        link: dict[str, str] = {}  # union-find over parent links and delegate markers

        def root(sid: str) -> str:
            while (up := link.get(sid, sid)) != sid:
                link[sid] = link.get(up, up)
                sid = up
            return sid

        def join(child: str, parent: Optional[str]) -> None:
            if parent:
                link[root(child)] = root(parent)

        pinned = []
        for entry in entries:
            record = entry.session
            join(record.session_id, record.parent_session_id)
            if record.pinned:
                pinned.append(record.session_id)
        for sid in self._store.sessions.session_ids_with_model_config_key("_delegate_from") if pinned else ():
            record = self._store.sessions.get(sid)
            marker = None if record is None else record.model_config.get("_delegate_from")
            join(sid, marker if isinstance(marker, str) else None)
        hot = {root(sid) for sid in pinned}
        return {entry.session.session_id for entry in entries if root(entry.session.session_id) in hot}

    def __call__(self, row: dict[str, Any]) -> bool:
        if row.get("pinned"):
            return True
        if self._hot is None:
            self._hot = self._families_with_a_pin()
        if row["id"] not in self._hot:
            return False
        try:
            targets = self._store.runtime.delete_footprint(SessionId(row["id"]), owner=self._owner).targets
        except AuthorityRefusal:
            return True
        return any((record := self._store.sessions.get(SessionId(sid))) is not None and record.pinned for sid in targets)


@dataclass(frozen=True)
class _ListRowFilter:
    """Row predicates a client would otherwise apply over EVERY page (#165272): Desktop's History
    search (``search`` in a row's title, first-message preview or id, case-insensitive) and its
    clean-up dry run (``active_before``: last activity before that epoch; ``max_messages``;
    ``exclude_pinned``: no chat whose delete would remove a pinned record, by the delete's own target walk).
    While one is set the profile is read once and matched here, ``total`` counts the matches, and the
    archived view is a predicate (a pinned back-fill row outside it is not a match)."""

    archived: str
    search: str = ""
    active_before: Optional[float] = None
    max_messages: Optional[int] = None
    exclude_pinned: bool = False
    #: The owner rule the delete walk reads stored owners by (the canonical delete's own ``owner_rule()``).
    owner: Any = None

    @property
    def active(self) -> bool:
        return (bool(self.search) or self.active_before is not None or self.max_messages is not None
                or self.exclude_pinned)

    def matches(self, row: dict[str, Any], pinned: Optional[Callable[[dict[str, Any]], bool]]) -> bool:
        """``pinned``: the profile's :class:`_PinnedReach` while ``exclude_pinned`` is set."""
        if self.archived != "include" and bool(row.get("archived")) != (self.archived == "only"):
            return False
        haystack = _fold_case(f"{row.get('title') or ''}\n{row.get('preview') or ''}\n{row.get('id') or ''}")
        last_active = row.get("last_active") or row.get("started_at") or 0
        return ((not self.search or self.search in haystack)
                and (self.active_before is None or 0 < last_active < self.active_before)
                and (self.max_messages is None or (row.get("message_count") or 0) <= self.max_messages)
                and not (pinned is not None and pinned(row)))


@_sidebar_singleflight_cache(fingerprint=_profiles_sessions_fingerprint)
def _profiles_sessions_payload(
    limit: int = 20, offset: int = 0, min_messages: int = 0,
    archived: str = "exclude", order: str = "recent", profile: str = "all",
    source: str | None = None, sources: str | None = None, exclude_sources: str | None = None, full: bool = False,
    search: str = "", active_before: float | None = None, max_messages: int | None = None,
    exclude_pinned: bool = False, include_internal: bool = False):
    targets = ([_cron_profile_home(profile)] if profile and profile != "all"
               else _profile_targets("GET /api/profiles/sessions"))

    # Source scoping (see /api/sessions): recents pass exclude_sources=cron, the cron-jobs
    # section source=cron — two independent lists so cron sessions can't starve recents.
    source_filter = source or None
    sources_filter = _csv_list(sources) or None
    exclude_sources_filter = _csv_list(exclude_sources) or None
    filters = dict(
        source=source_filter, sources=sources_filter,
        exclude_sources=exclude_sources_filter, min_message_count=max(0, min_messages),
        include_archived=archived == "include", archived_only=archived == "only")
    # Over-fetch per profile so the merged+sorted window is correct for the requested page.
    # ``limit`` is already bounded to 500 by FastAPI; the offset is caller-controlled
    # pagination state, so include it instead of capping the source window at 500.
    # Otherwise page 3 of a 577-row profile is permanently empty even though ``total``
    # reports the remaining rows.
    per_profile = limit + offset
    row_filter = _ListRowFilter(archived=archived, search=search,
                                active_before=active_before, max_messages=max_messages,
                                exclude_pinned=exclude_pinned, owner=owner_rule() if exclude_pinned else None)

    hide_runs = not (source_filter or sources_filter or include_internal or archived == "only" or row_filter.search)

    merged: list[dict[str, Any]] = []
    totals: dict[str, int] = {}
    errors: list[dict[str, str]] = []
    now = time.time()
    ttl = _SIDEBAR_CACHE_TTL_SECONDS
    use_profile_cache = ttl > 0 and not row_filter.search
    managed_fp = _managed_config_fingerprint() if use_profile_cache else None
    for name, home in targets:
        cache_key = None
        subagent_scope = None
        if use_profile_cache:
            db_path, profile_fp = _profile_entry_fingerprint(name, home)
            if db_path is not None and db_path.exists():
                subagent_scope = subagent_listing_scope(
                    home, source=source_filter, sources=sources_filter,
                    exclude_sources=exclude_sources_filter)
                include_sub, excl_sub = subagent_scope
                cache_key = (
                    f"sess:{db_path}", (managed_fp, profile_fp), limit, offset, min_messages,
                    archived, order, source or "", sources or "", exclude_sources or "",
                    bool(full), active_before, max_messages, bool(exclude_pinned), row_filter.owner,
                    include_sub, tuple(excl_sub) if excl_sub else (), hide_runs,
                )
                cached_profile = _sidebar_profile_cache_get(cache_key)
                if cached_profile is not None:
                    raw_rows, count = cached_profile
                    totals[name] = count
                    merged.extend(_tag_rows(raw_rows, name, now))
                    continue

        def _read(store, name=name, home=home, cache_key=cache_key, subagent_scope=subagent_scope):
            include_subagents, exclude = (
                subagent_scope if subagent_scope is not None
                else subagent_listing_scope(
                    home, source=source_filter, sources=sources_filter,
                    exclude_sources=exclude_sources_filter))
            if hide_runs:
                exclude = hide_internal_sources(exclude, chosen=bool(exclude_sources_filter))
            scoped = {**filters, "exclude_sources": exclude, "include_subagents": include_subagents,
                      "exclude_oneshot_runs": hide_runs}
            rows = _session_rows(
                store, limit=None if row_filter.active else per_profile, offset=0,
                order_by_last_active=order == "recent",
                # Same SQL-level blob skip as /api/sessions.
                compact_rows=not full, include_pinned=True, **scoped)
            if row_filter.active:
                pinned = _PinnedReach(store, row_filter.owner) if row_filter.exclude_pinned else None
                rows = [row for row in rows if row_filter.matches(row, pinned)]
                count = len(rows)
            else:
                count = _session_count(store, **scoped)
            if cache_key is not None:
                _sidebar_profile_cache_put(cache_key, (rows, count), ttl=ttl)
            totals[name] = count
            merged.extend(_tag_rows(rows, name, now))
        _read_profile_db(name, home, errors, _read)

    sort_key = "last_active" if order == "recent" else "started_at"
    merged.sort(key=lambda s: s.get(sort_key) or s.get("started_at") or 0, reverse=True)
    if archived == "only" and not row_filter.active:
        # Pinned live chats back-fill this view, but cannot consume positions
        # in its archived-only cursor (whose total counts only archived rows).
        window = _pinned_window([s for s in merged if s.get("archived")], offset, limit)
        # Keep backfill after the window: clients retain only limit rows plus pins.
        window.extend(s for s in merged if s.get("pinned") and not s.get("archived"))
    else:
        window = _pinned_window(merged, offset, limit)
    if not full:
        _strip_session_list_rows(window)
    return {
        "sessions": window, "total": sum(totals.values()), "profile_totals": totals,
        "limit": limit, "offset": offset, "errors": errors,
        "storage": _corrupt_profile_stores(targets),
        **({"search": row_filter.search} if row_filter.search else {}),
    }


@sessions_router.get("/api/profiles/sessions")
def get_profiles_sessions(
    request: Request,
    # ``le=500`` caps the page size — this endpoint fans out across EVERY profile's state.db.
    # 500 (not 100) because desktop callers use limit=200 and the electron remote-merge
    # over-fetches ``limit + offset``.
    limit: int = Query(20, ge=0, le=500), offset: int = Query(0, ge=0), min_messages: int = 0,
    archived: str = "exclude", order: str = "recent", profile: str = "all",
    source: str | None = None, sources: str | None = None, exclude_sources: str | None = None, full: bool = False,
    search: str | None = None, active_before: float | None = None, max_messages: int | None = Query(None, ge=0),
    exclude_pinned: bool = False, include_internal: bool = False):
    """Unified, read-only session list aggregated across ALL profiles: opens each profile's
    ``state.db`` directly (no dashboard backend per profile) and tags rows with their owning
    ``profile``. Rows omit ``system_prompt`` / ``model_config`` unless ``full=1`` — same
    projection as ``/api/sessions``. ``search`` / ``active_before`` / ``max_messages`` /
    ``exclude_pinned`` filter rows server-side (:class:`_ListRowFilter`); the answer echoes the applied ``search``.

    One-shot, kanban and tool runs are left out as in ``/api/sessions``; a ``search`` finds them too.

    Clients revalidate this aggregate with If-None-Match, so it gets the same conditional
    treatment as ``/api/sessions`` (#165247): content ETag + no-cache, and a matching
    validator answered 304 with zero bytes off the pre-encoded cached response."""
    if archived not in ("exclude", "only", "include"):
        raise HTTPException(status_code=400, detail="archived must be one of: exclude, only, include")
    if order not in ("created", "recent"):
        raise HTTPException(status_code=400, detail="order must be one of: created, recent")
    kwargs = dict(
        limit=limit, offset=offset, min_messages=min_messages, archived=archived, order=order,
        profile=profile, source=source, sources=sources, exclude_sources=exclude_sources,
        full=full, search=_fold_case((search or "").strip()), active_before=active_before,
        max_messages=max_messages, exclude_pinned=exclude_pinned, include_internal=include_internal,
    )
    if request is None:
        return _profiles_sessions_payload(**kwargs)
    return _profiles_sessions_payload.response(request, **kwargs)


@_sidebar_singleflight_cache(fingerprint=_sidebar_sessions_fingerprint)
def _sidebar_sessions_payload(
    recents_profile: str = "all", recents_limit: int = 20, recents_exclude: str | None = None,
    cron_limit: int = 50, messaging_limit: int = 100, messaging_exclude: str | None = None,
    messaging_sources: str | None = None):
    """Batched sidebar session slices (recents / cron / messaging) — one profile-DB open per
    refresh instead of three ``/api/profiles/sessions`` calls. Same row projection and 300s
    active heuristic as the per-slice endpoint; all slices use ``min_messages=1`` /
    ``archived=exclude`` / recency order.

    ``recents_profile`` scopes the WHOLE payload, not just recents — the sidebar has one
    scope, so a concrete profile must never show another profile's Telegram threads or
    cronjobs; ``all`` asks for everything.

    ``messaging_sources`` names the platforms the messaging slice lists. An exclusion alone lets every
    source nobody thought of (``--source my-script``) take places from the chats (#169776).

    See #42651, #65710, #70629.
    """
    targets = _profile_targets("GET /api/profiles/sessions/sidebar")

    recents_scope = (recents_profile or "all").strip() or "all"
    recents_exclude_list = [s for s in (recents_exclude or "").split(",") if s.strip()]
    messaging_exclude_list = [s for s in (messaging_exclude or "").split(",") if s.strip()]
    messaging_source_list = _csv_list(messaging_sources)
    # (source, sources, exclude) per slice; ``source=cron`` is the implicit cron taxonomy.
    slice_scope = {"recents": (None, None, recents_exclude_list), "cron": ("cron", None, None),
                   "messaging": (None, messaging_source_list, messaging_exclude_list)}
    cap = {"recents": min(max(recents_limit, 1), 500), "cron": min(max(cron_limit, 1), 500),
           "messaging": min(max(messaging_limit, 1), 500)}
    rows: dict[str, list[dict[str, Any]]] = {k: [] for k in slice_scope}
    recents_truncated: dict[str, bool] = {}
    messaging_totals: dict[str, int] = {}
    profile_totals: dict[str, dict[str, float]] = {}
    errors: list[dict[str, str]] = []
    now = time.time()

    def _slice(store, key, recents_subagents=(False, None)):
        source, sources, exclude = slice_scope[key]
        # Only recents takes subagent runs (sessions.show_subagents); cron/messaging keep shape.
        include_subagents, exclude = recents_subagents if key == "recents" else (False, exclude)
        # include_pinned: a pinned conversation must reach the sidebar even when it has aged
        # past the window, or its Pinned row renders empty.
        return _session_rows(
            store, source=source, sources=sources or None, exclude_sources=exclude or None, limit=cap[key], offset=0,
            min_message_count=1, include_archived=False, archived_only=False,
            order_by_last_active=True, compact_rows=True, include_pinned=True,
            include_subagents=include_subagents)

    def _build_slices(store, cache_key, recents_subagents):
        # ``usage`` is aggregated in SQL rather than over the recents window: the window is a
        # page, and a total that shrank when you scrolled would be worse than no total at all.
        recents = _slice(store, "recents", recents_subagents)
        usage = store.usage.usage_totals()
        # How many rows the recents slice would hold unpaged, so a header can state the profile's
        # real size. Counted here, inside the per-store cache, so it costs one COUNT per change
        # of the store and nothing per refresh.
        include_subagents, exclude = recents_subagents
        sessions = _session_count(store, exclude_sources=exclude, min_message_count=1, include_subagents=include_subagents)
        messaging = _slice(store, "messaging")
        # A slice short of its cap is the whole list; only a full one needs the COUNT.
        messaging_total = len(messaging) if len(messaging) < cap["messaging"] else _session_count(
            store, sources=messaging_source_list or None, exclude_sources=messaging_exclude_list or None,
            min_message_count=1)
        slices = {"recents": recents,
                  "usage": {"tokens": usage.tokens, "cost_usd": usage.cost_usd, "sessions": sessions},
                  "cron": _slice(store, "cron"), "messaging": messaging, "messaging_total": messaging_total}
        _sidebar_profile_cache_put(cache_key, slices)
        return slices

    scanned = []
    contributed: set = set()
    for name, home in targets:
        if recents_scope != "all" and name != recents_scope:
            continue
        scanned.append((name, home))
        db_path = _profile_state_db(home)
        if db_path is None:
            _no_store_file(name, errors)
            continue
        if not db_path.exists():
            continue
        recents_subagents = subagent_listing_scope(home, exclude_sources=recents_exclude_list or None)
        profile_cache_key = (str(db_path), _sidebar_db_fingerprint(db_path), cap["recents"],
                             tuple(recents_exclude_list), cap["cron"], cap["messaging"],
                             tuple(messaging_exclude_list), tuple(messaging_source_list), recents_subagents[0])
        slices = _sidebar_profile_cache_get(profile_cache_key)
        if slices is None:
            slices = _read_profile_db(
                name, home, errors,
                lambda store: _build_slices(store, profile_cache_key, recents_subagents))
            if slices is None:
                continue
        if _slice_has_rows(slices):
            contributed.add(name)
        # A full window means more rows remain on disk — all "load more" needs, at no cost
        # beyond the rows already read. Pinned rows count: they occupy LIMIT slots, and a
        # short list has nothing past the page for the pin back-fill to add, so pins cannot
        # fake a full page (#81484).
        recents_truncated[name] = len(slices["recents"]) >= cap["recents"]
        profile_totals[name] = slices["usage"]
        messaging_totals[name] = slices["messaging_total"]
        for key in slice_scope:
            rows[key].extend(_tag_rows(slices[key], name, now))

    def _window(key: str) -> list[dict[str, Any]]:
        rows[key].sort(key=_recency, reverse=True)
        win = _pinned_window(rows[key], 0, cap[key])
        _strip_session_list_rows(win)
        return win

    storage = _corrupt_profile_stores(scanned)
    retryable = _retryable_profile_errors(errors, scanned)
    failed_names = {err["profile"] for err in retryable if err.get("profile")}
    corrupt = set(storage)
    live = [name for name, _home in scanned if name not in corrupt]
    scoped_failed = (
        recents_scope != "all"
        and recents_scope in failed_names
        and recents_scope not in contributed
    )
    all_failed = (
        recents_scope == "all"
        and bool(live)
        and not contributed
        and all(name in failed_names for name in live)
    )
    if scoped_failed or all_failed:
        # The whole answer is this profile's (or every profile's) failed scan.
        # Do not include ``sessions``: an empty list is a successful read.
        return {
            "recents": _failed_load_slice(
                retryable, profiles_truncated={}, profiles_usage={}),
            "cron": _failed_load_slice(retryable),
            "messaging": _failed_load_slice(retryable, total=0),
            "errors": errors, "storage": storage}

    # The merged window below applies the recents cap across profiles, so it can hide a
    # profile's oldest rows even when that profile's own slice came back short of the cap.
    # Flag whatever the window drops, counted on the tagged rows themselves rather than
    # inferred from the usage totals (#169998).
    recents_before: dict[str, int] = {}
    for row in rows["recents"]:
        recents_before[row["profile"]] = recents_before.get(row["profile"], 0) + 1
    windowed = _window("recents")
    shown: dict[str, int] = {}
    for row in windowed:
        shown[row["profile"]] = shown.get(row["profile"], 0) + 1
    recents_truncated = {name: truncated or shown.get(name, 0) < recents_before.get(name, 0)
                         for name, truncated in recents_truncated.items()}

    body: dict[str, Any] = {
        "recents": {"sessions": windowed, "profiles_truncated": recents_truncated,
                    "profiles_usage": profile_totals},
        "cron": {"sessions": _window("cron")},
        "messaging": {"sessions": _window("messaging"), "total": sum(messaging_totals.values()),
                      "profile_totals": messaging_totals},
        "errors": errors, "storage": storage}
    # A sibling profile still listed does not make the failed profile's absence
    # a successful empty slice. Stamp that profile as a failed load with Retry.
    failed = _profiles_failed(retryable)
    if failed:
        body["profiles_failed"] = failed
        for key in ("recents", "cron", "messaging"):
            body[key]["profiles_failed"] = failed
            body[key]["errors"] = [dict(err) for err in retryable]
    return body


@sessions_router.get("/api/profiles/sessions/sidebar")
def get_profiles_sessions_sidebar(
    request: Request = None,
    recents_profile: str = "all", recents_limit: int = 20, recents_exclude: str | None = None,
    cron_limit: int = 50, messaging_limit: int = 100, messaging_exclude: str | None = None,
    messaging_sources: str | None = None):
    """The batched sidebar read with the conditional treatment ``/api/sessions`` gets (#165247).

    The payload comes from the singleflight cache, keyed on the query parameters ONLY; the
    ETag / If-None-Match handling is stamped per request on top of it, so a revalidation that
    changed nothing answers 304 off the cached payload: zero bytes, no profile re-scan.
    An in-process call without a request keeps the plain dict contract.
    """
    kwargs = dict(
        recents_profile=recents_profile, recents_limit=recents_limit,
        recents_exclude=recents_exclude, cron_limit=cron_limit,
        messaging_limit=messaging_limit, messaging_exclude=messaging_exclude,
        messaging_sources=messaging_sources,
    )
    if request is None:
        return _sidebar_sessions_payload(**kwargs)
    return _sidebar_sessions_payload.response(request, **kwargs)


def _merge_by_id(into: dict[str, dict[str, Any]], entries: list[dict[str, Any]], child_key: str) -> None:
    """Fold ``entries`` into ``into`` by id, recursing through one child list (repos merge
    their lanes, lanes merge their sessions). Counts add up; everything else is
    first-writer, since the entries describe the same path either way."""
    for entry in entries:
        existing = into.get(entry["id"])
        if existing is None:
            into[entry["id"]] = entry
            continue
        if child_key == "sessions":
            existing["sessions"].extend(entry.get("sessions") or [])
        else:
            children: dict[str, dict[str, Any]] = {c["id"]: c for c in existing.get(child_key) or []}
            _merge_by_id(children, entry.get(child_key) or [], "sessions")
            existing[child_key] = list(children.values())
        if "sessionCount" in existing:
            existing["sessionCount"] = (existing.get("sessionCount") or 0) + (entry.get("sessionCount") or 0)


def _merge_profile_tree(
    merged: dict[str, dict[str, Any]], projects: list[dict[str, Any]], profile: str,
    preview_limit: int) -> None:
    """Fold one profile's projects into the shared tree, keyed by folder: the same checkout
    in two profiles is one group, as is ``__no_project__`` (else one "Home" per profile), and
    a declared project (``p_<hash>``) folds with another profile's auto entry for the same
    folder. Sessions carry the owning profile; a group header never claims a single owner."""
    for project in projects:
        lane_sessions = (s for r in project.get("repos") or []
                         for lane in r.get("groups") or []
                         for s in lane.get("sessions") or [])
        for session in [*lane_sessions, *(project.get("previewSessions") or [])]:
            session["profile"] = profile
            session["is_default_profile"] = profile == "default"

        # Same folder-identity notion the per-profile tree builder uses (``_path_key``):
        # shape-derived — Windows paths case-fold on any host, separators unify, NFC —
        # so the cross-profile merge agrees by construction with the trees it merges.
        from tui_gateway.project_tree import _path_key
        key = _path_key(project.get("path") or project["id"])
        # A per-profile read is merged again by its caller, which cannot compute this key.
        project["mergeKey"] = key
        existing = merged.get(key)
        if existing is None:
            merged[key] = project
            continue

        # A declared project carries the label, color and icon the user chose, so it wins
        # the identity when it meets another profile's auto entry.
        if existing.get("isAuto") and not project.get("isAuto"):
            existing, project = project, existing
            merged[key] = existing
        # Archived in one profile only: the folder is still in use in the other.
        if not project.get("inArchivedProject"):
            existing.pop("inArchivedProject", None)
        if linked := {*(existing.get("linkedCwds") or []), *(project.get("linkedCwds") or [])}:
            existing["linkedCwds"] = sorted(linked)

        repos: dict[str, dict[str, Any]] = {r["id"]: r for r in existing.get("repos") or []}
        _merge_by_id(repos, project.get("repos") or [], "groups")
        existing["repos"] = list(repos.values())
        for total_key in ("sessionCount", "totalTokens", "totalCostUsd"):
            existing[total_key] = (existing.get(total_key) or 0) + (project.get(total_key) or 0)
        existing["lastActive"] = max(existing.get("lastActive") or 0, project.get("lastActive") or 0)
        previews = (existing.get("previewSessions") or []) + (project.get("previewSessions") or [])
        previews.sort(key=_recency, reverse=True)
        existing["previewSessions"] = previews[:preview_limit]


@_sidebar_singleflight_cache(fingerprint=_sidebar_projects_tree_fingerprint)
def _projects_tree_payload(preview_limit: int = 3, session_limit: int = 2000, profile: Optional[str] = None):
    """Build the merged multi-profile project tree (cached by fingerprint + query args)."""
    from tui_gateway import server as gateway_server
    merged: dict[str, dict[str, Any]] = {}
    scoped_session_ids: list[str] = []
    errors: list[dict[str, str]] = []
    ttl = _SIDEBAR_CACHE_TTL_SECONDS
    use_profile_cache = ttl > 0
    managed_fp = _managed_config_fingerprint() if use_profile_cache else None
    projects_db_path = None
    if use_profile_cache:
        from hermes_cli import projects_db
        projects_db_path = projects_db.projects_db_path

    for name, home in _scoped_profile_targets("GET /api/profiles/projects/tree", profile):
        cache_key = None
        if use_profile_cache:
            db_path, profile_fp = _profile_entry_fingerprint(name, home, projects_db_path=projects_db_path)
            if db_path is not None and db_path.exists():
                cache_key = (f"tree:{db_path}", (managed_fp, profile_fp), preview_limit, session_limit)
                cached_profile = _sidebar_profile_cache_get(cache_key)
                if cached_profile is not None:
                    raw_projects, cached_scoped = cached_profile
                    _merge_profile_tree(merged, raw_projects, name, preview_limit)
                    scoped_session_ids.extend(cached_scoped)
                    continue

        def _read(store, name=name, home=home, cache_key=cache_key):
            with _hermes_home_scope(home):
                tree, _active_id = gateway_server._build_project_tree(
                    None, preview_limit=preview_limit, hydrate=False, session_limit=session_limit,
                    include_discovered=False, persistence=store)
                if cache_key is not None:
                    _sidebar_profile_cache_put(cache_key, (tree["projects"], tree["scoped_session_ids"]), ttl=ttl)
                _merge_profile_tree(merged, tree["projects"], name, preview_limit)
                scoped_session_ids.extend(tree["scoped_session_ids"])
        _read_profile_db(name, home, errors, _read)

    # active_id is None: ownership is per profile, so no project is "the active one" here.
    projects = sorted(merged.values(), key=lambda p: p.get("lastActive") or 0, reverse=True)
    return {"projects": projects, "active_id": None, "scoped_session_ids": scoped_session_ids,
            "errors": errors}


@sessions_router.get("/api/profiles/projects/tree")
def get_profiles_projects_tree(
    preview_limit: int = 3, session_limit: int = 2000, profile: Optional[str] = None,
    request: Request = None):
    """Project tree for every profile at once, for the all-profiles sidebar.

    ``projects.tree`` over JSON-RPC answers for the backend's own profile only; this runs the
    same builder once per profile against its ``state.db``, scoping the other inputs
    (projects.db, repo-scan policy, junk filters) through the home override. Discovery is
    off: a repo with zero sessions is the same repo in every profile (the disk scan would
    multiply empty lanes by the profile count), and discovery is the one part of the builder
    that writes (policy reconciliation), which a read-only fan-out must not do.

    ``profile`` limits the scan to that one profile: a native grant may read only its own, so
    the Desktop merges one such read per profile by each project's ``mergeKey``.
    Honors If-None-Match / ETag (304 Not Modified) off the pre-encoded cached payload.
    """
    kwargs = dict(preview_limit=preview_limit, session_limit=session_limit, profile=profile)
    if request is None:
        return _projects_tree_payload(**kwargs)
    return _projects_tree_payload.response(request, **kwargs)




# `gh pr create` prints the PR url and nothing else, so a tool result whose whole output IS a
# PR url means this session opened that PR; a url inside prose is a session TALKING about one.
_PR_URL_RE = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+/pull/(\d+)/?$")


def _pr_url_from_tool_output(content: str) -> Optional[tuple[int, str]]:
    """The (number, url) a tool result announces, or None."""
    try:
        output = (json.loads(content) or {}).get("output")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
    if not isinstance(output, str):
        return None
    match = _PR_URL_RE.match(output.strip())
    return (int(match.group(1)), match.group(0)) if match else None


@sessions_router.post("/api/profiles/sessions/pull-requests")
def post_profiles_sessions_pull_requests(body: SessionPrScanBody, profile: Optional[str] = None):
    """The PR each of these sessions opened, recovered from its own transcript: a session
    that starts in the main checkout and works in a worktree has no branch of its own, so
    its PR is invisible to the branch join — but ``gh pr create`` ran in the conversation
    (see ``_pr_url_from_tool_output``). Read-only across every profile."""
    wanted = list(dict.fromkeys(s for s in (body.ids or []) if s))[:2000]
    if not wanted:
        return {"pull_requests": {}, "scanned": []}

    found: dict[str, dict[str, Any]] = {}

    def _read(store):
        for pr in store.messages.find_pr_url_hits(wanted):
            parsed = _pr_url_from_tool_output(pr.content)
            if parsed:
                # Oldest-first, so a later `gh pr create` (the replacement PR) wins.
                found[pr.session_id] = {"number": parsed[0], "url": parsed[1]}

    for name, home in _scoped_profile_targets("POST /api/profiles/sessions/pull-requests", profile):
        _read_profile_db(name, home, None, _read)

    # ``scanned``: every id looked at, so the caller can remember "nothing there".
    return {"pull_requests": found, "scanned": wanted}


def _agents_locate_cannot_read(read: set[str]) -> list[dict[str, str]]:
    """The agents ``_profile_targets`` leaves out whose chats may still exist: one a plugin runs elsewhere
    and one whose delete did not finish. Asking either by id is refused too, never "not found"."""
    from hermes_cli import profiles as profiles_mod
    from hermes_cli.profiles_remove import unfinished_deletes
    try:
        names = [name for name, _home in profiles_mod.profiles_to_serve(
            multiplex=True, include_standalone=True, include_parked=True, include_run_elsewhere=True)]
        names += [name for name, _home in unfinished_deletes()]
    except Exception:  # health: allow BLE001 -- an unlisted agent proves nothing missing, whatever broke
        _log.exception("POST /api/profiles/sessions/locate: profile enumeration failed")
        return [{"profile": "all", "error": "Could not list the profiles."}]
    left_out = [name for name in dict.fromkeys(names) if name not in read]
    return [{"profile": name, "error": "This profile is not served here."}
            for name in scope_to_launch_profile(left_out)]


def _locate_sessions(wanted: list[str]) -> dict[str, Any]:
    found: dict[str, list[str]] = {}
    agents: list[str] = []
    errors: list[dict[str, str]] = []

    for name, home in _profile_targets("POST /api/profiles/sessions/locate"):
        try:
            db_path = _profile_state_db(home)
            if db_path is None or not db_path.stat().st_size:
                raise FileNotFoundError("the session store is not initialized")
            # Not ``_read_profile_db``: its opener may add columns to a store that lags this version.
            with open_persistence_reader(db_path, check_drift=True) as store:
                held = [sid for sid in wanted if store.sessions.resolve_id(sid)]
        except Exception as exc:  # health: allow BLE001 -- one unread store is that agent's error, never the others'
            _warn_profile_read_error(name, exc)
            errors.append({"profile": name, "error": "Could not read the session store."})
            continue
        agents.append(name)
        for sid in held:
            found.setdefault(sid, []).append(name)

    errors += _agents_locate_cannot_read({*agents, *(err["profile"] for err in errors)})
    return {"found": found, "missing": [] if errors else [sid for sid in wanted if sid not in found],
            "agents": agents, "errors": errors}


@sessions_router.post("/api/profiles/sessions/locate")
async def post_profiles_sessions_locate(body: SessionLocateBody):
    """Which agents hold each of these chats, answered as ``GET /api/sessions/{id}?profile=`` would for every
    agent. ``agents`` are the ones whose store was read. ``missing`` is empty while any agent is in
    ``errors``: a chat is only proven gone by every store. Asking creates, migrates and repairs nothing.
    With ``rows``, also what that read answers for each holder; one that fails is left out."""
    answer = await run_in_threadpool(_locate_sessions, list(dict.fromkeys(body.ids)))
    if body.rows:
        from hermes_cli.web_routers.sessions import get_session_detail
        rows: dict[str, dict[str, Any]] = {}
        for sid, holders in answer["found"].items():
            for name in holders:
                with contextlib.suppress(HTTPException):  # deleted since: the caller asks that agent by id
                    rows.setdefault(sid, {})[name] = await get_session_detail(sid, profile=name)
        answer["rows"] = rows
    return answer


@functools.partial(coalesced_read, thread_runner=lambda func: run_in_threadpool(func))
def _read_profiles():
    from hermes_cli import profiles as profiles_mod
    try:
        # Polled by the Desktop on every focus/roster tick: never walk skill trees in-request.
        profiles = [_profile_to_dict(p) for p in profiles_mod.list_profiles(lazy_skill_count=True)]
        from hermes_cli.gateway_connections import local_machine_display_name
        machine_name = local_machine_display_name()
        if machine_name:
            for row in profiles:
                if (row.get("name") == "default" and not (row.get("display_name") or "").strip()
                        and not (row.get("bot_title") or "").strip()):
                    row["display_name"] = machine_name
                    row["display_name_from_machine"] = True
    except Exception:
        _log.exception("GET /api/profiles failed; falling back to profile directory scan")
        profiles = _fallback_profile_dicts(profiles_mod)
    return {"profiles": scope_to_launch_profile(profiles, lambda row: row.get("name")),
            "locate_sessions": True,  # a client asks ``sessions/locate`` only of a gateway that says so
            "unfinished_deletes": scope_to_launch_profile(_unfinished_delete_rows(), lambda row: row["name"])}


def _unfinished_delete_rows() -> list[dict[str, str]]:
    """What ``hermes profile list`` shows as delete incomplete, with its finish-or-keep remedy."""
    from hermes_cli.profiles_remove import delete_incomplete_message, unfinished_deletes
    rows = []
    try:
        for name, path in unfinished_deletes():
            if message := delete_incomplete_message(name, path):  # None once a racing delete finished
                rows.append({"name": name, "path": str(path), "message": message})
    except OSError:  # never 500 the profile list over the notice beside it
        _log.exception("GET /api/profiles could not list unfinished profile deletes")
        return []
    return rows


_DEFAULT_PROFILE_TO_DICT = _profile_to_dict
_PROFILES_LIST_CACHE_TTL_S = 2.0
_PROFILES_LIST_CACHE_LOCK = threading.Lock()
# (fingerprint, monotonic_ts, body_bytes, etag)
_PROFILES_LIST_CACHE: Optional[tuple[Any, float, bytes, str]] = None


def _invalidate_profiles_list_cache() -> None:
    global _PROFILES_LIST_CACHE
    with _PROFILES_LIST_CACHE_LOCK:
        _PROFILES_LIST_CACHE = None


def _profiles_stat_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _profiles_list_fingerprint() -> Optional[tuple[Any, ...]]:
    """Cheap stat fingerprint of profile roster metadata; returns None if monkeypatched."""
    from hermes_cli import profiles as profiles_mod
    from hermes_cli import profiles_remove
    if _profile_to_dict is not _DEFAULT_PROFILE_TO_DICT:
        return None
    if getattr(profiles_mod.list_profiles, "__module__", None) != "hermes_cli.profiles":
        return None
    if getattr(profiles_remove.delete_incomplete_message, "__module__", None) != "hermes_cli.profiles_remove":
        return None
    if getattr(profiles_remove.unfinished_deletes, "__module__", None) != "hermes_cli.profiles_remove":
        return None
    default_home = str(profiles_mod.get_profile_dir("default"))
    process_home = str(get_process_hermes_home())
    launch_scope = isolated_launch_profile()
    profiles_dir = os.path.join(default_home, "profiles")
    sub_sigs: list[tuple[str, Optional[tuple[int, int]], Optional[tuple[int, int]], Optional[tuple[int, int]], Optional[tuple[int, int]]]] = []
    try:
        with os.scandir(profiles_dir) as it:
            entries = sorted((e.name, e.path) for e in it if e.is_dir(follow_symlinks=False))
    except OSError:
        entries = []
    for ename, epath in entries:
        sub_sigs.append((
            ename,
            _profiles_stat_sig(os.path.join(epath, "profile.json")),
            _profiles_stat_sig(os.path.join(epath, "config.yaml")),
            _profiles_stat_sig(os.path.join(epath, "gateway_state.json")),
            _profiles_stat_sig(os.path.join(epath, ".deleted")),
        ))
    return (
        default_home,
        process_home,
        launch_scope,
        _profiles_stat_sig(os.path.join(default_home, "active_profile")),
        _profiles_stat_sig(os.path.join(default_home, "profile.json")),
        _profiles_stat_sig(os.path.join(default_home, "config.yaml")),
        _profiles_stat_sig(os.path.join(default_home, "gateway_state.json")),
        _profiles_stat_sig(profiles_dir),
        tuple(sub_sigs),
    )


@router.get("/api/profiles")
async def list_profiles_endpoint(request: Request = None):
    global _PROFILES_LIST_CACHE
    if request is None:
        return await _read_profiles()
    from hermes_cli.web_routers.sessions import (
        _conditional_list_response, _conditional_response_from_encoded, _encode_conditional_list,
    )
    fp = _profiles_list_fingerprint()
    if fp is None:
        return _conditional_list_response(request, await _read_profiles())
    now = time.monotonic()
    with _PROFILES_LIST_CACHE_LOCK:
        cached = _PROFILES_LIST_CACHE
    if cached is not None and cached[0] == fp and (now - cached[1]) < _PROFILES_LIST_CACHE_TTL_S:
        return _conditional_response_from_encoded(request, cached[2], cached[3])
    payload = await _read_profiles()
    body, etag = _encode_conditional_list(payload)
    with _PROFILES_LIST_CACHE_LOCK:
        _PROFILES_LIST_CACHE = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


@router.post("/api/profiles")
async def create_profile_endpoint(body: ProfileCreate):
    explicit_source = (body.clone_from or "").strip()
    if explicit_source:
        # Clone config/skills/SOUL (or full state when clone_all) from the named source.
        clone_from, clone_config = explicit_source, not body.clone_all
    elif body.clone_all:
        # Historical dashboard behavior: clone-all with no explicit source copies default.
        clone_from, clone_config = "default", False
    else:
        clone_from = "default" if body.clone_from_default else None
        clone_config = body.clone_from_default
    from hermes_cli.profile_provision import CREATE_REFUSALS, ProfileCreateRequest, provision_profile
    provider = (body.provider or "").strip()
    model = (body.model or "").strip()
    request = ProfileCreateRequest(
        name=body.name, clone_from=clone_from, clone_all=body.clone_all, clone_config=clone_config,
        no_skills=body.no_skills, description=body.description, clone_channels=body.clone_channels,
        soul=body.soul,
        model=model, provider=provider, model_validate_in=get_process_hermes_home(),
        mcp_servers=tuple(body.mcp_servers), keep_skills=tuple(body.keep_skills),
        mirror_credentials=body.mirror_credentials, share_auth=body.share_auth)
    with _profile_errors("POST /api/profiles failed", not_found=(),
                         bad_request=CREATE_REFUSALS):
        # Off the loop: creation asks a live multiplexer to serve the profile now over its control
        # socket, and on the gateway's own listener (the Webapp) that socket answers on this loop.
        result = await asyncio.to_thread(provision_profile, request)
    _invalidate_profiles_list_cache()
    path = result.path

    # Hub installs spawn async, scoped via `-p <name>` (a fresh subprocess re-binds
    # skills_hub.SKILLS_DIR at import). PIDs go back for the UI to poll.
    def _spawn_install(ident: str):
        return _spawn_hermes_action(["-p", body.name, "skills", "install", ident, "--yes"],
                                    _hub_action_name("install", ident, body.name)).pid

    hub_installs: list[dict[str, Any]] = [
        {"identifier": ident, "pid": _best_effort(
            "Spawning hub-skill install %s for new profile %s failed", ident, body.name,
            fn=lambda: _spawn_install(ident))}
        for ident in ((i or "").strip() for i in body.hub_skills) if ident]

    return {"ok": True, "name": body.name, "path": str(path), "model_set": result.model_set,
            "model_error": result.model_error, "mcp_written": result.mcp_written,
            "skills_disabled": result.skills_disabled, "hub_installs": hub_installs,
            "soul_set": body.soul is not None, "warnings": result.warnings}


router.include_router(market_setup.router)


@router.get("/api/profiles/catalog")
def list_catalog_profiles(request: Request, include_entries: bool = True):
    from hermes_cli.agent_catalog import catalog_entries_payload
    from hermes_cli.marketplace.install import installed_agents, offered_model_key

    market_setup.validate_query(request, "include_entries")
    installed = installed_agents(live=include_entries)
    if not include_entries:
        return {"installed": installed}
    return {"installed": installed, "entries": catalog_entries_payload(), "model_key": offered_model_key()}


@router.post("/api/profiles/catalog")
def install_catalog_profile(body: ProfileCatalogInstall, request: Request):
    from hermes_cli.marketplace.install import install_agent
    from hermes_cli.profiles import normalize_profile_name

    market_setup.validate_query(request)
    with market_setup.market_errors():
        name = normalize_profile_name(body.name)
        if name == "default":
            raise HTTPException(400, detail="Choose a name other than the default profile.")
        market_setup.require_writable(name)
        # Pass review guards to the installer itself: a separate lookup can race a refresh.
        guards = body.model_dump(include={"expected_version", "expected_sha"}, exclude_none=True)
        result = install_agent(body.id, name, display_name=body.display_name,
                               use_model_key=body.use_model_key, **guards)
    return {"name": result.path.name, "warnings": result.warnings}


@router.get("/api/profiles/active")
async def get_active_profile_endpoint():
    """``active`` is the sticky default written by ``hermes profile use`` (what new CLI
    invocations pick up); ``current`` is the profile this running dashboard is scoped to."""
    from hermes_cli import profiles as profiles_mod

    def _run():
        # Both reads touch the filesystem; one hop so sidebar polling costs one round-trip.
        def _or_default(fn, on_error="default"):
            try:
                return fn() or "default"
            except Exception:
                return on_error
        # A dashboard that cannot name its own home must not read as the machine
        # dashboard: "default" is exactly what lets the SPA adopt the sticky profile.
        return {"active": _or_default(profiles_mod.get_active_profile),
                "current": _or_default(profiles_mod.get_active_profile_name, on_error="custom")}

    return await run_in_threadpool(_run)


@router.post("/api/profiles/active")
async def set_active_profile_endpoint(body: ProfileActiveUpdate):
    """Set the sticky active profile (mirrors ``hermes profile use``); does not retarget the
    running dashboard, only subsequent CLI commands and gateways."""
    from hermes_cli import profiles as profiles_mod
    with _profile_errors("POST /api/profiles/active failed"):
        # Stats the target, creates the state directory, writes via temp file + replace.
        await run_in_threadpool(profiles_mod.set_active_profile, body.name)
    _invalidate_profiles_list_cache()
    return {"ok": True, "active": profiles_mod.normalize_profile_name(body.name)}


@router.get("/api/profiles/{name}/setup-command")
async def get_profile_setup_command(name: str):
    return {"command": _profile_setup_command(name)}


# (executable, flag): None = takes one quoted `sh -lc '…'` string after -e; "" = argv follows
# the executable directly (kitty).
_LINUX_TERMINALS = (
    ("x-terminal-emulator", "-e"), ("gnome-terminal", "--"), ("konsole", "-e"),
    ("xfce4-terminal", None), ("mate-terminal", None), ("lxterminal", None),
    ("tilix", "-e"), ("alacritty", "-e"), ("kitty", ""), ("xterm", "-e"))


def _linux_terminal_commands(command: str) -> list:
    sh = ["sh", "-lc", command]
    quoted = f"sh -lc '{command}'"
    return [
        (exe, [exe, "-e", quoted] if flag is None else [exe, *([flag] if flag else []), *sh])
        for exe, flag in _LINUX_TERMINALS]


@router.post("/api/profiles/{name}/open-terminal")
async def open_profile_terminal_endpoint(name: str):
    with _profile_errors("POST /api/profiles/%s/open-terminal failed", name):
        command = _profile_setup_command(name)

        if sys.platform.startswith("win"):
            from hermes_platform.resolver.windows_system import system_tool
            subprocess.Popen(["cmd.exe", "/c", "start", "", command], executable=system_tool("cmd"))  # noqa: ASYNC220 -- fire-and-forget spawn; Popen returns immediately and callers need the Popen object
        elif sys.platform == "darwin":
            escaped = command.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.Popen(["osascript", "-e",  # noqa: ASYNC220 -- fire-and-forget spawn; Popen returns immediately and callers need the Popen object
                              f'tell application "Terminal"\nactivate\ndo script "{escaped}"\nend tell'])
        else:
            for executable, popen_args in _linux_terminal_commands(command):
                if await asyncio.to_thread(subprocess.call, ["which", executable], stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL) == 0:
                    subprocess.Popen(popen_args)  # noqa: ASYNC220 -- fire-and-forget spawn; Popen returns immediately and callers need the Popen object
                    break
            else:
                raise HTTPException(status_code=400, detail="No supported terminal emulator found")
    return {"ok": True, "command": command}


@router.patch("/api/profiles/{name}")
async def rename_profile_endpoint(name: str, body: ProfileRename):
    from hermes_cli import profiles as profiles_mod
    with _profile_errors("PATCH /api/profiles/%s failed", name,
                         bad_request=(ValueError, FileExistsError)):
        # Stops a running gateway (10 s poll), renames the directory, lets the profile's memory
        # provider re-key its state and regenerates the wrapper script.
        path = await run_in_threadpool(profiles_mod.rename_profile, name, body.new_name)
    _invalidate_profiles_list_cache()
    # For the default profile the rename lands as a presentation-only display_name; the
    # canonical id ("default") is always returned so callers keying on `name` stay correct.
    try:
        is_default = profiles_mod.normalize_profile_name(name) == "default"
    except ValueError:
        is_default = False
    if is_default:
        return {"ok": True, "name": "default", "display_name": body.new_name.strip(), "path": str(path)}
    return {"ok": True, "name": profiles_mod.normalize_profile_name(body.new_name), "path": str(path)}


@router.delete("/api/profiles/{name}")
async def delete_profile_endpoint(name: str):
    """The dashboard collects the user's confirmation in its own dialog, so ``yes=True``
    always skips the CLI's interactive prompt.

    A delete whose identity settlement stays pending answers ``ok`` with ``settlement_pending``
    and the retry command: the profile directory is already gone, and folding that state into
    the generic 500 made a dashboard client read a completed delete as a failure (its retry
    then 404'd)."""
    from hermes_cli import profiles as profiles_mod
    try:
        with _profile_errors("DELETE /api/profiles/%s failed", name):
            # Polls a running gateway's PID for up to 10 s, then rmtree()s the directory; on the
            # loop that parks every request past the desktop's 10 s WebSocket ready-probe.
            path = await run_in_threadpool(profiles_mod.delete_profile, name, yes=True)
    except ProfileIdentitySettlementPending as exc:
        _invalidate_profiles_list_cache()
        return {"ok": True, "path": str(exc.path), "identity_settled": False,
                "settlement_pending": True, "retry_command": exc.retry_command}
    _invalidate_profiles_list_cache()
    return {"ok": True, "path": str(path)}


@router.get("/api/profiles/{name}/soul")
async def get_profile_soul(name: str):
    soul_path = _resolve_profile_dir(name) / "SOUL.md"
    def _run():
        # Probe and read in one hop (two round-trips would widen the check/read window).
        if not soul_path.exists():
            return _MISSING
        return soul_path.read_text(encoding="utf-8-sig")

    content = await _read_off_loop(_run, "SOUL.md", OSError)
    if content is _MISSING:
        return {"content": "", "exists": False}
    return {"content": content, "exists": True}


@router.put("/api/profiles/{name}/soul")
async def update_profile_soul(name: str, body: ProfileSoulUpdate):
    soul_path = _resolve_profile_dir(name) / "SOUL.md"

    def _run():
        from utils import atomic_write_text
        # Atomic: a bare write_text() truncates SOUL.md before the new body lands, and the
        # paired GET reports an unreadable file as "never set" — so an interrupted save would
        # make the editor's next Save persist an empty document. preserve_mode keeps an
        # existing file's mode/owner; create_mode=0o644 covers the first save (profiles
        # chmods only .env to 0600 and SOUL.md is not a secret).
        atomic_write_text(soul_path, body.content, preserve_mode=True, create_mode=0o644)

    try:
        # Temp file + fsync + replace blocks for as long as the filesystem takes to commit.
        await run_in_threadpool(_run)
    except OSError as e:
        _log.exception("PUT /api/profiles/%s/soul failed", name)
        raise HTTPException(status_code=500, detail=f"Could not write SOUL.md: {e}")
    return {"ok": True}


@router.put("/api/profiles/{name}/description")
async def update_profile_description_endpoint(name: str, body: ProfileDescriptionUpdate):
    """Set or clear a profile's role description (kanban routing signal), stored as
    user-authored (``description_auto: false``) so the auto-describer won't overwrite it."""
    from hermes_cli import profiles as profiles_mod
    profile_dir = _resolve_profile_dir(name)
    text = (body.description or "").strip()
    with _profile_errors("PUT /api/profiles/%s/description failed", name,
                         not_found=(), bad_request=()):
        await run_in_threadpool(
            profiles_mod.write_profile_meta, profile_dir, description=text, description_auto=False)
    _invalidate_profiles_list_cache()
    return {"ok": True, "description": text, "description_auto": False}


@router.put("/api/profiles/{name}/model")
async def update_profile_model_endpoint(name: str, body: ProfileModelUpdate):
    """Set the main model for a specific profile's config.yaml without touching the dashboard's
    own profile — ``POST /api/model/set`` (main scope) via the HERMES_HOME override."""
    profile_dir = _resolve_profile_dir(name)
    provider = (body.provider or "").strip()
    model = (body.model or "").strip()
    if not provider or not model:
        raise HTTPException(status_code=400, detail="provider and model are required")
    from hermes_cli.model_assignment import ModelAssignmentRejected
    with _profile_errors("PUT /api/profiles/%s/model failed", name,
                         not_found=(), bad_request=(ModelAssignmentRejected,)):
        await run_in_threadpool(_write_profile_model, profile_dir, provider, model)
    _invalidate_profiles_list_cache()
    return {"ok": True, "provider": provider, "model": model}


@router.post("/api/profiles/{name}/describe-auto")
async def describe_profile_auto_endpoint(name: str, body: ProfileDescribeAuto):
    """Auto-generate a profile's description via the auxiliary LLM (mirrors ``hermes profile
    describe <name> --auto``). A failed generation is ``ok: false`` with a reason rather than
    an HTTP error so the UI can surface it inline and let the operator retry."""
    # Resolution stays on the loop: it owns the 400/404 mapping the 500 fallback would flatten.
    _resolve_profile_dir(name)

    def _run():
        from hermes_cli import profile_describer
        from hermes_cli.web_server_profiles import _config_profile_scope

        # describe_profile reads this profile's API key through the auxiliary
        # client. Under multiplexing an unscoped secret read is fail-closed, so
        # without a bound scope the generation always dies as
        # "LLM error: UnscopedSecretError" regardless of configuration.
        # named=True: a profile named "current" is that profile here, not the
        # dashboard's own. Not _profile_scope: this call can sit on the network
        # for 60 s and must not hold the config mutation lock.
        with _config_profile_scope(name, named=True):
            return profile_describer.describe_profile(name, overwrite=bool(body.overwrite))

    with _profile_errors("POST /api/profiles/%s/describe-auto failed", name,
                         not_found=(), bad_request=()):
        # A synchronous LLM round-trip with a 60 s ceiling; on the loop it stalls everything.
        outcome = await run_in_threadpool(_run)
    _invalidate_profiles_list_cache()
    # description_auto mirrors ok: a failed sweep leaves any existing description untouched.
    return {"ok": bool(outcome.ok), "reason": outcome.reason, "description": outcome.description,
            "description_auto": bool(outcome.ok)}


# ── Export / Import ── wraps hermes_cli.profiles.export_profile / import_profile. Paths are
# exchanged, not bytes — the desktop backends share the filesystem with the native dialogs.


def _read_desktop_overlay(profile_dir: Path) -> Any:
    """The desktop appearance overlay bundled with an imported profile
    (``desktop.json`` at the profile root); raises when unreadable."""
    return json.loads((profile_dir / "desktop.json").read_text(encoding="utf-8-sig"))


class _TempDirFileResponse(FileResponse):
    """Stream a temp archive and delete its staging dir on every exit, including
    client disconnect or cancellation (where Starlette skips BackgroundTask)."""

    def __init__(self, *args, cleanup_dir: Path, **kwargs):
        super().__init__(*args, **kwargs)
        self._cleanup_dir = cleanup_dir

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(shutil.rmtree, self._cleanup_dir, True)


def _build_export_download_archive(
    name: str, profile_dir: Path, extra_files: Optional[dict[str, str]]
) -> tuple[Path, Path, str]:
    from hermes_cli import profiles as profiles_mod
    canon = profiles_mod.normalize_profile_name(name)
    filename = f"{canon}.tar.gz"
    tmp_dir = Path(tempfile.mkdtemp(prefix="hermes-profile-export-"))
    try:
        target = tmp_dir / filename
        with _hermes_home_scope(profile_dir):
            archive = profiles_mod.export_profile(canon, str(target), extra_files=extra_files or None)
        return tmp_dir, Path(archive), filename
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


@router.post("/api/profiles/{name}/export")
async def export_profile_endpoint(name: str, body: ProfileExport):
    from hermes_cli import profiles as profiles_mod
    output = (body.output or "").strip()
    if not output:
        try:
            output = str(profiles_mod.get_profile_export_path(name))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not create export directory: {exc}")

    with _profile_errors("POST /api/profiles/%s/export failed", name):
        result = await run_in_threadpool(
            profiles_mod.export_profile, name, output, extra_files=body.extra_files or None)
    return {"ok": True, "archive": str(result)}


@router.post("/api/profiles/{name}/export/download")
async def download_profile_export_endpoint(
    name: str,
    body: ProfileExport = Body(default_factory=ProfileExport),
):
    profile_dir = _resolve_profile_dir(name)
    with _profile_errors("POST /api/profiles/%s/export/download failed", name):
        tmp_dir, archive, filename = await run_in_threadpool(
            _build_export_download_archive, name, profile_dir, body.extra_files or None)
    return _TempDirFileResponse(
        path=str(archive),
        media_type="application/gzip",
        filename=filename,
        content_disposition_type="attachment",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        cleanup_dir=tmp_dir,
    )


@router.post("/api/profiles/import")
async def import_profile_endpoint(body: ProfileImport):
    from hermes_cli import profiles as profiles_mod
    archive = (body.archive or "").strip()
    if not archive:
        raise HTTPException(status_code=400, detail="archive path is required")

    left_out: list[str] = []
    with _profile_errors("POST /api/profiles/import failed",
                         bad_request=(ValueError, FileExistsError)):
        profile_dir = await run_in_threadpool(
            profiles_mod.import_profile, archive, name=(body.name or "").strip() or None, sign_ins=False,
            left_out=left_out)

    imported = profile_dir.name

    # Match the CLI import flow: create the wrapper alias when it's safe.
    _best_effort("Creating wrapper for imported profile %s failed", imported,
                 fn=lambda: (profiles_mod.check_alias_collision(imported)
                             or profiles_mod.create_wrapper_script(imported)))

    # Bundled desktop appearance overlay, so the desktop needn't make another round-trip.
    desktop_overlay = None
    overlay_path = profile_dir / "desktop.json"
    if overlay_path.is_file():
        desktop_overlay = _best_effort(
            "Reading desktop.json from imported profile %s failed", imported,
            fn=lambda: _read_desktop_overlay(profile_dir))
    return {"ok": True, "name": imported, "path": str(profile_dir), "desktop": desktop_overlay, "left_out": left_out}


@router.get("/api/profiles/{name}/desktop-overlay")
async def get_profile_desktop_overlay(name: str):
    """The desktop appearance/interface overlay bundled with an imported profile
    (``desktop.json`` at the profile root), or ``exists: false``."""
    profile_dir = _resolve_profile_dir(name)

    def _run():
        # Probe and read in one hop; _MISSING because desktop.json may hold ``null``.
        if not (profile_dir / "desktop.json").is_file():
            return _MISSING
        return _read_desktop_overlay(profile_dir)

    overlay = await _read_off_loop(_run, "desktop.json", Exception)
    if overlay is _MISSING:
        return {"exists": False, "desktop": None}
    return {"exists": True, "desktop": overlay}
