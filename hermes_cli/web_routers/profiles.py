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
from hermes_cli.web_read_coalescing import coalesced_read
import functools
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query

from hermes_cli.session_listing import subagent_listing_scope
from hermes_cli import profile_scan_pool
from hermes_cli.web_deps import late
from hermes_cli.config import get_process_hermes_home
from hermes_cli.isolated_scope import scope_to_launch_profile
from hermes_cli.profiles import ProfileIdentitySettlementPending
from hermes_cli.web_server_gateway import _strip_session_list_rows
from hermes_cli.web_server_profiles import (
    _fallback_profile_dicts, _hub_action_name,
)
from hermes_cli.web_server_sessions import _open_session_db_at_path, _session_rows
from persistence import StorageState
from persistence.conversation.sessions import SessionCountQuery
from persistence_assembly import profile_scope, storage_health, store_location
from starlette.concurrency import run_in_threadpool
from hermes_cli.web_models import (
    ProfileCreate, ProfileActiveUpdate, ProfileExport, ProfileImport, ProfileRename,
    ProfileSoulUpdate, ProfileDescriptionUpdate, ProfileModelUpdate, ProfileDescribeAuto,
    SessionPrScanBody)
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
    return "hermes setup" if name == "default" else f"{name} setup"


# Returned by the offloaded file readers below to mean "the file is not there", which a plain
# ``None`` cannot express: ``desktop.json`` may legitimately hold the document ``null``.
_MISSING = object()


@contextlib.contextmanager
def _profile_errors(log_msg: str, *args, not_found=(FileNotFoundError,),
                    bad_request=(ValueError,)):
    """Map hermes_cli.profiles exceptions to HTTP: ``not_found`` -> 404, ``bad_request`` -> 400
    (in that order), anything else is logged with ``log_msg`` -> 500. HTTPException passes, and so
    does ``ProfileIdentitySettlementPending`` — a typed partial success the calling endpoint (the
    delete route) owns; it must not flatten into the generic 500."""
    try:
        yield
    except HTTPException:
        raise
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
            errors.append({"profile": name, "error": str(exc)})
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


# Route-local kill switch shared by the two polled fan-outs that used to run their
# own caching (the sidebar of t_15ff704c and the projects/tree fan-out of
# t_990f9134). The caching itself now rides the shared bounded-staleness cache
# (tui_gateway.session_list_cache: store signatures, stale-while-revalidate, per-key
# single flight, bust epoch, and the fleet-wide HERMES_SESSION_LIST_CACHE_TTL_S kill
# switch). Setting this constant to 0 bypasses every layer for BOTH routes in this
# process — the seam the immediacy suites (browse schema drift, isolated-scope
# listing, persistence seam) monkeypatch when a test genuinely IS about
# read-after-write immediacy. TTL semantics: session_list_cache module.
_SIDEBAR_CACHE_TTL_SECONDS = 5.0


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


def _csv_list(value: Optional[str]) -> list[str]:
    return [s.strip() for s in (value or "").split(",") if s.strip()]


@sessions_router.get("/api/profiles/sessions")
def get_profiles_sessions(
    # ``le=500`` caps the page size — this endpoint fans out across EVERY profile's state.db.
    # 500 (not 100) because desktop callers use limit=200 and the electron remote-merge
    # over-fetches ``limit + offset``.
    limit: int = Query(20, ge=0, le=500), offset: int = Query(0, ge=0), min_messages: int = 0,
    archived: str = "exclude", order: str = "recent", profile: str = "all",
    source: str | None = None, sources: str | None = None, exclude_sources: str | None = None, full: bool = False):
    """Unified, read-only session list aggregated across ALL profiles: opens each profile's
    ``state.db`` directly (no dashboard backend per profile) and tags rows with their owning
    ``profile``. Rows omit ``system_prompt`` / ``model_config`` unless ``full=1`` — same
    projection as ``/api/sessions``."""
    if archived not in ("exclude", "only", "include"):
        raise HTTPException(status_code=400, detail="archived must be one of: exclude, only, include")
    if order not in ("created", "recent"):
        raise HTTPException(status_code=400, detail="order must be one of: created, recent")

    targets = ([_cron_profile_home(profile)] if profile and profile != "all"
               else _profile_targets("GET /api/profiles/sessions"))

    # Bounded-staleness response cache (8919 machinery, 8915 v3 invalidation): the
    # gate is each profile's deltas-DB observation, NOT state.db's stat — a message
    # storm leaves every signature byte-identical and this entry serves with zero
    # store opens; a membership/identity/first-message commit moves exactly one
    # profile's gate and only that profile rebuilds. Failed scans (errors non-empty)
    # are never cached — sidebar doctrine. The wall-clock is_active rides the copy
    # restamp below, so the long backstop TTL cannot freeze the active dot.
    from tui_gateway import session_list_cache
    # The store identities ride in the KEY as well as the signature: two different
    # stores must never answer for each other's entry (a process relaunch, a test
    # harness, a moved profile dir).
    key = (limit, offset, min_messages, archived, order, profile,
           source, sources, exclude_sources, full,
           tuple((name, str(home)) for name, home in targets))
    signature = tuple((name, _profile_gate_sig(home)) for name, home in targets)
    response = session_list_cache.PROFILES_SESSIONS.get_or_compute(
        key, signature,
        lambda: _profiles_sessions_scan(
            targets, limit=limit, offset=offset, min_messages=min_messages,
            archived=archived, order=order, source=source, sources=sources,
            exclude_sources=exclude_sources, full=full),
        cacheable=lambda response: not response["errors"])
    _restamp_active(response["sessions"], time.time())
    return response


def _profile_gate_sig(home) -> Optional[tuple]:
    """8915 v3 per-profile gate component: the deltas-DB observation for this
    profile's store (consume + re-stat when it moved, one ``stat()`` when settled).
    None when the profile has no ``state.db`` — the never-cache-without-a-store rule."""
    from tui_gateway import session_list_cache
    db = _profile_state_db(home)
    return session_list_cache.observe_gate(db) if db is not None else None


def _restamp_active(sessions: list[dict], now: float) -> None:
    """Re-derive the 300 s ``is_active`` heuristic from cached row fields plus wall-clock
    ``now``, after the response-cache copy. The 8919 5 s TTL re-derived it by
    recomputing; the deltas gate lets settled rows serve across the backstop window,
    so this per-response restamp is what keeps an ended/aged-out session's dot honest."""
    for s in sessions:
        s["is_active"] = (
            s.get("ended_at") is None
            and (now - s.get("last_active", s.get("started_at", 0))) < 300
        )


def _profiles_sessions_scan(targets, *, limit, offset, min_messages, archived, order,
                            source, sources, exclude_sources, full):
    """The uncached fan-out behind the cache: one per-profile slice per profile, merged,
    sorted and windowed into the response."""
    # Source scoping (see /api/sessions): recents pass exclude_sources=cron, the cron-jobs
    # section source=cron — two independent lists so cron sessions can't starve recents.
    filters = dict(
        source=source or None, sources=_csv_list(sources) or None,
        exclude_sources=_csv_list(exclude_sources) or None, min_message_count=max(0, min_messages),
        include_archived=archived == "include", archived_only=archived == "only")
    # Over-fetch per profile so the merged+sorted window is correct for the requested page.
    # ``limit`` is already bounded to 500 by FastAPI; the offset is caller-controlled
    # pagination state, so include it instead of capping the source window at 500.
    # Otherwise page 3 of a 577-row profile is permanently empty even though ``total``
    # reports the remaining rows.
    per_profile = limit + offset

    merged: list[dict[str, Any]] = []
    totals: dict[str, int] = {}
    errors: list[dict[str, str]] = []
    now = time.time()
    slices = _fan_out_slices(targets, errors, filters=filters,
                             per_profile=per_profile, order=order, full=full)
    for (name, home), result in zip(targets, slices):
        if result is None:
            continue
        rows, total = result
        totals[name] = total
        merged.extend(_tag_rows(rows, name, now))

    sort_key = "last_active" if order == "recent" else "started_at"
    merged.sort(key=lambda s: s.get(sort_key) or s.get("started_at") or 0, reverse=True)
    if archived == "only":
        # Pinned live chats back-fill this view, but cannot consume positions
        # in its archived-only cursor (whose total counts only archived rows).
        window = _pinned_window([s for s in merged if s.get("archived")], offset, limit)
        # Keep backfill after the window: clients retain only limit rows plus pins.
        window.extend(s for s in merged if s.get("pinned") and not s.get("archived"))
    else:
        window = _pinned_window(merged, offset, limit)
    if not full:
        _strip_session_list_rows(window)
    return {"sessions": window, "total": sum(totals.values()), "profile_totals": totals,
            "limit": limit, "offset": offset, "errors": errors,
            "storage": _corrupt_profile_stores(targets)}


def _slice_plan(name, home, filters, per_profile, order, full):
    """The cache key for one profile's slice plus its resolved, plain (picklable)
    read parameters.

    Everything the slice depends on beyond the store's bytes rides in the key: the
    profile, the page shape, and the resolved subagent scope (whose config source
    projects.db-like reads cannot move the store signature). ``count_query`` is
    returned as plain kwargs because the 8909 process pool ships it to a worker
    across a pickle boundary — the worker gets the parent's RESOLVED scope, never a
    second resolution that could drift from the key."""
    include_subagents, exclude = subagent_listing_scope(
        home, source=filters["source"], sources=filters["sources"],
        exclude_sources=filters["exclude_sources"])
    scoped = {**filters, "exclude_sources": exclude, "include_subagents": include_subagents}
    sources_in = [filters["source"]] if filters["source"] else (filters["sources"] or [])
    count_query = dict(
        sources=tuple(sources_in) or None, exclude_sources=tuple(exclude or ()),
        min_message_count=filters["min_message_count"], include_archived=filters["include_archived"],
        archived_only=filters["archived_only"], exclude_children=True,
        include_subagents=include_subagents)
    key = (name, str(home), per_profile, order, full, include_subagents, tuple(exclude or ()),
           filters["source"], tuple(filters["sources"] or ()),
           filters["min_message_count"], filters["include_archived"], filters["archived_only"])
    return key, scoped, count_query


def _slice_read_uncached(name, home, *, scoped, count_query, per_profile, order, full):
    """Read ONE profile's slice, side-effect-free: a plain status dict, picklable so
    a pool worker can run this exact function (8909) and the sync path maps the same
    statuses — one source of truth for both.

    Never raises: any read failure becomes ``{"status": "error", "error": str}`` for
    the caller to map (warn-once + ``errors[]``), exactly like the in-thread failure
    path behaved before processes existed.
    """
    db_path = _profile_state_db(home)
    if db_path is None:
        return {"status": "no_location"}
    if not db_path.exists():
        return {"status": "missing_file"}
    store = None
    try:
        store = _open_session_db_at_path(db_path, read_only=True)
        rows = _session_rows(
            store, limit=per_profile, offset=0, order_by_last_active=order == "recent",
            # Same SQL-level blob skip as /api/sessions.
            compact_rows=not full, include_pinned=True, **scoped)
        total = store.sessions.count_sessions(SessionCountQuery(**count_query))
        return {"status": "ok", "rows": rows, "total": total}
    except Exception as exc:  # health: allow BLE001 -- read boundary for both paths: a failure is data (mapped to errors[]), never a traceback across the pool
        return {"status": "error", "error": str(exc)}
    finally:
        if store is not None:
            store.close()


def _apply_slice_status(name, status, errors):
    """Map one slice status onto the slice contract ``(rows, total)`` or None,
    reproducing the long-standing side effects: a store with no location gets the
    ``errors[]`` "no file" line; a failed read warns once and appends. The fan-out
    loop calls this per target IN TARGET ORDER, so error ordering is preserved."""
    kind = status.get("status")
    if kind == "ok":
        return (status["rows"], status["total"])
    if kind == "missing_file":
        return None
    if kind == "no_location":
        _no_store_file(name, errors)
        return None
    exc = RuntimeError(status.get("error", "unknown read failure"))
    _warn_profile_read_error(name, exc)
    if errors is not None:
        errors.append({"profile": name, "error": str(exc)})
    return None


def _profile_session_slice(name, home, errors, *, filters, per_profile, order, full):
    """``(rows, total)`` from one profile's store, or None (no store / failed read — the
    reason is already in ``errors``).

    Per-profile bounded staleness (8919): the store's own signature decides whether this
    slice needs a re-read, so one churning store costs its own rows and not the whole
    fan-out. A failed read (None) is never cached: an empty slice parked in front of a
    store that has recovered reads as data loss for the window.

    Also the 8909 synchronous fallback: when the process pool cannot serve (kill
    switch, broken pool, timeout), ``_fan_out_slices`` re-runs exactly this path."""
    from tui_gateway import session_list_cache
    key, scoped, count_query = _slice_plan(name, home, filters, per_profile, order, full)

    def _read():
        return _apply_slice_status(name, _slice_read_uncached(
            name, home, scoped=scoped, count_query=count_query,
            per_profile=per_profile, order=order, full=full), errors)

    return session_list_cache.PROFILES_SESSION_ROWS.get_or_compute(
        key, (_profile_gate_sig(home),), _read,
        cacheable=lambda slice_: slice_ is not None)


def _fan_out_slices(targets, errors, *, filters, per_profile, order, full):
    """One slice per target, in target order: warm slices from the cache, misses read
    on the PROCESS pool (8909 — threading is GIL-capped at ~2.5 cores; see
    :mod:`hermes_cli.profile_scan_pool`), and any profile the pool could not serve
    re-read through the synchronous single-flight path.

    Dispatch is deliberately batched: every miss is submitted before any outcome is
    awaited, so ONE cold fan-out is parallel inside itself. Batch dispatch cannot
    hold N per-key flight locks, so it uses ``peek``/``store`` — the same freshness
    rules as ``get_or_compute``; racing a concurrent read costs a duplicate read,
    never a wrong row. A failed read is never stored (t_24d18279 doctrine: an empty
    slice parked in front of a recovered store reads as data loss for the window)."""
    from tui_gateway import session_list_cache
    results: list = [None] * len(targets)
    misses: list = []  # (index, name, home, key, sig, request)
    for index, (name, home) in enumerate(targets):
        key, scoped, count_query = _slice_plan(name, home, filters, per_profile, order, full)
        sig = (_profile_gate_sig(home),)
        hit = session_list_cache.PROFILES_SESSION_ROWS.peek(key, sig)
        if hit is not session_list_cache.MISS:
            results[index] = hit
            continue
        misses.append((index, name, home, key, sig, {
            "profile_name": name, "home": str(home), "scoped": scoped,
            "count_query": count_query, "per_profile": per_profile,
            "order": order, "full": full}))
    if misses:
        outcomes = profile_scan_pool.scan_slices([miss[5] for miss in misses])
        for (index, name, home, key, sig, _request), outcome in zip(misses, outcomes):
            if outcome is None:
                results[index] = _profile_session_slice(
                    name, home, errors, filters=filters, per_profile=per_profile,
                    order=order, full=full)
                continue
            value = _apply_slice_status(name, outcome, errors)
            if value is not None:
                session_list_cache.PROFILES_SESSION_ROWS.store(key, sig, value)
            results[index] = value
    return results


@sessions_router.get("/api/profiles/sessions/sidebar")
def get_profiles_sessions_sidebar(
    recents_profile: str = "all", recents_limit: int = 20, recents_exclude: str | None = None,
    cron_limit: int = 50, messaging_limit: int = 100, messaging_exclude: str | None = None):
    """Batched sidebar session slices (recents / cron / messaging) — one profile-DB open per
    refresh instead of three ``/api/profiles/sessions`` calls. Same row projection and 300s
    active heuristic as the per-slice endpoint; all slices use ``min_messages=1`` /
    ``archived=exclude`` / recency order.

    ``recents_profile`` scopes the WHOLE payload, not just recents — the sidebar has one
    scope, so a concrete profile must never show another profile's Telegram threads or
    cronjobs; ``all`` asks for everything.

    Bounded-staleness cache (t_15ff704c): the poll rides the shared response cache
    (``tui_gateway.session_list_cache`` — ``SIDEBAR`` assembled + ``SIDEBAR_SLICES``
    per profile, sibling of ``PROFILES_SESSIONS``/``PROFILES_SESSION_ROWS``). A fresh
    entry copies; a TTL crossing with nothing PROVEN changed serves the previous
    answer while ONE background leg per key lands the recompute (this replaced the
    hand-rolled decorator whose blocking refresh measured mean 19.9 s / p95 >= 30 s);
    a settled write is visible on the very next poll; ``bust_profile_tree`` covers
    both sidebar layers; failed scans (errors[]) are never cached. The key is the
    NORMALIZED request — sorted/deduped excludes, clamped caps, ``""``/``"all"``
    collapsed, store identities attached — so poll variants asking the same question
    share one entry instead of each paying its own cold scan.

    See #42651, #65710, #70629.
    """
    scope = (recents_profile or "all").strip() or "all"
    recents_ex = _normalized_exclude_list(recents_exclude)
    messaging_ex = _normalized_exclude_list(messaging_exclude)
    caps = (min(max(recents_limit, 1), 500), min(max(cron_limit, 1), 500),
            min(max(messaging_limit, 1), 500))
    targets = _profile_targets("GET /api/profiles/sessions/sidebar")
    scanned = [(name, home) for name, home in targets if scope == "all" or name == scope]

    if _SIDEBAR_CACHE_TTL_SECONDS <= 0:
        return _sidebar_scan(scope, caps, recents_ex, messaging_ex, scanned)

    from tui_gateway import session_list_cache
    # The store IDENTITIES ride in the key beside the signatures (8919 trap #1: a
    # params-only key answers across different homes). A profile appearing or going
    # moves the signature tuple's length, which the cache reads as a proven change
    # of the answer's shape — roster churn needs no extra machinery. The gate is the
    # DELTAS observation (8915 v3, the fourth polled surface): message storms move
    # no gate, so a settled window costs one stat per profile and zero store opens.
    key = (scope, caps, recents_ex, messaging_ex,
           tuple((name, str(home)) for name, home in scanned))
    signature = tuple((name, _profile_gate_sig(home)) for name, home in scanned)
    response = session_list_cache.SIDEBAR.get_or_compute(
        key, signature,
        lambda: _sidebar_scan(scope, caps, recents_ex, messaging_ex, scanned),
        cacheable=lambda response: not response.get("errors"))
    # The gate settles LAST_ACTIVITY behind the backstop too (reviewer DECISION:
    # accepted), so the 300 s ``is_active`` dot is re-derived from the cached row
    # fields plus wall clock at response-assembly time — the ``_restamp_active``
    # pattern the dashboard route ships. The TTL bounds the DATA, never the dot.
    now = time.time()
    for section in ("recents", "cron", "messaging"):
        _restamp_active(response[section].get("sessions") or [], now)
    return response


def _normalized_exclude_list(value: Optional[str]) -> tuple[str, ...]:
    """CSV source-exclusion scope, normalized: stripped, deduplicated, sorted.

    The SQL filter is set-valued (``NOT IN``), so this is semantics-preserving; it
    is what lets two poll variants that differ only in exclusion order, spacing or
    duplication share ONE cache entry instead of each paying a cold scan."""
    return tuple(sorted({s.strip() for s in (value or "").split(",") if s.strip()}))


def _sidebar_scan(scope, caps, recents_ex, messaging_ex, scanned):
    """The uncached sidebar fan-out behind the shared cache: one per-profile slice
    (recents / usage / cron / messaging) per profile, merged, sorted and windowed.

    Inputs are already normalized (sorted/deduped excludes, clamped caps, scope
    filtered). Each profile's slice rides ``SIDEBAR_SLICES`` keyed by the profile
    HOME first — so ``bust_profile_tree`` reaches it and one churning store costs
    one profile re-read, the ``PROFILES_SESSION_ROWS`` granularity."""
    from tui_gateway import session_list_cache
    cap = {"recents": caps[0], "cron": caps[1], "messaging": caps[2]}
    # (source, exclude) per slice; ``source=cron`` is the implicit cron taxonomy.
    slice_scope = {"recents": (None, list(recents_ex)), "cron": ("cron", None),
                   "messaging": (None, list(messaging_ex))}
    rows: dict[str, list[dict[str, Any]]] = {k: [] for k in slice_scope}
    recents_truncated: dict[str, bool] = {}
    profile_totals: dict[str, dict[str, float]] = {}
    errors: list[dict[str, str]] = []
    now = time.time()

    def _slice(store, key, recents_subagents=(False, None)):
        source, exclude = slice_scope[key]
        # Only recents takes subagent runs (sessions.show_subagents); cron/messaging keep shape.
        include_subagents, exclude = recents_subagents if key == "recents" else (False, exclude)
        # include_pinned: a pinned conversation must reach the sidebar even when it has aged
        # past the window, or its Pinned row renders empty.
        return _session_rows(
            store, source=source, exclude_sources=exclude or None, limit=cap[key], offset=0,
            min_message_count=1, include_archived=False, archived_only=False,
            order_by_last_active=True, compact_rows=True, include_pinned=True,
            include_subagents=include_subagents)

    def _build_slices(store, recents_subagents):
        # ``usage`` is aggregated in SQL rather than over the recents window: the window is a
        # page, and a total that shrank when you scrolled would be worse than no total at all.
        recents = _slice(store, "recents", recents_subagents)
        usage = store.usage.usage_totals()
        return {"recents": recents, "usage": {"tokens": usage.tokens, "cost_usd": usage.cost_usd},
                "cron": _slice(store, "cron"), "messaging": _slice(store, "messaging")}

    contributed: set = set()
    for name, home in scanned:
        db_path = _profile_state_db(home)
        if db_path is None:
            _no_store_file(name, errors)
            continue
        if not db_path.exists():
            continue
        recents_subagents = subagent_listing_scope(home, exclude_sources=list(recents_ex) or None)

        def _read(profile_home=home, subagents=recents_subagents):
            return _read_profile_db(
                name, profile_home, errors, lambda store: _build_slices(store, subagents))

        # The per-profile slice layer (t_15ff704c, replacing the fingerprint-keyed
        # dict), signed on the DELTAS gate like the assembled layer (8915 v3 follow-up
        # t_d8d5889d): a settled gate move re-reads synchronously, message traffic
        # never reaches this signature at all, and a failed read (None) is never
        # cached (sidebar doctrine). The route-local kill switch bypasses
        # this layer too — an immediacy suite must read the store NOW.
        if _SIDEBAR_CACHE_TTL_SECONDS > 0:
            slices = session_list_cache.SIDEBAR_SLICES.get_or_compute(
                (str(home), "sidebar", caps, recents_ex, messaging_ex, recents_subagents[0]),
                _profile_gate_sig(home), _read,
                cacheable=lambda slice_: slice_ is not None)
        else:
            slices = _read()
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
        scope != "all"
        and scope in failed_names
        and scope not in contributed
    )
    all_failed = (
        scope == "all"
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

    body = {
        "recents": {"sessions": _window("recents"), "profiles_truncated": recents_truncated,
                    "profiles_usage": profile_totals},
        "cron": {"sessions": _window("cron")},
        "messaging": {"sessions": _window("messaging"), "total": len(rows["messaging"])},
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

        repos: dict[str, dict[str, Any]] = {r["id"]: r for r in existing.get("repos") or []}
        _merge_by_id(repos, project.get("repos") or [], "groups")
        existing["repos"] = list(repos.values())
        for total_key in ("sessionCount", "totalTokens", "totalCostUsd"):
            existing[total_key] = (existing.get(total_key) or 0) + (project.get(total_key) or 0)
        existing["lastActive"] = max(existing.get("lastActive") or 0, project.get("lastActive") or 0)
        previews = (existing.get("previewSessions") or []) + (project.get("previewSessions") or [])
        previews.sort(key=_recency, reverse=True)
        existing["previewSessions"] = previews[:preview_limit]


def _profile_tree_slice(name: str, home, preview_limit: int, session_limit: int,
                        errors: list[dict[str, str]]) -> Optional[dict[str, Any]]:
    """One profile's tree slice (``projects`` + ``scoped_session_ids``) on the shared
    ``PROJECTS_TREE`` cache, or None (no store / failed read — the reason is already
    in ``errors``). This is the t_990f9134 fold: the route used to ride the retired
    ``_polled_fanout_cache``, whose process-wide refresh lock made every caller pay
    the full fan-out while any profile errored (an ``errors[]`` payload is never
    cached), with no store signatures and no stale-while-revalidate.

    Per-profile bounded staleness under the module rules, exactly like the JSON-RPC
    twin (t_2e52e27b): the signature is the profile's DELTAS GATE plus its
    ``projects.db`` file signature — a membership/identity commit moves the gate and
    re-reads THIS slice synchronously; a message storm moves neither and costs one
    ``stat()`` each; project writes move the sidecar file. A failed read (None) is
    never cached (sidebar doctrine), so a broken profile pays its own re-read each
    poll while the warm siblings keep serving. SWR legs inherit the module rules,
    and ``bust_profile_tree``'s per-home prefix reaches these entries because the
    key starts with the home string. The twin's keys carry a repo-discovery policy
    tail (4-tuple); this fan-out runs discovery OFF, so its 3-tuple entries never
    collide with the twin's. The route-local kill (``_SIDEBAR_CACHE_TTL_SECONDS``,
    the immediacy suites' seam) bypasses the layer entirely;
    ``HERMES_SESSION_LIST_CACHE_TTL_S`` obeys the module.
    """
    from tui_gateway import server as gateway_server
    from tui_gateway import session_list_cache

    def _build() -> Optional[dict[str, Any]]:
        def _read(store):
            # projects.db, config and the junk filters all resolve through the home
            # override (HX016): an SWR leg runs without the request's scope.
            with _hermes_home_scope(home):
                tree, _active_id = gateway_server._build_project_tree(
                    None, preview_limit=preview_limit, hydrate=False,
                    session_limit=session_limit, include_discovered=False, persistence=store)
                return {"projects": tree["projects"],
                        "scoped_session_ids": tree["scoped_session_ids"]}

        return _read_profile_db(name, home, errors, _read)

    if _SIDEBAR_CACHE_TTL_SECONDS <= 0:
        return _build()

    def _signature():
        # projects.db resolves under THIS profile's home. One request loops every
        # profile, so (unlike the twin, which serves one launch-scoped home) the
        # scope is entered per observation, not captured once per request.
        from hermes_cli import projects_db as pdb
        with _hermes_home_scope(home):
            projects_sig = session_list_cache.file_signature(pdb.projects_db_path())
        return (_profile_gate_sig(home), projects_sig)

    return session_list_cache.PROJECTS_TREE.get_or_compute(
        (str(home), preview_limit, session_limit), _signature(), _build,
        cacheable=lambda slice_: slice_ is not None, signature_fn=_signature)


@sessions_router.get("/api/profiles/projects/tree")
def get_profiles_projects_tree(preview_limit: int = 3, session_limit: int = 2000, profile: Optional[str] = None):
    """Project tree for every profile at once, for the all-profiles sidebar.

    ``projects.tree`` over JSON-RPC answers for the backend's own profile only; this runs the
    same builder once per profile against its ``state.db``, scoping the other inputs
    (projects.db, repo-scan policy, junk filters) through the home override. Discovery is
    off: a repo with zero sessions is the same repo in every profile (the disk scan would
    multiply empty lanes by the profile count), and discovery is the one part of the builder
    that writes (policy reconciliation), which a read-only fan-out must not do.

    ``profile`` limits the scan to that one profile: a native grant may read only its own, so
    the Desktop merges one such read per profile by each project's ``mergeKey``.

    Bounded-staleness cache (t_990f9134, the lane's last fold — "Do not add new users:
    polled session-list surfaces go to ``session_list_cache``"): each profile's slice
    rides ``PROJECTS_TREE`` beside the RPC twin; the merged answer is reassembled
    (merge + sort, no store open for warm profiles) per request, so one profile's
    churn or error never forces a synchronous rebuild of another. Freshness contract:
    :func:`_profile_tree_slice`.
    """
    merged: dict[str, dict[str, Any]] = {}
    scoped_session_ids: list[str] = []
    errors: list[dict[str, str]] = []

    for name, home in _scoped_profile_targets("GET /api/profiles/projects/tree", profile):
        slice_ = _profile_tree_slice(name, home, preview_limit, session_limit, errors)
        if slice_ is None:
            continue
        _merge_profile_tree(merged, slice_["projects"], name, preview_limit)
        scoped_session_ids.extend(slice_["scoped_session_ids"])

    # active_id is None: ownership is per profile, so no project is "the active one" here.
    projects = sorted(merged.values(), key=lambda p: p.get("lastActive") or 0, reverse=True)
    return {"projects": projects, "active_id": None, "scoped_session_ids": scoped_session_ids,
            "errors": errors}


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


@functools.partial(coalesced_read, thread_runner=lambda func: run_in_threadpool(func))
def _read_profiles():
    from hermes_cli import profiles as profiles_mod
    try:
        # Polled by the Desktop on every focus/roster tick: never walk skill trees
        # in-request, and share one TTL-cached walk with the profiles.list RPC.
        # Same single-flight + TTL roster walk as the profiles.list RPC (roster_cache).
        profiles = [_profile_to_dict(p) for p in profiles_mod.list_profiles_cached()]
    except Exception:
        _log.exception("GET /api/profiles failed; falling back to profile directory scan")
        profiles = _fallback_profile_dicts(profiles_mod)
    return {"profiles": scope_to_launch_profile(profiles, lambda row: row.get("name"))}


@router.get("/api/profiles")
async def list_profiles_endpoint():
    return await _read_profiles()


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
            subprocess.Popen(["cmd.exe", "/c", "start", "", command])  # noqa: ASYNC220 -- fire-and-forget spawn; Popen returns immediately and callers need the Popen object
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
        return {"ok": True, "path": str(exc.path), "identity_settled": False,
                "settlement_pending": True, "retry_command": exc.retry_command}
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
        return profile_describer.describe_profile(name, overwrite=bool(body.overwrite))

    with _profile_errors("POST /api/profiles/%s/describe-auto failed", name,
                         not_found=(), bad_request=()):
        # A synchronous LLM round-trip with a 60 s ceiling; on the loop it stalls everything.
        outcome = await run_in_threadpool(_run)
    # description_auto mirrors ok: a failed sweep leaves any existing description untouched.
    return {"ok": bool(outcome.ok), "reason": outcome.reason, "description": outcome.description,
            "description_auto": bool(outcome.ok)}


# ── Export / Import ── wraps hermes_cli.profiles.export_profile / import_profile. Paths are
# exchanged, not bytes — the desktop backends share the filesystem with the native dialogs.


def _read_desktop_overlay(profile_dir: Path) -> Any:
    """The desktop appearance overlay bundled with an imported profile
    (``desktop.json`` at the profile root); raises when unreadable."""
    return json.loads((profile_dir / "desktop.json").read_text(encoding="utf-8-sig"))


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


@router.post("/api/profiles/import")
async def import_profile_endpoint(body: ProfileImport):
    from hermes_cli import profiles as profiles_mod
    archive = (body.archive or "").strip()
    if not archive:
        raise HTTPException(status_code=400, detail="archive path is required")

    with _profile_errors("POST /api/profiles/import failed",
                         bad_request=(ValueError, FileExistsError)):
        profile_dir = await run_in_threadpool(
            profiles_mod.import_profile, archive, name=(body.name or "").strip() or None)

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
    return {"ok": True, "name": imported, "path": str(profile_dir), "desktop": desktop_overlay}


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
