"""Cached roster walk for POLLED callers (GET /api/profiles, the ``profiles.list`` RPC).

Every Bots connection polls ``profiles.list`` every 5s, and each walk resolves gateway
liveness (flock + /proc identity) and session fields for EVERY profile home — ~365-420 ms
over 14 homes on the 2026-12-04 serve box. Three concurrent clients alone saturated the
8-worker RPC pool and session resume timed out behind the roster traffic. Concurrent
polled callers now share ONE walk (single-flight) and later callers inside the TTL get a
copy. Since t_defe0b51 an EXPIRED cache also answers from its previous value while the
refresh walk runs on a background thread: the walk cost — seconds when cold under
multi-GB-store churn — never sits on a polling request again. Only a COLD cache (first call
after boot) or one dropped by a mutation invalidation walks synchronously. Mutations
(create/delete/rename) invalidate; profile.yaml/meta writes are bounded
by the TTL because the roster writer lives behind an import boundary.

The TTL lives in ``config.yaml`` (``roster: {list_cache_ttl_s: 5.0}``), read once per
cache fill — a behavioural knob, so deliberately not a ``HERMES_*`` environment variable.
``ttl <= 0`` anywhere (config or argument) disables caching entirely.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation-only: the parent package owns ProfileInfo
    from hermes_cli.profiles import ProfileInfo

logger = logging.getLogger(__name__)

_DEFAULT_TTL_S = 5.0
_WARNED_BAD_TTL = False

# gen: invalidate() bumps it so a walk that STARTED before an invalidation cannot
# re-cache a roster that is already stale (its caller still gets the fresh answer).
_PROFILE_LIST_CACHE: dict = {"value": None, "expires": 0.0, "busy": False, "gen": 0}
_PROFILE_LIST_COND = threading.Condition()


def get_roster_list_ttl_s() -> float:
    """``roster.list_cache_ttl_s`` from the profile's config.yaml; 5.0 default.

    Read per cache fill (never per poll), and forgiving on purpose: a missing file or a
    typo must not kill a CLI or serve."""
    from hermes_cli.profiles import _get_default_hermes_home  # patch point: late import
    from hermes_cli.config import read_user_config_raw
    from hermes_yaml import YAMLError
    try:
        cfg = read_user_config_raw(_get_default_hermes_home() / "config.yaml") or {}
    except (OSError, UnicodeError, YAMLError) as exc:  # unreadable config is a default, not a crash
        _warn_bad_ttl_once(f"config.yaml unreadable ({type(exc).__name__})")
        return _DEFAULT_TTL_S
    section = cfg.get("roster")
    if not isinstance(section, dict) or section.get("list_cache_ttl_s") is None:
        return _DEFAULT_TTL_S
    value = section["list_cache_ttl_s"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _warn_bad_ttl_once(f"roster.list_cache_ttl_s={value!r} is not a number")
        return _DEFAULT_TTL_S
    return float(value)


def _warn_bad_ttl_once(why: str) -> None:
    global _WARNED_BAD_TTL
    if not _WARNED_BAD_TTL:
        _WARNED_BAD_TTL = True
        logger.warning("%s; using the %s s roster cache TTL", why, _DEFAULT_TTL_S)


def invalidate_profile_list_cache() -> None:
    """Drop the cached roster walk (call after any mutation it would show)."""
    with _PROFILE_LIST_COND:
        _PROFILE_LIST_CACHE["value"] = None
        _PROFILE_LIST_CACHE["expires"] = 0.0
        _PROFILE_LIST_CACHE["gen"] += 1  # a walk that started before this must not re-cache
        _PROFILE_LIST_COND.notify_all()


def _walk() -> list[ProfileInfo]:
    # Late import through the parent package: keeps the facade's monkeypatch seams
    # (tests fake ``hermes_cli.profiles.list_profiles``) and avoids an import cycle.
    from hermes_cli.profiles import list_profiles
    return list_profiles(lazy_skill_count=True)


def _walk_and_cache(ttl: float, started_gen: int) -> list[ProfileInfo]:
    """Run one walk, hand back a caller-owned copy, and cache it unless a mutation invalidated
    in the meantime. ``finally`` releases ``busy`` and wakes waiters even when the walk raised —
    a failed walk must never strand the single-flight."""
    value: list[ProfileInfo] = []
    completed = False
    try:
        value = _walk()
        completed = True
    finally:
        with _PROFILE_LIST_COND:
            _PROFILE_LIST_CACHE["busy"] = False
            # A mutation invalidated while we walked: answer THIS caller from the fresh
            # value but do not re-cache a roster that is already stale.
            if completed and _PROFILE_LIST_CACHE["gen"] == started_gen:
                _PROFILE_LIST_CACHE["value"] = value
                _PROFILE_LIST_CACHE["expires"] = time.monotonic() + ttl
            _PROFILE_LIST_COND.notify_all()
    return list(value)


def _background_walk(ttl: float, started_gen: int) -> None:
    """Stale-while-revalidate leg: the walk a polling caller declined to wait for. Exceptions
    die here (logged) — the previous value keeps serving and the next expired call re-kicks."""
    try:
        _walk_and_cache(ttl, started_gen)
    except Exception:  # health: allow BLE001 -- background refresh failure keeps serving the previous value
        logger.warning("roster background re-walk failed; serving the previous roster until the next retry",
                       exc_info=True)


def list_profiles_cached(*, ttl: float | None = None) -> list[ProfileInfo]:
    """``list_profiles(lazy_skill_count=True)`` for polled callers: one walk serves all
    concurrent callers, results are reused inside *ttl*, and the returned list is a copy
    callers may sort/filter/mutate freely. An expired result is SERVED as-is while a background
    thread re-walks (bounded staleness: one TTL plus one in-flight walk), so no poll pays the
    walk; only a cold or invalidated cache walks on the caller's thread.
    ``ttl <= 0`` bypasses the cache entirely."""
    eff_ttl = get_roster_list_ttl_s() if ttl is None else float(ttl)
    if eff_ttl <= 0:
        return _walk()
    with _PROFILE_LIST_COND:
        while True:
            if (_PROFILE_LIST_CACHE["value"] is not None
                    and time.monotonic() < _PROFILE_LIST_CACHE["expires"]):
                return list(_PROFILE_LIST_CACHE["value"])
            expired_value = _PROFILE_LIST_CACHE["value"]
            if expired_value is not None:
                # Expired but present: answer from it (never make a poll wait on the walk),
                # and claim the re-walk if nobody else is already walking.
                if not _PROFILE_LIST_CACHE["busy"]:
                    _PROFILE_LIST_CACHE["busy"] = True
                    started_gen = _PROFILE_LIST_CACHE["gen"]
                    try:
                        # spawn_context_thread: the re-walk runs under the spawning caller's
                        # contextvars, exactly the context the cold inline walk runs in
                        # (ContextVars do not cross a bare Thread; HX012).
                        from agent.memory_provider import spawn_context_thread  # late import
                        spawn_context_thread(_background_walk, name="roster-walk-refresh",
                                             args=(eff_ttl, started_gen)).start()
                    except Exception:  # health: allow BLE001 -- a kick that cannot launch must release the claim it took; stranding busy with no thread behind it wedges every later cold read forever
                        _PROFILE_LIST_CACHE["busy"] = False
                        _PROFILE_LIST_COND.notify_all()
                        logger.warning("roster re-walk could not start; serving the previous "
                                       "roster and re-kicking on the next expired poll",
                                       exc_info=True)
                return list(expired_value)
            if not _PROFILE_LIST_CACHE["busy"]:
                break
            _PROFILE_LIST_COND.wait()
        _PROFILE_LIST_CACHE["busy"] = True
        started_gen = _PROFILE_LIST_CACHE["gen"]
    # Cold path: no value to serve, so this caller walks (waiters block on it) — correctness
    # for the first call after boot and after every mutation invalidation.
    return _walk_and_cache(eff_ttl, started_gen)
