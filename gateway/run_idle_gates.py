"""Idle gates for the gateway's per-profile pollers (heartbeat restore, handoff watcher, idle wakeups).

Entering ``_profile_runtime_scope`` costs a config.yaml load, a ``.env`` parse, secret hydration and a
terminal-policy build; on a multiplex gateway the pollers paid that per profile per tick with nothing
to do. Each gate answers "does this profile's store hold work?" from the goals-cached store handle with
ONLY the HERMES_HOME contextvar installed. Every gate fails OPEN: an unavailable store, a failing
read or a corrupt row is "cannot prove emptiness", never "idle".
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from utils.unchanged_empty import UnchangedEmpty

logger = logging.getLogger("gateway.run")

_IDLE_CACHE_MAX = 256
_idle_cache_lock = threading.Lock()
# (kind, db_path_str) -> settled (dev, ino, db_mtime_ns, db_size, wal_mtime_ns, wal_size)
_idle_false_cache: dict[tuple[str, str], tuple] = {}


def _settled_state_db_sig(db_path: Path) -> Optional[tuple]:
    try:
        st = os.stat(db_path)
    except OSError:
        return None
    wal_mtime: Optional[int] = None
    wal_size: Optional[int] = None
    try:
        wst = os.stat(f"{db_path}-wal")
        wal_mtime = wst.st_mtime_ns
        wal_size = wst.st_size
    except OSError:
        pass
    newest_mtime = st.st_mtime_ns if wal_mtime is None else max(st.st_mtime_ns, wal_mtime)
    try:
        from utils import mtime_is_racy
        if mtime_is_racy(newest_mtime):
            return None
    except (ImportError, OSError, ValueError, TypeError):
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, wal_mtime, wal_size)


def _cached_false_gate(kind: str, db_path: Path, probe: Callable[[], bool]) -> bool:
    key = (kind, str(db_path))
    sig = _settled_state_db_sig(db_path)
    if sig is not None:
        with _idle_cache_lock:
            if _idle_false_cache.get(key) == sig:
                return False
    result = probe()
    with _idle_cache_lock:
        if result:
            _idle_false_cache.pop(key, None)
        elif sig is not None:
            if len(_idle_false_cache) >= _IDLE_CACHE_MAX:
                _idle_false_cache.clear()
            _idle_false_cache[key] = sig
    return result

# The watchers' own memory. The gates themselves always read: idle exit decides on them.
_watched_stores = UnchangedEmpty()


def store_files(profile_home: Path) -> tuple[Path, Path]:
    db = Path(profile_home) / "state.db"
    if db.is_symlink():
        db = Path(os.path.realpath(db))
    return db, db.with_name(f"{db.name}-wal")


def _profile_session_db_probe(profile_home: Path) -> Optional[Any]:
    """The goals-cached store handle for *profile_home*; None when unavailable."""
    from hermes_cli.goals.manager import _get_session_db
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(profile_home))
    try:
        return _get_session_db()
    except Exception:
        logger.debug("session-db probe failed for %s", profile_home, exc_info=True)
        return None
    finally:
        reset_hermes_home_override(token)


def _gate(profile_home: Path, store_has_work: Callable[[Any], bool], *, cache_kind: str = "") -> bool:
    def _run() -> bool:
        db = _profile_session_db_probe(profile_home)
        if db is None:
            return True
        try:
            return store_has_work(db)
        except Exception:
            logger.debug("idle probe failed for %s; keeping the full sweep", profile_home, exc_info=True)
            return True

    if cache_kind:
        return _cached_false_gate(cache_kind, Path(profile_home) / "state.db", _run)
    return _run()


def profile_has_active_heartbeat(profile_home: Path) -> bool:
    from hermes_cli.heartbeat import store_has_active_heartbeat

    return _gate(profile_home, store_has_active_heartbeat, cache_kind="heartbeat")


def profile_active_heartbeat_ids(profile_home: Path) -> Optional[set[str]]:
    """Active heartbeat session IDs in *profile_home*; None when the store cannot prove them (fail open)."""
    from hermes_cli.heartbeat import store_active_heartbeat_ids

    db = _profile_session_db_probe(profile_home)
    if db is None:
        return None
    try:
        return store_active_heartbeat_ids(db)
    except Exception:
        logger.debug("heartbeat id probe failed for %s; keeping the full sweep", profile_home, exc_info=True)
        return None


def profile_has_active_loop(profile_home: Path) -> bool:
    from hermes_cli.loops import store_has_active_loop

    return _gate(profile_home, store_has_active_loop, cache_kind="loop")


def profile_has_parked_goal(profile_home: Path) -> bool:
    from hermes_cli.goals import store_has_parked_goal

    return _gate(profile_home, store_has_parked_goal)


def profile_has_live_parked_goal(profile_home: Path) -> bool:
    """A parked goal of a session that is still OPEN. An ended session's saved goal (a CLI exit leaves the
    row behind) is resumed by hand, never by an idle wake, so it must not hold an idle-exiting gateway."""
    from hermes_cli.goals import store_has_parked_goal

    return _gate(profile_home, lambda store: store_has_parked_goal(store, live_sessions_only=True))


def profile_has_idle_wakeup_work(profile_home: Path) -> bool:
    """A store the idle wakeup scan must enter at all: an active /loop or a /goal holding a wait barrier."""
    return profile_has_active_loop(profile_home) or profile_has_parked_goal(profile_home)


def profile_has_pending_handoff(profile_home: Path) -> bool:
    return _gate(profile_home, lambda store: store.coordination.has_pending_handoffs(), cache_kind="handoff")


def root_store_idle_unchanged(kind: str, db_path: Optional[Path]) -> bool:
    """True when *db_path* has a settled signature matching a previously recorded False idle check."""
    if db_path is None:
        return False
    sig = _settled_state_db_sig(Path(db_path))
    if sig is None:
        return False
    with _idle_cache_lock:
        return _idle_false_cache.get((kind, str(db_path))) == sig


def record_root_store_idle(kind: str, db_path: Optional[Path], *, has_work: bool) -> None:
    """Record whether a root-store poll found work; caches only settled False answers."""
    if db_path is None:
        return
    key = (kind, str(db_path))
    if has_work:
        with _idle_cache_lock:
            _idle_false_cache.pop(key, None)
        return
    sig = _settled_state_db_sig(Path(db_path))
    if sig is None:
        return
    with _idle_cache_lock:
        if len(_idle_false_cache) >= _IDLE_CACHE_MAX:
            _idle_false_cache.clear()
        _idle_false_cache[key] = sig


def watched_heartbeat_ids(profile_home: Path) -> Optional[set[str]]:
    """``profile_active_heartbeat_ids`` for the restore poll: a store unchanged since it held none is not read."""
    ids: Optional[set[str]] = set()

    def read() -> bool:
        nonlocal ids
        ids = profile_active_heartbeat_ids(profile_home)
        return ids is None or bool(ids)

    _watched_stores.has_work(("heartbeat", str(profile_home)), store_files(profile_home), read)
    return ids


async def off_loop_gate(runner: object, probe: Callable[[], bool]) -> bool:
    """Run a sync gate through the runner's executor hop; bare test stand-ins fail open."""
    offload = getattr(runner, "_run_in_executor_with_context", None)
    if not callable(offload):
        return True
    return bool(await offload(probe))


_HANDOFF_SCOPES_TTL_S = 10.0


def cached_handoff_watch_scopes(
    runner: object, get_home_fn: Callable[[], Path], resolver: Callable[[Any], Any]
) -> list:
    config = getattr(runner, "config", None)
    if config is None or not getattr(config, "multiplex_profiles", False):
        return [(None, None)]
    profiles_dir = get_home_fn() / "profiles"
    try:
        dir_mtime = os.stat(profiles_dir).st_mtime_ns
    except OSError:
        dir_mtime = None
    now = time.monotonic()
    cached = getattr(runner, "_handoff_scopes_cache", None)
    if cached is not None and cached[0] is config and cached[1] is resolver and cached[2] == dir_mtime and now - cached[3] < _HANDOFF_SCOPES_TTL_S:
        return list(cached[4])
    scopes: list = [(None, None)]
    ok = True
    try:
        for name, home in resolver(config):
            if home is None or not name or name == "default":
                continue
            scopes.append((name, home))
    except Exception:
        ok = False
        logger.debug("Could not resolve multiplex homes for handoff watcher", exc_info=True)
    if ok:
        try:
            setattr(runner, "_handoff_scopes_cache", (config, resolver, dir_mtime, now, list(scopes)))
        except (AttributeError, TypeError):
            logger.debug("Could not cache handoff watch scopes on runner", exc_info=True)
    return scopes


async def list_pending_handoffs_guarded(store: Any, profile_name: Optional[str]) -> list:
    db_path = getattr(store, "db_path", None) if profile_name is None else None
    if db_path is not None and root_store_idle_unchanged("handoff_root", db_path):
        return []
    pending = await store.aio.coordination.list_pending_handoffs()
    if db_path is not None:
        record_root_store_idle("handoff_root", db_path, has_work=bool(pending))
    return pending


async def scopes_with_work(runner: object, scopes: list, gate: Callable[[Path], bool]) -> list:
    """Select served profile scopes with pending work using the watcher cache."""
    offload = getattr(runner, "_run_in_executor_with_context", None)
    if not callable(offload) or all(home is None for _name, home in scopes):
        return scopes

    def select() -> list:
        return [(name, home) for name, home in scopes if home is None or _watched_stores.has_work(
            (gate, str(home)), store_files(home), lambda home=home: gate(home))]

    return await offload(select)
