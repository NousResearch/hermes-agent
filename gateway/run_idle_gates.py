"""Idle gates for the gateway's per-profile pollers (heartbeat restore, handoff watcher, loop wakeup).

Entering ``_profile_runtime_scope`` costs a config.yaml load, a ``.env`` parse, secret hydration and a
terminal-policy build; on a multiplex gateway the pollers paid that per profile per tick with nothing
to do. Each gate answers "does this profile's store hold work?" from the goals-cached store handle with
ONLY the HERMES_HOME contextvar installed. Every gate fails OPEN: an unavailable store, a failing
read or a corrupt row is "cannot prove emptiness", never "idle".
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

from utils.unchanged_empty import UnchangedEmpty

logger = logging.getLogger("gateway.run")

# The watchers' own memory. The gates themselves always read: idle exit decides on them.
_watched_stores = UnchangedEmpty()


def store_files(profile_home: Path) -> tuple[Path, Path]:
    """The files a commit to *profile_home*'s store moves. SQLite keeps the WAL beside the real file of a linked store."""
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


def _gate(profile_home: Path, store_has_work: Callable[[Any], bool]) -> bool:
    db = _profile_session_db_probe(profile_home)
    if db is None:
        return True
    try:
        return store_has_work(db)
    except Exception:
        logger.debug("idle probe failed for %s; keeping the full sweep", profile_home, exc_info=True)
        return True


def profile_has_active_heartbeat(profile_home: Path) -> bool:
    from hermes_cli.heartbeat import store_has_active_heartbeat

    return _gate(profile_home, store_has_active_heartbeat)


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

    return _gate(profile_home, store_has_active_loop)


def profile_has_pending_handoff(profile_home: Path) -> bool:
    return _gate(profile_home, lambda store: store.coordination.has_pending_handoffs())


def watched_heartbeat_ids(profile_home: Path) -> Optional[set[str]]:
    """``profile_active_heartbeat_ids`` for the restore poll: a store unchanged since it held none is not read."""
    ids: Optional[set[str]] = set()

    def read() -> bool:
        nonlocal ids
        ids = profile_active_heartbeat_ids(profile_home)
        return ids is None or bool(ids)

    _watched_stores.has_work(("heartbeat", str(profile_home)), store_files(profile_home), read)
    return ids


def watched_loop_ids(profile_home: Path) -> set[str] | None:
    """Sessions in *profile_home* whose loop will run again, for a client's sidebar poll: a store unchanged since
    it held none is not read. None when the store cannot be read: that says nothing about its loops.

    An active row is not enough. Quitting the classic CLI ends the chat and leaves its route-less loop active but
    dormant for good (``_orphaned_loop_source`` never fires it), so that one counts only while its chat is open."""
    from hermes_cli.loops import store_active_loops
    from persistence.core.identity import SessionId

    ids: set[str] | None = set()

    def read() -> bool:
        nonlocal ids
        db = _profile_session_db_probe(profile_home)
        if db is None:
            ids = None
            return True
        try:
            ids = {sid for sid, state in store_active_loops(db)
                   if (state.route.get("platform") and state.route.get("chat_id"))
                   or ((row := db.sessions.get(SessionId(sid))) is not None and row.ended_at is None)}
        except Exception:
            logger.debug("loop id probe failed for %s", profile_home, exc_info=True)
            ids = None
            return True
        return bool(ids)

    _watched_stores.has_work(("loop-ids", str(profile_home)), store_files(profile_home), read)
    return ids


async def scopes_with_work(runner: object, scopes: list, gate: Callable[[Path], bool]) -> list:
    """The ``(profile name, home)`` scopes a watcher tick must enter: the root poll (home None) always, a served
    profile when *gate* finds work in its store. One executor hop for the whole tick, and a store unchanged since
    *gate* found nothing is not read: reading every store in turn evicts the shared pool's warm readers, so each
    read opened its database again. Runners without the hop (bare test stand-ins) enter every scope."""
    offload = getattr(runner, "_run_in_executor_with_context", None)
    if not callable(offload) or all(home is None for _name, home in scopes):
        return scopes

    def select() -> list:
        return [(name, home) for name, home in scopes if home is None or _watched_stores.has_work(
            (gate, str(home)), store_files(home), lambda home=home: gate(home))]

    return await offload(select)
