"""Whether work a session started is still running and will wake it when it ends.

A session that ended its turn on a background process, a delegation or a Kanban card comes back by itself, so
its prompt cache is worth keeping even when no person types into it.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from typing import Any

logger = logging.getLogger(__name__)

#: How long after its turn ended a session is kept warm for the work it waits on.
WAIT_SECONDS = 30 * 60.0
#: Card states in which something is moving. A blocked, planned or untriaged card can sit for days.
_MOVING = ("ready", "running", "review")


def _processes(key: str) -> bool:
    """A pattern watch is no promise: a server that already printed its line can run for days."""
    from terminal_backends.process_registry import process_registry

    return process_registry._any_running(lambda s: s.session_key == key and not s.exited and s.notify_on_complete)


def _delegations(key: str) -> bool:
    """One with an ``origin_session_id`` only adds its result to that session's history: no turn starts."""
    from agent.subagents.background import _LIVE_STATES, list_async_delegations

    return any(d.get("session_key") == key and d.get("status") in _LIVE_STATES and not d.get("origin_session_id")
               for d in list_async_delegations())


def _wakes(sub: dict[str, Any], key: str) -> bool:
    """Whether the notifier's wake for *sub* lands in the session *key* names: the key its source builds,
    under any of the per-user isolation settings (*key* itself tells which one is on)."""
    from gateway.config import Platform
    from gateway.session import SessionSource, build_session_key

    meta = sub.get("delivery_metadata") or {}
    source = SessionSource(
        platform=Platform(sub["platform"].lower()), chat_id=sub["chat_id"],
        chat_type=sub.get("chat_type") or meta.get("chat_type") or "group", thread_id=sub.get("thread_id") or None,
        user_id=sub.get("user_id"), user_id_alt=sub.get("user_id_alt"), scope_id=meta.get("scope_id"))
    return any(build_session_key(source, group, thread, profile=sub.get("notifier_profile")) == key
               for group in (True, False) for thread in (False, True))


def _cards(key: str) -> bool:
    """A moving card on any board whose end wakes this session (a row that only posts a notice does not)."""
    from hermes_cli import kanban_db
    from hermes_cli.kanban_db_boards import list_boards
    from hermes_cli.kanban_db_notify import _decode_notify_delivery_metadata

    query = (
        "SELECT s.* FROM kanban_notify_subs s JOIN tasks t ON t.id = s.task_id "
        f"WHERE t.status IN ({', '.join('?' * len(_MOVING))}) AND s.delivery_mode IN ('wake', 'notify+wake') "
        "AND s.chat_id != '' AND instr(?, s.chat_id)")
    for board in list_boards(include_archived=False):
        path = kanban_db.kanban_db_path(board=board["slug"])
        if not path.exists():
            continue
        try:
            with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                rows = [dict(row) for row in conn.execute(query, (*_MOVING, key))]
        except sqlite3.Error:
            logger.debug("own work: board %s is not readable", board["slug"], exc_info=True)
            continue
        for row in rows:
            row["delivery_metadata"] = _decode_notify_delivery_metadata(row.get("delivery_metadata"))
            if _wakes(row, key):
                return True
    return False


def awaits_own_work(agent: Any) -> bool:
    """Whether something *agent*'s session started will start its next turn. A source that fails counts as no."""
    key = str(getattr(agent, "_gateway_session_key", None) or "")
    if not key:
        return False
    for source in (_processes, _delegations, _cards):
        try:
            if source(key):
                return True
        except Exception:  # health: allow BLE001 -- warming is best effort and must not disturb a turn; logged
            logger.debug("own work: a wake source failed", exc_info=True)
    return False
