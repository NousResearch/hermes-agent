import json
import re
from collections.abc import Callable
from datetime import datetime, tzinfo
from sqlite3 import Connection, DatabaseError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.board_open_memory import State, add, conversion_zone, names, stop_sql

ROUTINE = "kanban-scheduled-deadlines"
SINCE = "1.0.0"

# Copied from hermes-agent v1.0.0 hermes_cli/kanban_db_schedule.py:23-33; changes: none.
_MARKER_TOKEN_RE = re.compile(r"SCHEDULED_UNTIL")
_MARKER_SEP_RE = re.compile(r"\s*[=:]\s*")
_MARKER_INSTANT_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}"  # date
    r"(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:[.,]\d{1,6})?"  # optional time
    r"(?:Z|z|[+-]\d{2}:?\d{2})?)?"  # optional offset
)
# What may follow the instant without changing it (``... - <why>``, quotes).
_MARKER_UNREAD_RE = re.compile(r"[.,:]?\d|:|[Tt]\d")
_MARKER_TAIL_PUNCT = ",;)]}>.\"'`"
_MARKER_LEAD_PUNCT = "`'\"([<{"


# caller supplies the conversion zone, return only epoch, not diagnostic raw spelling.
# Copied from hermes-agent v1.0.0 hermes_cli/kanban_db_schedule.py:36-84; changes: split.
def _deadline(reason: str, zone: tzinfo | None, local_timestamp: Callable[[datetime], float]) -> int | None:
    token = _MARKER_TOKEN_RE.search(reason)
    if token is None:
        return None
    rest = reason[token.end() :]
    sep = _MARKER_SEP_RE.match(rest)
    if sep is None:
        return None
    value = rest[sep.end() :].lstrip(_MARKER_LEAD_PUNCT)
    instant = _MARKER_INSTANT_RE.match(value)
    if instant is None:
        return None
    tail = value[instant.end() :]
    if tail and not tail[0].isspace() and tail[0] not in _MARKER_TAIL_PUNCT:
        return None
    if _MARKER_UNREAD_RE.match(tail.lstrip()):
        return None
    text = instant.group(0).replace(",", ".")
    try:
        stamp = datetime.fromisoformat(text[:-1] + "+00:00" if text[-1] in "Zz" else text)
        if stamp.tzinfo is None:
            if zone is None:
                return int(local_timestamp(stamp))
            stamp = stamp.replace(tzinfo=zone)
        return int(stamp.timestamp())
    except ValueError, OverflowError, OSError:
        return None


# Original: the release only attempts ADD on a present tasks table.
def pending(db: Connection, state: State) -> bool:
    cols = names(db, "tasks")
    return bool(cols) and "scheduled_until" not in cols


# supply non-ambient timezone, discard diagnostic token.
# Copied from hermes-agent v1.0.0 hermes_cli/kanban_db_schedule.py:107-126; changes: split.
def _copy(db: Connection, zone: tzinfo | None, local_timestamp: Callable[[datetime], float]) -> None:
    rows = db.execute(
        "SELECT t.id, e.payload FROM tasks t JOIN task_events e ON e.rowid = ("
        "  SELECT MAX(rowid) FROM task_events WHERE task_id = t.id AND kind = 'scheduled')"
        " WHERE t.status = 'scheduled' AND t.scheduled_until IS NULL"
    ).fetchall()
    for task_id, payload in rows:
        try:
            reason = (json.loads(payload or "{}") or {}).get("reason")
        except ValueError, AttributeError:
            continue
        if isinstance(reason, str) and (epoch := _deadline(reason, zone, local_timestamp)) is not None:
            db.execute("UPDATE tasks SET scheduled_until = ? WHERE id = ?", (epoch, task_id))


# use routine savepoint and stop just this member on failed conversion.
# Copied from hermes-agent v1.0.0 hermes_cli/kanban_db_connect.py:1156-1172; changes: split.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        with sqlitex.savepoint(db):
            if add(db, "tasks", "scheduled_until INTEGER") and sqlitex.table_exists(db, "task_events"):
                _copy(db, conversion_zone(state), state.machine.local_timestamp)
    except DatabaseError as exc:
        stop_sql(state, exc)
