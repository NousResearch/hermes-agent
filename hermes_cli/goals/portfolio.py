"""Tracked goals: a profile-local list of objectives that are kept, not run.

A ``/goal`` is a session loop: setting one starts turns. A tracked goal is a record the user
keeps (title, intent, stable id, status, rank, milestones) with no model, no job and no turn
behind it. It may LINK chats whose ``/goal`` loops serve it; linking reads those loops, it never
starts, resumes or pauses them. Ideas are tentative records with an origin and evidence (from the
user or an installed adapter); only an explicit ``promote`` turns one into a goal. An adapter passes
the id of the thing it observed as ``source_id``: proposing the same source again returns the record
already kept for it (idea, promoted goal or dismissed idea) instead of a second one.

Storage is ``<HERMES_HOME>/goals/portfolio.db`` (SQLite, one write transaction per mutation), so
every chat, terminal and process of the profile sees the same list. Writes that act on a view the
caller already holds carry its version: ``edit`` an ``expect_revision``, ``move`` the sibling
order it saw; a stale view raises :class:`PortfolioConflict` and changes nothing.
"""

from __future__ import annotations

import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

from hermes_constants import get_hermes_home, mkdir_under_hermes_home

KINDS = ("goal", "idea")
STATUSES = ("active", "paused", "done", "retired")
SETTABLE_STATUSES = ("active", "paused", "done")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS goals (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    intent TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    parent_id TEXT,
    rank INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    origin TEXT NOT NULL DEFAULT 'user',
    evidence TEXT NOT NULL DEFAULT '',
    source_id TEXT,
    status_before_retire TEXT,
    retired_reason TEXT,
    retired_at REAL,
    promoted_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS goal_links (
    goal_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    linked_at REAL NOT NULL,
    PRIMARY KEY (goal_id, session_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS goals_source_id ON goals (source_id) WHERE source_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS goal_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id TEXT NOT NULL,
    at REAL NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
"""


class PortfolioError(ValueError):
    """A request the tracker refuses (unknown id, bad status, a cycle)."""


class PortfolioConflict(PortfolioError):
    """The caller's view is stale; nothing was written. ``current`` is the fresh state."""

    def __init__(self, message: str, current: object):
        super().__init__(message)
        self.current = current


@dataclass(frozen=True)
class TrackedGoal:
    id: str
    kind: str
    title: str
    intent: str
    status: str
    parent_id: Optional[str]
    rank: int
    revision: int
    origin: str
    evidence: str
    source_id: Optional[str]
    retired_reason: Optional[str]
    retired_at: Optional[float]
    promoted_at: Optional[float]
    created_at: float
    updated_at: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class GoalEvent:
    at: float
    action: str
    detail: str


_COLUMNS = ", ".join(TrackedGoal.__dataclass_fields__)


def portfolio_path() -> Path:
    return get_hermes_home() / "goals" / "portfolio.db"


@contextmanager
def _db(write: bool) -> Iterator[sqlite3.Connection]:
    path = portfolio_path()
    mkdir_under_hermes_home(path.parent)
    with closing(sqlite3.connect(path, timeout=10.0, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")


def _row(conn: sqlite3.Connection, goal_id: str) -> TrackedGoal:
    key = str(goal_id or "").strip()
    if not key:
        raise PortfolioError("A goal or idea id is required.")
    # A literal prefix: ``%`` or ``_`` in the argument match only themselves, never other ids.
    rows = conn.execute(f"SELECT {_COLUMNS} FROM goals WHERE substr(id, 1, ?) = ?", (len(key), key)).fetchall()
    exact = [r for r in rows if r["id"] == key]
    if exact or len(rows) == 1:
        return TrackedGoal(**dict((exact or rows)[0]))
    if not rows:
        raise PortfolioError(f"No tracked goal or idea with id {goal_id!r}.")
    raise PortfolioError(f"Id prefix {goal_id!r} matches {len(rows)} records; type more of it.")


def _siblings(conn: sqlite3.Connection, parent_id: Optional[str], kind: str) -> list[str]:
    rows = conn.execute("SELECT id FROM goals WHERE parent_id IS ? AND kind = ? ORDER BY rank, created_at",
                        (parent_id, kind)).fetchall()
    return [r["id"] for r in rows]


def _event(conn: sqlite3.Connection, goal_id: str, action: str, detail: str = "") -> None:
    conn.execute("INSERT INTO goal_events (goal_id, at, action, detail) VALUES (?, ?, ?, ?)",
                 (goal_id, time.time(), action, detail))


def _update(conn: sqlite3.Connection, goal_id: str, action: str, detail: str = "", **fields) -> None:
    sets = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE goals SET {sets}, revision = revision + 1, updated_at = ? WHERE id = ?",
                 (*fields.values(), time.time(), goal_id))
    _event(conn, goal_id, action, detail)


def _clean_title(title: str) -> str:
    text = " ".join(str(title or "").split())
    if not text:
        raise PortfolioError("A title is required.")
    return text


def _check_parent(conn: sqlite3.Connection, goal_id: Optional[str], parent_id: Optional[str]) -> Optional[str]:
    """The resolved parent id; refuses ideas as parents and any move under the goal's own subtree."""
    if not parent_id:
        return None
    parent = _row(conn, parent_id)
    if parent.kind != "goal":
        raise PortfolioError("Milestones live under goals; promote the idea first.")
    cursor: Optional[str] = parent.id
    while cursor:
        if cursor == goal_id:
            raise PortfolioError("A goal cannot move under itself or one of its own milestones.")
        cursor = conn.execute("SELECT parent_id FROM goals WHERE id = ?", (cursor,)).fetchone()["parent_id"]
    return parent.id


def _insert(conn: sqlite3.Connection, *, kind: str, title: str, intent: str, parent_id: Optional[str],
            origin: str, evidence: str, source_id: Optional[str] = None) -> TrackedGoal:
    goal_id = f"g-{secrets.token_hex(4)}"  # same id before and after promotion
    parent = _check_parent(conn, None, parent_id)
    rank = len(_siblings(conn, parent, kind))
    now = time.time()
    conn.execute(
        "INSERT INTO goals (id, kind, title, intent, status, parent_id, rank, origin, evidence, source_id,"
        " created_at, updated_at) VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?)",
        (goal_id, kind, _clean_title(title), str(intent or "").strip(), parent, rank, origin, evidence.strip(),
         source_id, now, now))
    _event(conn, goal_id, "created", origin)
    return _row(conn, goal_id)


def track(title: str, *, intent: str = "", parent_id: Optional[str] = None) -> TrackedGoal:
    """Keep a goal (or, with ``parent_id``, a milestone) without starting anything."""
    with _db(write=True) as conn:
        return _insert(conn, kind="goal", title=title, intent=intent, parent_id=parent_id, origin="user", evidence="")


def propose(title: str, *, origin: str, evidence: str = "", intent: str = "",
            source_id: Optional[str] = None) -> tuple[TrackedGoal, bool]:
    """Record a tentative idea with where it came from; it stays an idea until promoted. Returns the
    record and whether it is new: a ``source_id`` already kept (as an idea, a promoted goal or a
    dismissed idea) returns that record unchanged with ``False``."""
    who = str(origin or "").strip()
    if not who:
        raise PortfolioError("An idea needs an origin (who or what suggested it).")
    source = str(source_id or "").strip() or None
    with _db(write=True) as conn:
        kept = conn.execute("SELECT id FROM goals WHERE source_id = ?", (source,)).fetchone() if source else None
        if kept:
            return _row(conn, kept["id"]), False
        return _insert(conn, kind="idea", title=title, intent=intent, parent_id=None, origin=who,
                       evidence=evidence, source_id=source), True


def promote(goal_id: str) -> tuple[TrackedGoal, bool]:
    """Turn an idea into a goal, keeping its id, origin and evidence. Idempotent: a second call
    returns the same goal with ``False`` (already promoted)."""
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if goal.kind == "goal":
            return goal, False
        if goal.status == "retired":
            raise PortfolioError("Restore the dismissed idea before promoting it.")
        rank = len(_siblings(conn, None, "goal"))
        _update(conn, goal.id, "promoted", kind="goal", rank=rank, promoted_at=time.time())
        _renumber(conn, None, "idea")
        return _row(conn, goal.id), True


def edit(goal_id: str, *, title: Optional[str] = None, intent: Optional[str] = None,
         expect_revision: Optional[int] = None) -> TrackedGoal:
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if expect_revision is not None and goal.revision != expect_revision:
            raise PortfolioConflict(
                f"{goal.id} changed since revision {expect_revision} (now {goal.revision}); reload and retry.", goal)
        fields = {}
        if title is not None:
            fields["title"] = _clean_title(title)
        if intent is not None:
            fields["intent"] = intent.strip()
        if not fields:
            return goal
        _update(conn, goal.id, "edited", ", ".join(sorted(fields)), **fields)
        return _row(conn, goal.id)


def set_status(goal_id: str, status: str) -> TrackedGoal:
    """Set one record's own status. Siblings, children and linked chats are untouched."""
    if status not in SETTABLE_STATUSES:
        raise PortfolioError(f"Status must be one of: {', '.join(SETTABLE_STATUSES)}.")
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if goal.status == "retired":
            raise PortfolioError(f"{goal.id} is retired; restore it first.")
        if goal.status != status:
            _update(conn, goal.id, status, f"{goal.status} -> {status}", status=status)
        return _row(conn, goal.id)


def retire(goal_id: str, reason: str = "") -> TrackedGoal:
    """Archive a goal or dismiss an idea, keeping its history. Linked chats are not touched."""
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if goal.status == "retired":
            return goal
        why = str(reason or "").strip()
        _update(conn, goal.id, "retired", why, status="retired", status_before_retire=goal.status,
                retired_reason=why, retired_at=time.time())
        return _row(conn, goal.id)


def restore(goal_id: str) -> TrackedGoal:
    """Bring a retired record back to the status it had. Linked chats stay as they are."""
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if goal.status != "retired":
            raise PortfolioError(f"{goal.id} is not retired.")
        before = conn.execute("SELECT status_before_retire FROM goals WHERE id = ?", (goal.id,)).fetchone()[0]
        _update(conn, goal.id, "restored", f"back to {before or 'paused'}",
                status=before or "paused", status_before_retire=None, retired_reason=None, retired_at=None)
        return _row(conn, goal.id)


def set_parent(goal_id: str, parent_id: Optional[str]) -> TrackedGoal:
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if goal.kind != "goal":
            raise PortfolioError("Promote the idea before nesting it.")
        parent = _check_parent(conn, goal.id, parent_id)
        if parent == goal.parent_id:
            return goal
        old_parent = goal.parent_id
        _update(conn, goal.id, "moved", f"under {parent or 'top level'}",
                parent_id=parent, rank=len(_siblings(conn, parent, "goal")))
        _renumber(conn, old_parent, "goal")
        return _row(conn, goal.id)


def _renumber(conn: sqlite3.Connection, parent_id: Optional[str], kind: str, order: Optional[list[str]] = None) -> None:
    for rank, sid in enumerate(order if order is not None else _siblings(conn, parent_id, kind)):
        conn.execute("UPDATE goals SET rank = ? WHERE id = ?", (rank, sid))


_RELATIVE_MOVES = {
    "first": lambda here, count: 0,
    "last": lambda here, count: count - 1,
    "up": lambda here, count: here - 1,
    "down": lambda here, count: here + 1,
}


def reorder(goal_id: str, position: int | str, *, expect_order: Optional[list[str]] = None) -> list[str]:
    """Move a record among its siblings; returns the new order.

    ``position`` is a 0-based index (clamped) or one of ``first``/``last``/``up``/``down``,
    resolved against the sibling order read in the same write transaction. ``expect_order`` is
    the sibling order the caller saw; when another writer reordered, added or removed a sibling
    since, raises :class:`PortfolioConflict` carrying the fresh order. Title, intent and status
    edits never conflict with a reorder."""
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        order = _siblings(conn, goal.parent_id, goal.kind)
        if expect_order is not None and [_row(conn, g).id for g in expect_order] != order:
            raise PortfolioConflict("The order changed since you loaded it; reload and retry.", order)
        if isinstance(position, str):
            if position not in _RELATIVE_MOVES:
                raise PortfolioError(f"Position must be an index or one of: {', '.join(_RELATIVE_MOVES)}.")
            position = _RELATIVE_MOVES[position](order.index(goal.id), len(order))
        order.remove(goal.id)
        order.insert(max(0, min(position, len(order))), goal.id)
        _renumber(conn, goal.parent_id, goal.kind, order)
        _event(conn, goal.id, "ranked", str(order.index(goal.id) + 1))
        return order


def siblings(goal_id: str) -> tuple[Optional[TrackedGoal], list[TrackedGoal]]:
    """The parent (``None`` at top level) and every sibling of a record in rank order, the record
    itself and retired siblings included: ``[g.id for g in records]`` is the ``expect_order`` a
    :func:`reorder` from this view must carry."""
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        parent = _row(conn, goal.parent_id) if goal.parent_id else None
        return parent, [_row(conn, sid) for sid in _siblings(conn, goal.parent_id, goal.kind)]


def link_session(goal_id: str, session_id: str) -> TrackedGoal:
    """Record that a chat works toward this goal. Nothing in that chat starts or changes."""
    sid = str(session_id or "").strip()
    if not sid:
        raise PortfolioError("A session id is required.")
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if conn.execute("INSERT OR IGNORE INTO goal_links VALUES (?, ?, ?)", (goal.id, sid, time.time())).rowcount:
            _event(conn, goal.id, "linked", sid)
        return goal


def unlink_session(goal_id: str, session_id: str) -> TrackedGoal:
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        if conn.execute("DELETE FROM goal_links WHERE goal_id = ? AND session_id = ?", (goal.id, session_id)).rowcount:
            _event(conn, goal.id, "unlinked", session_id)
        return goal


def get(goal_id: str) -> TrackedGoal:
    with _db(write=False) as conn:
        return _row(conn, goal_id)


def list_records(*, kind: str = "goal", include_retired: bool = False) -> list[TrackedGoal]:
    """Records of one kind, depth-first in rank order (each goal, then its milestones)."""
    with _db(write=False) as conn:
        rows = [TrackedGoal(**dict(r)) for r in conn.execute(
            f"SELECT {_COLUMNS} FROM goals WHERE kind = ? ORDER BY rank, created_at", (kind,))]
    visible = [g for g in rows if include_retired or g.status != "retired"]
    by_parent: dict[Optional[str], list[TrackedGoal]] = {}
    for goal in visible:
        by_parent.setdefault(goal.parent_id, []).append(goal)
    ids = {g.id for g in visible}
    out: list[TrackedGoal] = []

    def walk(parent: Optional[str]) -> None:
        for goal in by_parent.get(parent, []):
            out.append(goal)
            walk(goal.id)

    walk(None)
    for orphan in visible:  # parent hidden (retired): the orphan's whole subtree stays listed
        if orphan.parent_id and orphan.parent_id not in ids:
            out.append(orphan)
            walk(orphan.id)
    return out


def rollup(goal_id: str) -> dict[str, int]:
    """Direct milestones of a goal counted by status (retired ones included)."""
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        rows = conn.execute("SELECT status, COUNT(*) FROM goals WHERE parent_id = ? GROUP BY status", (goal.id,))
        return {status: count for status, count in rows}


def links(goal_id: str) -> list[str]:
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        return [r[0] for r in conn.execute(
            "SELECT session_id FROM goal_links WHERE goal_id = ? ORDER BY linked_at", (goal.id,))]


def goals_linking(session_ids: Sequence[str]) -> list[tuple[TrackedGoal, list[tuple[str, float]]]]:
    """Unretired goals that link any of ``session_ids`` (one conversation's compression segments, by
    exact id), in rank order, each with all of its links ``(session_id, linked_at)`` oldest first. A
    profile with no tracker yet reads as none: this read never creates ``portfolio.db``."""
    ids = [sid for sid in dict.fromkeys(session_ids) if sid]
    if not ids or not portfolio_path().is_file():
        return []
    with _db(write=False) as conn:
        goals = [TrackedGoal(**dict(r)) for r in conn.execute(
            f"SELECT {_COLUMNS} FROM goals WHERE status != 'retired' AND id IN "
            f"(SELECT goal_id FROM goal_links WHERE session_id IN ({', '.join('?' * len(ids))})) "
            "ORDER BY rank, created_at", ids)]
        return [(goal, [(r[0], r[1]) for r in conn.execute(
            "SELECT session_id, linked_at FROM goal_links WHERE goal_id = ? ORDER BY linked_at", (goal.id,))])
                for goal in goals]


def history(goal_id: str) -> list[GoalEvent]:
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        return [GoalEvent(r["at"], r["action"], r["detail"]) for r in conn.execute(
            "SELECT at, action, detail FROM goal_events WHERE goal_id = ? ORDER BY seq", (goal.id,))]
