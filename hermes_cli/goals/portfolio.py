"""Tracked goals: a profile-local list of objectives that are kept, not run.

A ``/goal`` is a session loop: setting one starts turns. A tracked goal is a record the user
keeps (title, intent, stable id, status, rank, milestones) with no model, no job and no turn
behind it. It may LINK chats whose ``/goal`` loops serve it; linking reads those loops, it never
starts, resumes or pauses them. Ideas are tentative records with an origin and evidence (from the
user or an installed adapter); only an explicit ``promote`` turns one into a goal.

Storage is ``<HERMES_HOME>/goals/portfolio.db`` (SQLite, one write transaction per mutation), so
every chat, terminal and process of the profile sees the same list. Writes that act on a view the
caller already holds carry its version: ``edit`` an ``expect_revision``, ``move`` the sibling
order it saw; a stale view raises :class:`PortfolioConflict` and changes nothing.
"""

from __future__ import annotations

import math
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterator, Optional

from hermes_cli.goals.forecast import Forecast, Observation, project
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
CREATE TABLE IF NOT EXISTS goal_targets (
    goal_id TEXT PRIMARY KEY,
    target REAL NOT NULL,
    unit TEXT NOT NULL DEFAULT '',
    set_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS goal_observations (
    goal_id TEXT NOT NULL,
    on_date TEXT NOT NULL,
    value REAL NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (goal_id, on_date)
);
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
    retired_reason: Optional[str]
    retired_at: Optional[float]
    promoted_at: Optional[float]
    created_at: float
    updated_at: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Measurement:
    """A goal's numeric target and the dated values the user recorded toward it."""

    target: Optional[float]
    unit: str
    observations: tuple[Observation, ...]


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
    rows = conn.execute(f"SELECT {_COLUMNS} FROM goals WHERE id = ? OR id LIKE ?",
                        (goal_id, f"{goal_id}%")).fetchall()
    exact = [r for r in rows if r["id"] == goal_id]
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
            origin: str, evidence: str) -> TrackedGoal:
    goal_id = f"g-{secrets.token_hex(4)}"  # same id before and after promotion
    parent = _check_parent(conn, None, parent_id)
    rank = len(_siblings(conn, parent, kind))
    now = time.time()
    conn.execute(
        "INSERT INTO goals (id, kind, title, intent, status, parent_id, rank, origin, evidence, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)",
        (goal_id, kind, _clean_title(title), str(intent or "").strip(), parent, rank, origin, evidence.strip(), now, now))
    _event(conn, goal_id, "created", origin)
    return _row(conn, goal_id)


def track(title: str, *, intent: str = "", parent_id: Optional[str] = None) -> TrackedGoal:
    """Keep a goal (or, with ``parent_id``, a milestone) without starting anything."""
    with _db(write=True) as conn:
        return _insert(conn, kind="goal", title=title, intent=intent, parent_id=parent_id, origin="user", evidence="")


def propose(title: str, *, origin: str, evidence: str = "", intent: str = "") -> TrackedGoal:
    """Record a tentative idea with where it came from; it stays an idea until promoted."""
    source = str(origin or "").strip()
    if not source:
        raise PortfolioError("An idea needs an origin (who or what suggested it).")
    with _db(write=True) as conn:
        return _insert(conn, kind="idea", title=title, intent=intent, parent_id=None, origin=source, evidence=evidence)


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


def reorder(goal_id: str, position: int, *, expect_order: Optional[list[str]] = None) -> list[str]:
    """Move a record to ``position`` (0-based, clamped) among its siblings; returns the new order.

    ``expect_order`` is the sibling order the caller saw; when another writer reordered,
    added or removed a sibling since, raises :class:`PortfolioConflict` carrying the fresh
    order. Title, intent and status edits never conflict with a reorder."""
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        order = _siblings(conn, goal.parent_id, goal.kind)
        if expect_order is not None and [_row(conn, g).id for g in expect_order] != order:
            raise PortfolioConflict("The order changed since you loaded it; reload and retry.", order)
        order.remove(goal.id)
        order.insert(max(0, min(position, len(order))), goal.id)
        _renumber(conn, goal.parent_id, goal.kind, order)
        _event(conn, goal.id, "ranked", str(order.index(goal.id) + 1))
        return order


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
    out.extend(g for g in visible if g.parent_id and g.parent_id not in ids and g not in out)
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


def history(goal_id: str) -> list[GoalEvent]:
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        return [GoalEvent(r["at"], r["action"], r["detail"]) for r in conn.execute(
            "SELECT at, action, detail FROM goal_events WHERE goal_id = ? ORDER BY seq", (goal.id,))]


def _number(value: float, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise PortfolioError(f"The {what} must be a number.") from None
    if not math.isfinite(number):
        raise PortfolioError(f"The {what} must be a finite number.")
    return number


def _fmt(value: float) -> str:
    return f"{value:g}"


def set_target(goal_id: str, target: float, *, unit: str = "") -> TrackedGoal:
    """Give a goal a measurable target (``unit`` is a label only: no conversion, no account link)."""
    number = _number(target, "target")
    label = " ".join(str(unit or "").split())
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        conn.execute("INSERT OR REPLACE INTO goal_targets VALUES (?, ?, ?, ?)", (goal.id, number, label, time.time()))
        _event(conn, goal.id, "target", f"{_fmt(number)} {label}".strip())
        return goal


def observe(goal_id: str, value: float, *, on: date) -> TrackedGoal:
    """Record the value on a date; a second value for the same date replaces the first."""
    number = _number(value, "value")
    if on > date.today():
        raise PortfolioError("An observation cannot be dated in the future.")
    with _db(write=True) as conn:
        goal = _row(conn, goal_id)
        conn.execute("INSERT OR REPLACE INTO goal_observations VALUES (?, ?, ?, ?)",
                     (goal.id, on.isoformat(), number, time.time()))
        _event(conn, goal.id, "observed", f"{_fmt(number)} on {on.isoformat()}")
        return goal


def measurement(goal_id: str) -> Measurement:
    with _db(write=False) as conn:
        goal = _row(conn, goal_id)
        row = conn.execute("SELECT target, unit FROM goal_targets WHERE goal_id = ?", (goal.id,)).fetchone()
        obs = tuple(Observation(date.fromisoformat(r["on_date"]), r["value"]) for r in conn.execute(
            "SELECT on_date, value FROM goal_observations WHERE goal_id = ? ORDER BY on_date", (goal.id,)))
    return Measurement(row["target"] if row else None, row["unit"] if row else "", obs)


def forecast(goal_id: str) -> Forecast:
    """When the recorded pace reaches the target, as a range; see :mod:`hermes_cli.goals.forecast`."""
    measured = measurement(goal_id)
    return project(measured.observations, measured.target)
