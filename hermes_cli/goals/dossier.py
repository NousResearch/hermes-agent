"""Goal dossiers: what a tracked goal is linked to, how it is really progressing, and what
happens to its work when it is retired.

A tracked goal (``portfolio``) can link existing work by reference: chats (``session:<id>``,
also a bare id), report files (``report:<path>``), board cards (``card:<task id>``, kept with the
board it is on: ``card:<board>/<task id>``) and scheduled jobs (``job:<id>``). Linking checks the item belongs to this agent and stores only the reference;
every read asks the owning store again, so a report whose access was revoked shows as
unavailable, never as remembered content, and a card shows the board's status, never a copy.

A link is ``owned`` when the user says the item was created for the goal, otherwise merely
``linked``. Retiring can pause owned work that no other live goal links; everything else is left
alone and reported, and each write's outcome (or failure) is kept on the link. The ownership and
sharing check and the write it allows run inside one write transaction on the goal store, so a
link or restore from another process waits for it instead of landing between the two.

Progress is not activity: done milestones and confirmed outcomes (keyed, so a replayed record
counts once, and retractable) are counted apart from the turns linked ``/goal`` loops spent.
Reports double as briefings: ``open_briefing`` reads the requested report or the next readable
one and marks only that one opened, only after the read succeeded. A viewer that must show the
text first calls ``read_briefing`` and then ``mark_opened`` once it is on screen.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator, Optional

from hermes_cli.goals import portfolio
from hermes_cli.goals.portfolio import PortfolioError, _db, _event, _row

REF_KINDS = ("session", "report", "card", "job")
KIND_NAMES = {"session": "chat", "report": "report", "card": "card", "job": "job"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_refs (
    goal_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    owned INTEGER NOT NULL DEFAULT 0,
    label TEXT NOT NULL DEFAULT '',
    linked_at REAL NOT NULL,
    opened_at REAL,
    last_action TEXT,
    last_error TEXT,
    last_action_at REAL,
    PRIMARY KEY (goal_id, kind, ref)
);
CREATE TABLE IF NOT EXISTS goal_progress (
    goal_id TEXT NOT NULL,
    key TEXT NOT NULL,
    at REAL NOT NULL,
    summary TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'user',
    retracted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (goal_id, key)
);
"""


class BriefingError(PortfolioError):
    """No briefing could be opened; nothing was marked as read."""


class WriteFailed(Exception):
    """An allowed action whose write did not happen; it is recorded on the link."""


@dataclass(frozen=True)
class GoalRef:
    goal_id: str
    kind: str
    ref: str
    owned: bool
    label: str
    linked_at: float
    opened_at: Optional[float] = None
    last_action: Optional[str] = None
    last_error: Optional[str] = None
    last_action_at: Optional[float] = None

    @property
    def text(self) -> str:
        return f"{self.kind}:{self.ref}"


@dataclass(frozen=True)
class RefView:
    """A link as its owning store sees it now. ``state`` never carries the item's content."""
    ref: GoalRef
    available: bool
    state: str
    updated_at: Optional[float] = None


@dataclass(frozen=True)
class ProgressEntry:
    key: str
    at: float
    summary: str
    source: str
    retracted: bool


@dataclass(frozen=True)
class Momentum:
    progress: int
    last_progress_at: Optional[float]
    activity_turns: int
    activity_chats: int
    last_activity_at: Optional[float]
    last_verdict: Optional[str]


@dataclass(frozen=True)
class WorkOutcome:
    ref: GoalRef
    action: str          # paused | detached | deleted | left | failed
    note: str = ""
    error: str = ""


# --- the owning stores -------------------------------------------------------------------


def _session_row(session_id: str):
    from hermes_cli.goals.manager import _get_session_db

    db = _get_session_db()
    return db.sessions.get(session_id) if db is not None else None


def _check_session(ref: str) -> str:
    row = _session_row(ref)
    if row is None:
        raise PortfolioError(f"No chat {ref!r} in this agent's sessions.")
    return str(row.title or "")


def _view_session(ref: GoalRef) -> RefView:
    from hermes_cli.goals.manager import load_goal

    if _session_row(ref.ref) is None:
        return RefView(ref, False, "unavailable: chat deleted")
    state = load_goal(ref.ref)
    if state is None:
        return RefView(ref, True, "no /goal loop")
    return RefView(ref, True, f"/goal loop {state.status}, {state.turns_used} turns",
                   state.last_turn_at or None)


def _check_report(ref: str) -> str:
    path = Path(ref)
    if not path.is_file():
        raise PortfolioError(f"No readable file at {ref}.")
    with open(path, "rb"):
        pass
    return path.name


def _view_report(ref: GoalRef) -> RefView:
    try:
        stat = os.stat(ref.ref)
        with open(ref.ref, "rb"):
            pass
    except FileNotFoundError:
        return RefView(ref, False, "unavailable: file missing")
    except PermissionError:
        return RefView(ref, False, "unavailable: no access")
    except OSError as exc:
        return RefView(ref, False, f"unavailable: {exc.strerror or exc}")
    return RefView(ref, True, "readable" + (", opened" if ref.opened_at else ", not opened yet"), stat.st_mtime)


def _card_ref(value: str) -> str:
    """``<board>/<task id>``: a bare task id is on the board current when it is linked."""
    from hermes_cli.kanban_db import _normalize_board_slug, get_current_board

    board, sep, task_id = value.rpartition("/")
    try:
        slug = _normalize_board_slug(board) if sep else get_current_board()
    except ValueError as exc:
        raise PortfolioError(str(exc)) from exc
    if not task_id.strip():
        raise PortfolioError("A card reference is card:<task id> or card:<board>/<task id>.")
    return f"{slug}/{task_id.strip()}"


def _card(ref: str):
    """The card and the time of its latest event, read from the board it was linked on."""
    from hermes_cli.kanban_db import board_exists, get_task, list_events
    from hermes_cli.kanban_db_connect import connect_closing

    board, _, task_id = ref.partition("/")
    if not board_exists(board):
        return None, None
    with connect_closing(board=board) as conn:
        task = get_task(conn, task_id)
        events = list_events(conn, task_id) if task is not None else []
    return task, max((e.created_at for e in events), default=None)


def _check_card(ref: str) -> str:
    task, _ = _card(ref)
    if task is None:
        raise PortfolioError(f"No card {ref.partition('/')[2]!r} on board {ref.partition('/')[0]!r}.")
    return task.title


def _view_card(ref: GoalRef) -> RefView:
    task, changed = _card(ref.ref)
    if task is None:
        return RefView(ref, False, f"unavailable: card not on board {ref.ref.partition('/')[0]}")
    return RefView(ref, True, f"card {task.status}", changed or task.created_at)


def _check_job(ref: str) -> str:
    from cron.jobs import get_job

    job = get_job(ref)
    if job is None:
        raise PortfolioError(f"No scheduled job {ref!r} for this agent.")
    return str(job.get("name") or "")


def _job_changed_at(job: dict) -> Optional[float]:
    """The latest of the times the job store keeps: created, paused, last run."""
    from datetime import datetime

    times = []
    for field in ("created_at", "paused_at", "last_run_at"):
        try:
            times.append(datetime.fromisoformat(str(job.get(field))).timestamp())
        except (TypeError, ValueError):
            continue
    return max(times, default=None)


def _view_job(ref: GoalRef) -> RefView:
    from cron.jobs import effective_job_state, get_job

    job = get_job(ref.ref)
    if job is None:
        return RefView(ref, False, "unavailable: job removed")
    return RefView(ref, True, f"job {effective_job_state(job)}", _job_changed_at(job))


_STORES: dict[str, tuple[Callable[[str], str], Callable[[GoalRef], RefView]]] = {
    "session": (_check_session, _view_session),
    "report": (_check_report, _view_report),
    "card": (_check_card, _view_card),
    "job": (_check_job, _view_job),
}


# --- links --------------------------------------------------------------------------------


def parse_ref(text: str) -> tuple[str, str]:
    """``kind:value`` (a bare value is a chat id); report paths are made absolute."""
    raw = str(text or "").strip()
    kind, sep, value = raw.partition(":")
    if not sep or kind not in REF_KINDS:
        kind, value = "session", raw
    value = value.strip()
    if not value:
        raise PortfolioError("A reference is required (a chat id, report:<path>, card:<id> or job:<id>).")
    if kind == "report":
        value = os.path.realpath(Path(value).expanduser())  # one spelling per file: ``a/../b`` and links are ``b``
    elif kind == "card":
        value = _card_ref(value)
    return kind, value


@contextmanager
def _conn(write: bool) -> Iterator[sqlite3.Connection]:
    """``portfolio``'s connection and transaction, with this module's tables."""
    with _db(write, _SCHEMA) as conn:
        yield conn


def _ref_row(row: sqlite3.Row) -> GoalRef:
    return GoalRef(row["goal_id"], row["kind"], row["ref"], bool(row["owned"]), row["label"], row["linked_at"],
                   row["opened_at"], row["last_action"], row["last_error"], row["last_action_at"])


def link(goal_id: str, text: str, *, owned: bool = False) -> GoalRef:
    """Link existing work after checking it belongs to this agent. Nothing in it changes."""
    kind, value = parse_ref(text)
    label = _STORES[kind][0](value)
    if kind == "session":
        goal = portfolio.link_session(goal_id, value)
        return GoalRef(goal.id, kind, value, False, label, time.time())
    with _conn(write=True) as conn:
        goal = _row(conn, goal_id)
        if conn.execute("INSERT OR IGNORE INTO goal_refs (goal_id, kind, ref, owned, label, linked_at)"
                        " VALUES (?, ?, ?, ?, ?, ?)", (goal.id, kind, value, int(owned), label, time.time())).rowcount:
            _event(conn, goal.id, "linked", f"{'owned ' if owned else ''}{kind} {label or value}")
        elif owned:
            conn.execute("UPDATE goal_refs SET owned = 1 WHERE goal_id = ? AND kind = ? AND ref = ?",
                         (goal.id, kind, value))
        row = conn.execute("SELECT * FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?",
                           (goal.id, kind, value)).fetchone()
        return _ref_row(row)


def _detach(goal_id: str, text: str) -> GoalRef | None:
    kind, value = parse_ref(text)
    if kind == "session":
        ref = next((r for r in refs(goal_id) if r.kind == kind and r.ref == value), None)
        portfolio.unlink_session(goal_id, value)
        return ref
    with _conn(write=True) as conn:
        goal = _row(conn, goal_id)
        # Prefer the path printed by show, even if it now points at a second linked report.
        if kind == "report":
            path = Path(text.strip().partition(":")[2].strip()).expanduser()
            stored = os.path.abspath(path)
            if stored != value and conn.execute(
                "SELECT 1 FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?",
                (goal.id, kind, stored),
            ).fetchone():
                value = stored
        row = conn.execute("SELECT * FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?",
                           (goal.id, kind, value)).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?",
                     (goal.id, kind, value))
        _event(conn, goal.id, "unlinked", f"{kind} {value}")
        return _ref_row(row)


def unlink(goal_id: str, text: str) -> bool:
    return _detach(goal_id, text) is not None


def refs(goal_id: str) -> list[GoalRef]:
    """Every link of a goal: chats first (in link order), then other work in link order."""
    with _conn(write=False) as conn:
        goal = _row(conn, goal_id)
        chats = conn.execute("SELECT session_id, linked_at FROM goal_links WHERE goal_id = ? ORDER BY linked_at",
                             (goal.id,)).fetchall()
        rows = conn.execute("SELECT * FROM goal_refs WHERE goal_id = ? ORDER BY linked_at", (goal.id,)).fetchall()
    return [GoalRef(goal.id, "session", r[0], False, "", r[1]) for r in chats] + [_ref_row(r) for r in rows]


def inspect(ref: GoalRef) -> RefView:
    return _STORES[ref.kind][1](ref)


def inspect_all(goal_id: str) -> list[RefView]:
    return [inspect(r) for r in refs(goal_id)]


def _shared_with(conn: sqlite3.Connection, ref: GoalRef) -> list[str]:
    if ref.kind == "session":
        rows = conn.execute("SELECT l.goal_id FROM goal_links l JOIN goals g ON g.id = l.goal_id"
                            " WHERE l.session_id = ? AND l.goal_id != ? AND g.status != 'retired'",
                            (ref.ref, ref.goal_id))
    else:
        rows = conn.execute("SELECT r.goal_id, r.ref FROM goal_refs r JOIN goals g ON g.id = r.goal_id"
                            " WHERE r.kind = ? AND r.goal_id != ? AND g.status != 'retired'",
                            (ref.kind, ref.goal_id)).fetchall()
        same = os.path.realpath if ref.kind == "report" else str  # a path may reach the file another way now
        rows = [r for r in rows if same(r[1]) == same(ref.ref)]
    return sorted({r[0] for r in rows})


def shared_with(ref: GoalRef) -> list[str]:
    """Other goals that are not retired and link the same item."""
    with _conn(write=False) as conn:
        return _shared_with(conn, ref)


def recent_updates(goal_id: str, limit: int = 8) -> list[tuple[float, str]]:
    """Newest first: the goal's own history merged with each linked item's latest change."""
    items = [(e.at, e.action + (f": {e.detail}" if e.detail and e.action != "created" else ""))
             for e in portfolio.history(goal_id) if e.action != "progress"]  # outcomes are listed by their own date
    for view in inspect_all(goal_id):
        if view.updated_at:
            items.append((view.updated_at, f"{KIND_NAMES[view.ref.kind]} {view.ref.label or view.ref.ref}: {view.state}"))
    items += [(p.at, f"progress: {p.summary}") for p in progress_entries(goal_id) if not p.retracted]
    return sorted(items, key=lambda item: item[0], reverse=True)[:limit]


# --- progress vs activity ----------------------------------------------------------------


def _progress_key(conn: sqlite3.Connection, goal_id: str, summary: str) -> str:
    # Preserve existing short keys (including replays from earlier versions). Only a
    # different outcome sharing that key needs a suffix. The caller holds the write lock.
    slug = re.sub(r"[^a-z0-9]+", "-", summary.lower()).strip("-")[:60] or "outcome"
    existing = conn.execute("SELECT summary FROM goal_progress WHERE goal_id = ? AND key = ?",
                            (goal_id, slug)).fetchone()
    if not existing or existing[0].lower() == summary.lower():
        return slug
    digest = hashlib.sha256(summary.lower().encode()).hexdigest()
    return f"{slug[:39]}-{digest[:20]}"


def record_progress(goal_id: str, summary: str, *, key: Optional[str] = None, at: Optional[float] = None,
                    source: str = "user") -> tuple[ProgressEntry, bool]:
    """Record a confirmed outcome. The same key twice is one entry (``False`` = already recorded)."""
    text = " ".join(str(summary or "").split())
    if not text:
        raise PortfolioError("Describe the outcome.")
    with _conn(write=True) as conn:
        goal = _row(conn, goal_id)
        entry_key = (key or "").strip() or _progress_key(conn, goal.id, text)
        created = bool(conn.execute(
            "INSERT OR IGNORE INTO goal_progress (goal_id, key, at, summary, source) VALUES (?, ?, ?, ?, ?)",
            (goal.id, entry_key, at if at is not None else time.time(), text, source)).rowcount)
        if created:
            _event(conn, goal.id, "progress", f"{entry_key}: {text}")
        row = conn.execute("SELECT key, at, summary, source, retracted FROM goal_progress WHERE goal_id = ? AND key = ?",
                           (goal.id, entry_key)).fetchone()
        return ProgressEntry(row[0], row[1], row[2], row[3], bool(row[4])), created


def correct_progress(goal_id: str, key: str, *, retracted: bool) -> ProgressEntry:
    """Retract an outcome that did not hold up, or reinstate it. The entry and its history stay."""
    with _conn(write=True) as conn:
        goal = _row(conn, goal_id)
        row = conn.execute("SELECT key, at, summary, source, retracted FROM goal_progress WHERE goal_id = ? AND key = ?",
                           (goal.id, key)).fetchone()
        if row is None:
            raise PortfolioError(f"{goal.id} has no progress entry {key!r}.")
        if bool(row[4]) != retracted:
            conn.execute("UPDATE goal_progress SET retracted = ? WHERE goal_id = ? AND key = ?",
                         (int(retracted), goal.id, key))
            _event(conn, goal.id, "progress retracted" if retracted else "progress reinstated", key)
        return ProgressEntry(row[0], row[1], row[2], row[3], retracted)


def progress_entries(goal_id: str) -> list[ProgressEntry]:
    with _conn(write=False) as conn:
        goal = _row(conn, goal_id)
        return [ProgressEntry(r[0], r[1], r[2], r[3], bool(r[4])) for r in conn.execute(
            "SELECT key, at, summary, source, retracted FROM goal_progress WHERE goal_id = ? ORDER BY at",
            (goal.id,))]


def _done_milestones(goal_id: str) -> list[float]:
    """When each direct milestone was marked done (its latest ``done`` event)."""
    with _conn(write=False) as conn:
        goal = _row(conn, goal_id)
        return [r[0] for r in conn.execute(
            "SELECT MAX(e.at) FROM goals g JOIN goal_events e ON e.goal_id = g.id AND e.action = 'done'"
            " WHERE g.parent_id = ? AND g.status = 'done' GROUP BY g.id", (goal.id,))]


def momentum(goal_id: str) -> Momentum:
    """Progress (done milestones + confirmed outcomes) and, separately, linked loop activity."""
    from hermes_cli.goals.manager import load_goal

    outcomes = [p.at for p in progress_entries(goal_id) if not p.retracted]
    dated = outcomes + _done_milestones(goal_id)
    loops = [s for s in (load_goal(sid) for sid in portfolio.links(goal_id)) if s is not None]
    last = max(loops, key=lambda s: s.last_turn_at or 0.0, default=None)
    return Momentum(
        progress=len(dated), last_progress_at=max(dated, default=None),
        activity_turns=sum(s.turns_used for s in loops), activity_chats=len(loops),
        last_activity_at=(last.last_turn_at or None) if last else None,
        last_verdict=last.last_verdict if last else None)


# --- briefings ----------------------------------------------------------------------------


def _set_ref(goal_id: str, ref: GoalRef, **fields) -> None:
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _conn(write=True) as conn:
        conn.execute(f"UPDATE goal_refs SET {sets} WHERE goal_id = ? AND kind = ? AND ref = ?",
                              (*fields.values(), goal_id, ref.kind, ref.ref))


def open_briefing(goal_id: str, preferred: Optional[str] = None) -> tuple[GoalRef, str]:
    """Read a briefing (see :func:`read_briefing`) and mark that report opened, after the read."""
    ref, text = read_briefing(goal_id, preferred)
    return mark_opened(ref), text


def mark_opened(ref: GoalRef) -> GoalRef:
    """Mark one linked report opened now: call it once the reader has actually seen the text."""
    now = time.time()
    _set_ref(ref.goal_id, ref, opened_at=now)
    return replace(ref, opened_at=now)


def read_briefing(goal_id: str, preferred: Optional[str] = None) -> tuple[GoalRef, str]:
    """Read a linked report without marking it: ``preferred`` first, then unopened reports
    newest-linked first, then the least recently opened. A missing report is skipped; any other
    read failure stops with :class:`BriefingError`."""
    reports = [r for r in refs(goal_id) if r.kind == "report"]
    order = sorted(reports, key=lambda r: (r.opened_at is not None, r.opened_at or 0.0, -r.linked_at))
    if preferred:
        wanted = parse_ref(preferred)
        if wanted[0] != "report":
            raise BriefingError("Briefings are linked reports (report:<path>).")
        order.sort(key=lambda r: r.ref != wanted[1])
    if not order:
        raise BriefingError("This goal has no linked reports; link one with report:<path>.")
    skipped = []
    for ref in order:
        try:
            text = Path(ref.ref).read_text(encoding="utf-8-sig", errors="replace")
        except (FileNotFoundError, IsADirectoryError):
            skipped.append(ref.label or ref.ref)
            continue
        except OSError as exc:
            raise BriefingError(f"Could not open {ref.label or ref.ref}: {exc.strerror or exc}. "
                                "Nothing was marked as read.") from exc
        return ref, text
    raise BriefingError(f"No linked report is readable (missing: {', '.join(skipped)}).")


# --- retiring and the work a goal leaves behind -----------------------------------------


def _stoppable(conn: sqlite3.Connection, ref: GoalRef) -> None:
    """Work is stopped from a goal only when it was created for it and no other live goal links
    it, checked inside the write transaction that then records the outcome."""
    name = f"{KIND_NAMES[ref.kind]} {ref.label or ref.ref}"
    if not ref.owned:
        raise PortfolioError(f"The {name} is only linked to {ref.goal_id}, not created for it; detach it instead.")
    others = _shared_with(conn, ref)
    if others:
        raise PortfolioError(f"The {name} is also linked by {', '.join(others)}; detach it instead.")


def _pause(ref: GoalRef) -> str:
    from cron.jobs import pause_job

    try:
        paused = pause_job(ref.ref, reason=f"goal {ref.goal_id} retired")
    except ValueError as exc:  # a finished job has nothing to pause
        raise WriteFailed(str(exc)) from exc
    except OSError as exc:  # the job store could not be saved
        raise WriteFailed(f"could not save the job store: {exc.strerror or exc}") from exc
    if paused is None:
        raise WriteFailed(f"job {ref.ref} no longer exists")
    return "paused"


def _delete(ref: GoalRef) -> str:
    try:
        if ref.kind == "job":
            from cron.jobs import remove_job

            if not remove_job(ref.ref):
                raise WriteFailed(f"job {ref.ref} no longer exists")
        else:
            Path(ref.ref).unlink()
    except OSError as exc:
        raise WriteFailed(f"could not delete {ref.ref}: {exc.strerror or exc}") from exc
    return "deleted"


# action -> (its write, the kinds it applies to, the refusal for any other kind)
_ACTIONS: dict[str, tuple[Callable[[GoalRef], str], tuple[str, ...], str]] = {
    "pause": (_pause, ("job",), "Only scheduled jobs can be paused here; manage the {name} where it lives."),
    "delete": (_delete, ("job", "report"), "A {name} is deleted where it lives, not from a goal; detach it instead."),
}


def _linked(conn: sqlite3.Connection, goal_id: str, kind: str, value: str) -> GoalRef:
    goal = _row(conn, goal_id)
    if kind == "session":
        row = conn.execute("SELECT linked_at FROM goal_links WHERE goal_id = ? AND session_id = ?",
                           (goal.id, value)).fetchone()
        found = GoalRef(goal.id, kind, value, False, "", row[0]) if row else None
    else:
        row = conn.execute("SELECT * FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?",
                           (goal.id, kind, value)).fetchone()
        found = _ref_row(row) if row else None
    if found is None:
        raise PortfolioError(f"{kind}:{value} is not linked to {goal.id}.")
    return found


def resolve(goal_id: str, text: str, action: str) -> WorkOutcome:
    """Pause, detach or delete one linked item. A refused action raises and changes nothing; a
    write that fails is kept on the link (``last_error``) until a later action succeeds.

    Pause and delete hold the goal store's write transaction from the ownership check through the
    write and its record, so a ``link`` or ``restore`` that would share the item waits for them."""
    if action == "detach":
        detached = _detach(goal_id, text)
        if detached is None:
            raise PortfolioError(f"{text} is not linked to {goal_id}.")
        return WorkOutcome(detached, "detached")
    kind, value = parse_ref(text)
    if action not in _ACTIONS:
        raise PortfolioError("Action must be pause, detach or delete.")
    handler, kinds, wrong_kind = _ACTIONS[action]
    with _conn(write=True) as conn:
        ref = _linked(conn, goal_id, kind, value)
        if kind not in kinds:
            raise PortfolioError(wrong_kind.format(name=KIND_NAMES[kind]))
        _stoppable(conn, ref)  # a refusal raises, rolls back and records nothing
        where = (ref.goal_id, ref.kind, ref.ref)
        try:
            done = handler(ref)
        except WriteFailed as exc:
            conn.execute("UPDATE goal_refs SET last_action = ?, last_error = ?, last_action_at = ?"
                         " WHERE goal_id = ? AND kind = ? AND ref = ?", (f"{action} failed", str(exc), time.time(), *where))
            return WorkOutcome(ref, "failed", error=str(exc))
        if done == "deleted":
            conn.execute("DELETE FROM goal_refs WHERE goal_id = ? AND kind = ? AND ref = ?", where)
            _event(conn, ref.goal_id, "unlinked", f"{ref.kind} {ref.ref} (deleted)")
        else:
            conn.execute("UPDATE goal_refs SET last_action = ?, last_error = NULL, last_action_at = ?"
                         " WHERE goal_id = ? AND kind = ? AND ref = ?", (done, time.time(), *where))
        return WorkOutcome(ref, done)


def retire(goal_id: str, reason: str = "", *, pause_owned: bool = False) -> list[WorkOutcome]:
    """Retire the goal, then (with ``pause_owned``) pause scheduled jobs created for it that no
    other live goal links. Everything else is left as it is; every link is reported, and one
    item's failed or refused write never stops the rest."""
    goal = portfolio.retire(goal_id, reason)
    outcomes = []
    for ref in refs(goal.id):
        others = shared_with(ref)
        if not ref.owned:
            outcomes.append(WorkOutcome(ref, "left", "linked, not created for this goal"))
        elif others:
            outcomes.append(WorkOutcome(ref, "left", f"also linked by {', '.join(others)}"))
        elif pause_owned and ref.kind == "job":
            try:
                outcomes.append(resolve(goal.id, ref.text, "pause"))
            except PortfolioError as exc:  # shared since the line above; the locked check refused it
                outcomes.append(WorkOutcome(ref, "left", str(exc)))
        else:
            outcomes.append(WorkOutcome(ref, "left", "owned; pause, detach or delete it with `hermes goals resolve`"))
    return outcomes
