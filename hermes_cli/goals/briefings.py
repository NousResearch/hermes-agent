"""Briefings by goal: the reports linked to each tracked goal a chat belongs to, and resuming one.

A briefing is a ``report:<path>`` link on a tracked goal (``hermes goals link``). The link store, the
read order and the mark live in the goal dossier (``hermes_cli.goals.dossier``); this module only
lists them per goal for the chat on screen and opens one in two steps for a viewer:

1. ``open_for_chat`` reads through ``dossier.read_briefing`` (the preferred report first, the next
   readable one when it is missing; any other read failure raises and nothing is read) and marks
   nothing. It returns the text with a one-use receipt bound to this profile, chat, goal and report.
2. ``confirm_for_chat`` redeems that receipt once the viewer has shown the text and marks exactly
   that report through ``dossier.mark_opened``.

A reply lost on the way, a viewer closed or a chat left before the text painted never confirms, so
the report stays unread. The dossier is optional: without it (or with one that cannot read without
marking) there are no briefings, so callers show nothing.
"""

from __future__ import annotations

import importlib
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Optional

from hermes_cli.goals import portfolio
from hermes_cli.goals.related import ProfileSessions


RECEIPT_TTL = 15 * 60
_receipts: dict[str, tuple[float, str, str, str, object]] = {}
_receipts_lock = threading.Lock()


def _dossier():
    try:
        dossier = importlib.import_module("hermes_cli.goals.dossier")
    except ImportError:
        return None
    return dossier if hasattr(dossier, "read_briefing") and hasattr(dossier, "mark_opened") else None


def available() -> bool:
    return _dossier() is not None


@dataclass(frozen=True)
class Briefing:
    ref: str
    label: str
    available: bool
    opened_at: Optional[float]
    linked_at: float


@dataclass(frozen=True)
class GoalBriefings:
    id: str
    title: str
    status: str
    # The report last opened for this goal: what "Resume" asks for first, even if it is gone now.
    resume: Optional[str]
    briefings: tuple[Briefing, ...]

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "status": self.status, "resume": self.resume,
                "briefings": [b.__dict__ for b in self.briefings]}


def _linking(session_id: str, sessions: ProfileSessions) -> list[portfolio.TrackedGoal]:
    sid = str(session_id or "").strip()
    if not sid:
        return []
    own = sorted(set(sessions.lineage(sid)) | {sid})
    return [goal for goal, _links in portfolio.goals_linking(own)]


def goal_briefings(session_id: str, sessions: ProfileSessions) -> list[GoalBriefings]:
    """Every unretired goal linking this chat's conversation that has linked reports, each report
    checked against the file system now (``available``), never read here."""
    dossier = _dossier()
    if dossier is None:
        return []
    out = []
    for goal in _linking(session_id, sessions):
        reports = [r for r in dossier.refs(goal.id) if r.kind == "report"]
        if not reports:
            continue
        rows = tuple(Briefing(r.text, r.label or r.ref, dossier.inspect(r).available, r.opened_at, r.linked_at)
                     for r in reports)
        opened = [r for r in reports if r.opened_at is not None]
        resume = max(opened, key=lambda r: r.opened_at).text if opened else None
        out.append(GoalBriefings(goal.id, goal.title, goal.status, resume, rows))
    return out


class NotLinked(portfolio.PortfolioError):
    """The goal does not link this chat, so the chat cannot open its briefings."""


def _goal_for_chat(dossier, session_id: str, goal_id: str, sessions: ProfileSessions):
    if dossier is None:
        raise NotLinked("Briefings are not available on this install.")
    goal = next((g for g in _linking(session_id, sessions) if g.id == goal_id), None)
    if goal is None:
        raise NotLinked("That goal does not link this chat.")
    return goal


def open_for_chat(session_id: str, goal_id: str, preferred: Optional[str],
                  sessions: ProfileSessions) -> dict:
    """Read one briefing of a goal linking this chat without marking it: ``preferred`` first, then
    the dossier's order. Raises ``dossier.BriefingError`` when none could be read."""
    dossier = _dossier()
    goal = _goal_for_chat(dossier, session_id, goal_id, sessions)
    ref, text = dossier.read_briefing(goal.id, preferred or None)
    receipt = secrets.token_urlsafe(18)
    now = time.time()
    with _receipts_lock:
        for key in [k for k, v in _receipts.items() if now - v[0] > RECEIPT_TTL]:
            del _receipts[key]
        _receipts[receipt] = (now, sessions.profile, session_id, goal.id, ref)
    return {"goal_id": goal.id, "ref": ref.text, "label": ref.label or ref.ref, "receipt": receipt,
            "fell_through": bool(preferred) and ref.text != _norm(dossier, preferred), "text": text}


def confirm_for_chat(session_id: str, goal_id: str, receipt: str, sessions: ProfileSessions) -> dict:
    """The viewer showed the text: mark exactly the report that receipt read. A receipt is used once
    and only by the profile, chat and goal it was issued to."""
    dossier = _dossier()
    goal = _goal_for_chat(dossier, session_id, goal_id, sessions)
    with _receipts_lock:
        entry = _receipts.get(receipt)
        if entry is None or time.time() - entry[0] > RECEIPT_TTL or entry[1:4] != (sessions.profile, session_id, goal.id):
            raise NotLinked("That briefing was not opened from this chat, or its receipt expired.")
        del _receipts[receipt]
    ref = dossier.mark_opened(entry[4])
    return {"goal_id": goal.id, "ref": ref.text, "opened_at": ref.opened_at}


def _norm(dossier, text: str) -> str:
    kind, value = dossier.parse_ref(text)
    return f"{kind}:{value}"
