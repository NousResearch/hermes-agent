"""Briefings by goal: the reports linked to each tracked goal a chat belongs to, and resuming one.

A briefing is a ``report:<path>`` link on a tracked goal (``hermes goals link``). The link store and
the read-and-mark step live in the goal dossier (``hermes_cli.goals.dossier``); this module only
lists them per goal for the chat on screen and opens one through ``dossier.open_briefing``, which
reads the preferred report first, falls through to the next readable one when it is missing, and
marks only the report it actually read, after the read. A permission failure marks nothing.

The dossier is optional: on an install without it there are no briefings, so ``available()`` is
False and callers show nothing.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Optional

from hermes_cli.goals import portfolio
from hermes_cli.goals.related import ProfileSessions


def _dossier():
    try:
        return importlib.import_module("hermes_cli.goals.dossier")
    except ImportError:
        return None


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


def open_for_chat(session_id: str, goal_id: str, preferred: Optional[str],
                  sessions: ProfileSessions) -> dict:
    """Open one briefing of a goal linking this chat: ``preferred`` first, then the dossier's order.
    Raises ``dossier.BriefingError`` (nothing marked) when none could be read."""
    dossier = _dossier()
    if dossier is None:
        raise NotLinked("Briefings are not available on this install.")
    goal = next((g for g in _linking(session_id, sessions) if g.id == goal_id), None)
    if goal is None:
        raise NotLinked("That goal does not link this chat.")
    ref, text = dossier.open_briefing(goal.id, preferred or None)
    return {"goal_id": goal.id, "ref": ref.text, "label": ref.label or ref.ref,
            "opened_at": ref.opened_at, "fell_through": bool(preferred) and ref.text != _norm(dossier, preferred),
            "text": text}


def _norm(dossier, text: str) -> str:
    kind, value = dossier.parse_ref(text)
    return f"{kind}:{value}"
