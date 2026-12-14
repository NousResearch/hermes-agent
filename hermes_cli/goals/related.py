"""Related chats: the chats linked to the same tracked goal as this one, read-only.

The only source is the explicit ``goal_links`` rows ``hermes goals link`` writes into the profile's
tracker (``portfolio``). Each link names its profile and is resolved by its exact session id in that
profile's own session store; a link whose chat is gone reads ``available=False`` and is never matched
to another chat by title, recency or cwd. Nothing here starts, resumes or changes a chat.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from hermes_cli.goals import portfolio

SessionLookup = Callable[[str], Optional[dict]]


@dataclass(frozen=True)
class LinkedChat:
    profile: str
    session_id: str
    title: str
    available: bool
    current: bool
    linked_at: float


@dataclass(frozen=True)
class RelatedGoal:
    id: str
    title: str
    status: str
    chats: tuple[LinkedChat, ...]

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "status": self.status,
                "chats": [chat.__dict__ for chat in self.chats]}


@contextmanager
def current_profile_sessions() -> Iterator[tuple[str, SessionLookup]]:
    """The bound profile's name and an exact-id lookup over its ``state.db``, read-only. A profile with
    no session store yet has no chats, so every link reads unavailable."""
    from persistence_assembly import open_persistence_reader, profile_scope, store_location

    scope = profile_scope()
    location = store_location(scope)
    if location is None or not Path(location).is_file():
        yield scope.name, lambda _sid: None
        return
    with open_persistence_reader(location) as store:
        def lookup(sid: str) -> Optional[dict]:
            record = store.sessions.get(sid)
            return None if record is None else record.as_session_row()

        yield scope.name, lookup


def related_chats(session_id: str, *, profile: str, lookup: SessionLookup) -> list[RelatedGoal]:
    """Every unretired goal linking ``session_id`` with all of its linked chats (this one marked
    ``current``). ``lookup`` answers one exact session id in ``profile``'s store, ``None`` when absent."""
    sid = str(session_id or "").strip()
    if not sid:
        return []
    return [
        RelatedGoal(goal.id, goal.title, goal.status, tuple(
            _resolve(linked_id, linked_at, profile=profile, current=linked_id == sid, lookup=lookup)
            for linked_id, linked_at in links))
        for goal, links in portfolio.goals_linking(sid)
    ]


def _resolve(session_id: str, linked_at: float, *, profile: str, current: bool,
             lookup: SessionLookup) -> LinkedChat:
    row = lookup(session_id)
    title = str((row or {}).get("title") or "").strip()
    return LinkedChat(profile, session_id, title, row is not None, current, linked_at)
