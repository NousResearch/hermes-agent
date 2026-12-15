"""Related chats: the chats linked to the same tracked goal as this one, read-only.

The only source is the explicit ``goal_links`` rows ``hermes goals link`` writes into the profile's
tracker (``portfolio``). Each link names its profile and is resolved by its exact session id in that
profile's own session store; a link whose chat is gone reads ``available=False`` and is never matched
to another chat by title, recency or cwd. Compression keeps a conversation's identity: a link to any
segment matches the whole compression chain and opens its live tip, walked by id through the store's
lineage. Nothing here starts, resumes or changes a chat.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from hermes_cli.goals import portfolio

SessionLookup = Callable[[str], Optional[dict]]


@dataclass(frozen=True)
class ProfileSessions:
    """One profile's session store, read-only: an exact-id ``lookup``, the compression ``lineage``
    holding a session (root first through its continuations) and the chain's live ``tip``."""

    profile: str
    lookup: SessionLookup
    lineage: Callable[[str], tuple[str, ...]] = lambda sid: (sid,)
    tip: Callable[[str], str] = lambda sid: sid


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
def current_profile_sessions() -> Iterator[ProfileSessions]:
    """The bound profile's session store, read-only. A profile with no session store yet has no
    chats, so every link reads unavailable."""
    from persistence_assembly import open_persistence_reader, profile_scope, store_location

    scope = profile_scope()
    location = store_location(scope)
    if location is None or not Path(location).is_file():
        yield ProfileSessions(scope.name, lambda _sid: None)
        return
    with open_persistence_reader(location) as store:
        def lookup(sid: str) -> Optional[dict]:
            record = store.sessions.get(sid)
            return None if record is None else record.as_session_row()

        yield ProfileSessions(scope.name, lookup, lambda sid: tuple(store.lineage.lineage(sid)) or (sid,),
                              store.lineage.tip)


def related_chats(session_id: str, sessions: ProfileSessions) -> list[RelatedGoal]:
    """Every unretired goal linking ``session_id``'s conversation (any of its compression segments)
    with all of its linked chats, each addressed by its chain's live tip and the current one marked
    ``current``. Two links into one conversation read as one chat."""
    sid = str(session_id or "").strip()
    if not sid:
        return []
    own = set(sessions.lineage(sid)) | {sid}
    goals = []
    for goal, links in portfolio.goals_linking(sorted(own)):
        chats: dict[str, LinkedChat] = {}
        for linked_id, linked_at in links:
            chat = _resolve(linked_id, linked_at, own=own, sessions=sessions)
            chats.setdefault(chat.session_id, chat)
        goals.append(RelatedGoal(goal.id, goal.title, goal.status, tuple(chats.values())))
    return goals


def _resolve(linked_id: str, linked_at: float, *, own: set[str], sessions: ProfileSessions) -> LinkedChat:
    if sessions.lookup(linked_id) is None:
        return LinkedChat(sessions.profile, linked_id, "", False, linked_id in own, linked_at)
    tip = sessions.tip(linked_id) or linked_id
    row = sessions.lookup(tip) or sessions.lookup(linked_id)
    title = str((row or {}).get("title") or "").strip()
    current = linked_id in own or tip in own
    return LinkedChat(sessions.profile, tip, title, True, current, linked_at)
