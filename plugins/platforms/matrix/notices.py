"""Silent ``m.notice`` delivery for Matrix status and progress bubbles.

Element's default ``.m.rule.suppress_notices`` push rule keeps ``m.notice`` events from
notifying, so gateway lifecycle/progress sends (flagged ``metadata["non_conversational"]``)
go out as notices while final replies and prompts stay ``m.text``: a send that asks the user to act
(``metadata["is_approval_prompt"]``, the flag Telegram's notification mode already honours) keeps
``m.text`` even when it is also flagged non-conversational. An edit is its own
event, so it must repeat the original message's msgtype or the bubble would notify again; the
adapter remembers which events it sent as notices.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Optional

MSGTYPE_TEXT = "m.text"
MSGTYPE_NOTICE = "m.notice"
NON_CONVERSATIONAL_KEY = "non_conversational"
NEEDS_ACTION_KEY = "is_approval_prompt"
# Progress bubbles are edited while a turn runs; far fewer than this are ever live at once.
MAX_TRACKED_NOTICES = 200


def msgtype_for_send(metadata: Optional[Mapping[str, Any]]) -> str:
    """``m.notice`` for a non-conversational send that needs no action, ``m.text`` otherwise."""
    md = metadata or {}
    return MSGTYPE_NOTICE if md.get(NON_CONVERSATIONAL_KEY) and not md.get(NEEDS_ACTION_KEY) else MSGTYPE_TEXT


def without_notice_flag(metadata: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """*metadata* minus the notice flag, for sends that need the user's attention (``None`` if empty)."""
    return {k: v for k, v in (metadata or {}).items() if k != NON_CONVERSATIONAL_KEY} or None


class NoticeTracker:
    """Bounded set of event IDs the adapter sent as ``m.notice`` (oldest forgotten first)."""

    def __init__(self, capacity: int = MAX_TRACKED_NOTICES) -> None:
        self._capacity = capacity
        self._event_ids: OrderedDict[str, None] = OrderedDict()

    def remember(self, event_id: object) -> None:
        key = str(event_id)
        self._event_ids[key] = None
        self._event_ids.move_to_end(key)
        while len(self._event_ids) > self._capacity:
            self._event_ids.popitem(last=False)

    def msgtype_for_edit(self, event_id: object) -> str:
        """The msgtype an edit of *event_id* must carry."""
        return MSGTYPE_NOTICE if str(event_id) in self._event_ids else MSGTYPE_TEXT
