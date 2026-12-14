"""``/leave`` for Slack: stop following one thread until someone @-mentions the bot there again.

Slack wakes the bot on an un-mentioned thread reply through several shortcuts (an earlier
@mention, a bot-posted root, a live session, a mentioning parent). A left thread skips all of
them, so only an explicit @mention reaches the agent, and that mention rejoins the thread.
The left set is persisted (``slack_left_threads.json``) because the parent-mention shortcut
re-learns a thread from the Slack API after a restart.
"""

from __future__ import annotations

from typing import Any, Optional

from gateway.platforms.helpers import ThreadParticipationTracker


def _left_key(team_id: Optional[str], thread_ts: str) -> str:
    return f"{team_id}:{thread_ts}" if team_id else str(thread_ts)


class SlackThreadLeaveMixin:
    _left_threads_tracker: Optional[ThreadParticipationTracker] = None

    @property
    def _left_threads(self) -> ThreadParticipationTracker:
        if self._left_threads_tracker is None:
            self._left_threads_tracker = ThreadParticipationTracker("slack_left")
        return self._left_threads_tracker

    def _thread_left(self, team_id: Optional[str], thread_ts: Any) -> bool:
        """True when ``/leave`` was used in this thread and nobody has @-mentioned the bot since."""
        if not thread_ts:
            return False
        return _left_key(team_id, thread_ts) in self._left_threads or str(thread_ts) in self._left_threads

    async def _rejoin_left_thread(self, team_id: Optional[str], thread_ts: Any) -> None:
        """An explicit @mention in a left thread brings the bot back into it."""
        if thread_ts and self._thread_left(team_id, thread_ts):
            await self._left_threads.discard_async(_left_key(team_id, thread_ts))
            await self._left_threads.discard_async(str(thread_ts))

    async def leave_thread(self, source: Any) -> bool:
        """Stop following *source*'s thread; ``False`` when the message is not in a channel thread."""
        thread_ts = getattr(source, "thread_id", None)
        if not thread_ts or getattr(source, "chat_type", "") == "dm":
            return False
        await self._left_threads.mark_async(_left_key(getattr(source, "scope_id", None), thread_ts))
        return True
