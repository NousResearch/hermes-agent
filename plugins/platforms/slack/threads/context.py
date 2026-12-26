"""Slack conversations.replies is oldest-first: keep the root and a rolling reply window."""

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class ThreadContextCache:
    """The root is retained separately from the bounded tail, even after eviction."""

    content: str = ""
    fetched_at: float = field(default_factory=time.monotonic)
    message_count: int = 0
    parent_text: str = ""
    parent_user_id: str = ""
    messages: list[dict] = field(default_factory=list)
    chat_type: str = ""
    trigger: str = ""
    truncated: bool = False

    def window(self, thread_ts: str, current_ts: str, limit: int) -> list[dict] | None:
        """None means a different trigger needs history outside the retained range."""
        if not self.messages:
            return None
        if current_ts != self.trigger and (not current_ts or current_ts > self.messages[-1]["ts"]):
            return None
        root = self.messages[:1] if self.messages[0]["ts"] == thread_ts else []
        prior = [m for m in self.messages[len(root):] if not current_ts or m["ts"] < current_ts]
        if self.truncated and len(prior) < limit:
            return None
        return root + prior[-limit:] if limit > 0 else root


async def fetch_recent_thread_messages(fetch_page, channel_id: str, thread_ts: str, limit: int,
                                       team_id: str, current_ts: str) -> ThreadContextCache:
    """Keep one extra reply: the trigger can be in the page or unknown during a wake check.

    Follow next_cursor even on short pages without has_more. Bound elapsed time rather
    than returning the oldest pages of a long thread as though they were current.
    """
    root = None
    replies: dict[str, dict] = {}
    truncated = False
    cursor = ""
    seen = set()
    async with asyncio.timeout(30):
        while True:
            page = await fetch_page(channel_id, thread_ts, 200 if cursor else limit + 1,
                                    team_id, cursor=cursor)
            if not page or page.get("ok") is False or not isinstance(page.get("messages"), list):
                raise ValueError("conversations.replies failed")
            for message in page.get("messages", []):
                ts = message["ts"]
                if ts == thread_ts:
                    root = message
                elif not current_ts or ts <= current_ts:
                    replies[ts] = message
                    if len(replies) > limit + 1:
                        replies.pop(next(iter(replies)))
                        truncated = True
            cursor = (page.get("response_metadata") or {}).get("next_cursor")
            if current_ts in replies or (not cursor and not page.get("has_more")):
                break
            if not cursor or cursor in seen:
                raise ValueError("conversations.replies missing or repeated cursor")
            seen.add(cursor)
    messages = [root, *replies.values()] if root else list(replies.values())
    return ThreadContextCache(messages=messages, message_count=len(messages), trigger=current_ts,
                              truncated=truncated, parent_user_id=(root or {}).get("user") or "")